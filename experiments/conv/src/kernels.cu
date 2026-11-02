#include "kernels.cuh"
#include <math.h>
#include <stdint.h>
#include <string.h>
#if defined(HAVE_CUDNN) && !defined(EMU)
#include <cudnn.h>
#endif

#define CEIL_DIV(a, b) (((a) + (b) - 1) / (b))

// =======================================================================================
// C0 naive_direct (K1): one thread per output y[n][k][p][q]; loops over c, r, s reading x and w
// straight from global. Consecutive threads take consecutive q, so x reads are coalesced along a row
// and w reads are a broadcast (same k for the whole warp, except at row ends). No reuse through smem:
// every FMA does two global loads (L1/L2 hits mostly).
// =======================================================================================
__global__ void k_naive_direct(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                               int N, int C, int H, int W, int K) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)N * K * H * W) return;
    const int q = (int)(idx % W);
    long long t = idx / W;
    const int p = (int)(t % H);
    t /= H;
    const int k = (int)(t % K);
    const int n = (int)(t / K);
    float acc = 0.f;
    for (int c = 0; c < C; c++) {
        const float* xc = x + ((size_t)n * C + c) * H * W;
        const float* wc = w + ((size_t)k * C + c) * 9;
        for (int r = 0; r < 3; r++) {
            const int ih = p + r - 1;
            if (ih < 0 || ih >= H) continue;
            for (int s = 0; s < 3; s++) {
                const int iw = q + s - 1;
                if (iw < 0 || iw >= W) continue;
                acc += xc[ih * W + iw] * wc[r * 3 + s];
            }
        }
    }
    y[idx] = acc;
}

// =======================================================================================
// C1 tiled_direct (K2): a block computes an 8x8 output tile for 32 output channels of one image.
// Per stage of 8 input channels it stages the 10x10 input tile (tile + 1-pixel halo, zero padded)
// and the 8 x 9 x 32 filter slice in smem. Thread = one pixel x 8 output channels: each input value
// read from smem feeds 8 FMAs, the 8 filter values are two float4 broadcasts (a warp shares its
// channel group). Global traffic per block: every input element ~1.6x (halo), filters once per tile.
// =======================================================================================
constexpr int TD_T = 8;     // output tile is TD_T x TD_T pixels
constexpr int TD_KT = 32;   // output channels per block
constexpr int TD_CT = 8;    // input channels per smem stage
constexpr int TD_KPT = 8;   // output channels per thread (TD_KT / (256 / 64))
constexpr int TD_HALO = TD_T + 2;

__global__ void k_tiled_direct(const float* __restrict__ x, const float* __restrict__ w,
                               float* __restrict__ y, int N, int C, int H, int W, int K) {
    __shared__ float xs[TD_CT][TD_HALO][TD_HALO];
    __shared__ __align__(16) float wsh[TD_CT][9][TD_KT];
    const int tiles_w = CEIL_DIV(W, TD_T);
    const int ty0 = (blockIdx.x / tiles_w) * TD_T, tx0 = (blockIdx.x % tiles_w) * TD_T;
    const int k0 = blockIdx.y * TD_KT, n = blockIdx.z;
    const int tid = threadIdx.x;
    const int px = tid & 63, kg = tid >> 6;    // pixel in the tile, channel group (8 channels)
    const int py = px >> 3, pxx = px & 7;

    float acc[TD_KPT];
#pragma unroll
    for (int j = 0; j < TD_KPT; j++) acc[j] = 0.f;

    for (int c0 = 0; c0 < C; c0 += TD_CT) {
        for (int i = tid; i < TD_CT * TD_HALO * TD_HALO; i += 256) {
            const int cc = i / (TD_HALO * TD_HALO), rem = i % (TD_HALO * TD_HALO);
            const int ih = ty0 + rem / TD_HALO - 1, iw = tx0 + rem % TD_HALO - 1;
            float v = 0.f;
            if (ih >= 0 && ih < H && iw >= 0 && iw < W) v = x[(((size_t)n * C + c0 + cc) * H + ih) * W + iw];
            xs[cc][rem / TD_HALO][rem % TD_HALO] = v;
        }
        // channel-fastest so the smem stores are conflict-free; the strided global reads hit L1/L2
        for (int i = tid; i < TD_CT * 9 * TD_KT; i += 256) {
            const int kk = i % TD_KT, crs = i / TD_KT;
            wsh[crs / 9][crs % 9][kk] = w[((size_t)(k0 + kk) * C + c0) * 9 + crs];
        }
        __syncthreads();
        for (int cc = 0; cc < TD_CT; cc++)
#pragma unroll
            for (int r = 0; r < 3; r++)
#pragma unroll
                for (int s = 0; s < 3; s++) {
                    const float xv = xs[cc][py + r][pxx + s];
                    const float4 w0 = *reinterpret_cast<const float4*>(&wsh[cc][r * 3 + s][kg * TD_KPT]);
                    const float4 w1 = *reinterpret_cast<const float4*>(&wsh[cc][r * 3 + s][kg * TD_KPT + 4]);
                    acc[0] += xv * w0.x; acc[1] += xv * w0.y; acc[2] += xv * w0.z; acc[3] += xv * w0.w;
                    acc[4] += xv * w1.x; acc[5] += xv * w1.y; acc[6] += xv * w1.z; acc[7] += xv * w1.w;
                }
        __syncthreads();
    }
    const int p = ty0 + py, q = tx0 + pxx;
    if (p < H && q < W)
#pragma unroll
        for (int j = 0; j < TD_KPT; j++) y[(((size_t)n * K + k0 + kg * TD_KPT + j) * H + p) * W + q] = acc[j];
}

// =======================================================================================
// The SGEMM shared by C2, C3 and C4:  Cm (M x Nc) = A (M x Kd, row-major) * B (Kd x Nc)
//  64 x 128 block tile, BK = 16, 256 threads, 4 x 8 outputs per thread (register blocking),
//  A staged transposed in smem and read as float4, B read as two float4 per k.
//  IMPLICIT = false: B is a row-major buffer (im2col columns, or Winograd V).
//  IMPLICIT = true : B(crs, j) is gathered from x with the im2col index math (c, r, s from crs;
//                    n, p, q from j; zero outside the image). The thread->element mapping of the
//                    B load is the same in both modes (lane + 32*i, 4 scalar loads per row), so
//                    C2 vs C3 differ only in where the B tile comes from.
//  CONV_OUT = true : column j = n*H*W + pq is written to y[n][m][pq] (C2, C3); false: plain row-major (C4).
//  blockIdx.z indexes a batch of GEMMs (Winograd's 16) through the sA/sB/sC strides.
// =======================================================================================
constexpr int GB_M = 64, GB_N = 128, GB_K = 16;

struct GemmArgs {
    const float* A;
    const float* B;
    float* Cm;
    int M, Nc, Kd;
    size_t sA, sB, sC;   // per-blockIdx.z strides (elements)
    int C, H, W;         // conv geometry: implicit B gather, CONV_OUT store (PQ = H*W)
};

template <bool IMPLICIT, bool CONV_OUT>
__global__ void __launch_bounds__(256) k_sgemm(GemmArgs g) {
    __shared__ __align__(16) float As[GB_K][GB_M + 4];
    __shared__ __align__(16) float Bs[GB_K][GB_N + 4];
    const float* A = g.A + blockIdx.z * g.sA;
    const float* B = g.B + blockIdx.z * g.sB;
    float* Cm = g.Cm + blockIdx.z * g.sC;
    const int m0 = blockIdx.y * GB_M, n0 = blockIdx.x * GB_N;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int lane = tid & 31, brow = tid >> 5;   // B load: rows brow and brow + 8, columns lane + 32*i
    const int arow = tid >> 2, acol = (tid & 3) * 4;   // A load: one float4 per thread
    const int HW = g.H * g.W;

    // the 4 output columns this thread loads B for: fixed for the whole K loop
    int jcol[4];
    bool jok[4];
    int xbase[4], jp[4], jq[4];   // implicit only: offset of x[n][0][p][q], and p, q
#pragma unroll
    for (int i = 0; i < 4; i++) {
        jcol[i] = n0 + lane + 32 * i;
        jok[i] = jcol[i] < g.Nc;
        if (IMPLICIT) {
            const int n = jcol[i] / HW, pq = jcol[i] - n * HW;
            jp[i] = pq / g.W;
            jq[i] = pq - jp[i] * g.W;
            xbase[i] = n * g.C * HW + pq;
        }
    }

    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.f;

    for (int k0 = 0; k0 < g.Kd; k0 += GB_K) {
        const float4 a4 = *reinterpret_cast<const float4*>(&A[(size_t)(m0 + arow) * g.Kd + k0 + acol]);
        float bv[2][4];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int kk = k0 + brow + 8 * h;
            if (IMPLICIT) {
                const int c = kk / 9, rs = kk - 9 * c, r = rs / 3, s = rs - 3 * r;
                const int off = c * HW + (r - 1) * g.W + (s - 1);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const int ih = jp[i] + r - 1, iw = jq[i] + s - 1;
                    bv[h][i] = (jok[i] && ih >= 0 && ih < g.H && iw >= 0 && iw < g.W) ? g.B[xbase[i] + off] : 0.f;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; i++) bv[h][i] = jok[i] ? B[(size_t)kk * g.Nc + jcol[i]] : 0.f;
            }
        }
        __syncthreads();   // previous tile fully consumed
        As[acol + 0][arow] = a4.x; As[acol + 1][arow] = a4.y; As[acol + 2][arow] = a4.z; As[acol + 3][arow] = a4.w;
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int i = 0; i < 4; i++) Bs[brow + 8 * h][lane + 32 * i] = bv[h][i];
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < GB_K; kk++) {
            const float4 a = *reinterpret_cast<const float4*>(&As[kk][ty * 4]);
            const float4 b0 = *reinterpret_cast<const float4*>(&Bs[kk][tx * 4]);
            const float4 b1 = *reinterpret_cast<const float4*>(&Bs[kk][64 + tx * 4]);
            const float av[4] = {a.x, a.y, a.z, a.w};
            const float bw[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] += av[i] * bw[j];
        }
    }

#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int col = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
        if (col >= g.Nc) continue;
        if (CONV_OUT) {
            const int n = col / HW, pq = col - n * HW;
#pragma unroll
            for (int i = 0; i < 4; i++) Cm[((size_t)n * g.M + m0 + ty * 4 + i) * HW + pq] = acc[i][j];
        } else {
#pragma unroll
            for (int i = 0; i < 4; i++) Cm[(size_t)(m0 + ty * 4 + i) * g.Nc + col] = acc[i][j];
        }
    }
}

// =======================================================================================
// C2 im2col: col[c*9 + r*3 + s][n*H*W + p*W + q] = x[n][c][p+r-1][q+s-1] (0 outside the image).
// One thread per buffer element, column fastest: reads of x and writes of col both coalesced.
// The buffer is 9x the input; it is written once and read once by the GEMM.
// =======================================================================================
__global__ void k_im2col(const float* __restrict__ x, float* __restrict__ col, int N, int C, int H, int W) {
    const long long NPQ = (long long)N * H * W;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= NPQ * C * 9) return;
    const long long j = idx % NPQ;
    const int crs = (int)(idx / NPQ);
    const int c = crs / 9, rs = crs % 9, r = rs / 3, s = rs % 3;
    const int HW = H * W;
    const int n = (int)(j / HW), pq = (int)(j % HW), p = pq / W, q = pq % W;
    const int ih = p + r - 1, iw = q + s - 1;
    col[idx] = (ih >= 0 && ih < H && iw >= 0 && iw < W) ? x[(((size_t)n * C + c) * H + ih) * W + iw] : 0.f;
}

// =======================================================================================
// C4 Winograd F(2x2, 3x3). Output tiles of 2x2 from 4x4 input tiles (stride 2, overlap 2).
//   U[xi][k][c] = (G g G^T)[xi]     filter transform (per call: weights are an input)
//   V[xi][c][t] = (B^T d B)[xi]     input transform, t = (n*TH + ty)*TW + tx
//   M[xi]       = U[xi] * V[xi]     16 batched SGEMMs (K x C) * (C x T), the k_sgemm kernel
//   y tile      = A^T m A           output transform
// U, V, M live in the workspace: 16*(K*C + C*T + K*T) floats.
// =======================================================================================
__global__ void k_wino_filter(const float* __restrict__ w, float* __restrict__ U, int K, int C) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= K * C) return;
    const int k = idx / C, c = idx % C;
    const float* g = w + ((size_t)k * C + c) * 9;
    float t[4][3];   // G g
    for (int s = 0; s < 3; s++) {
        const float g0 = g[s], g1 = g[3 + s], g2 = g[6 + s];
        t[0][s] = g0;
        t[1][s] = 0.5f * (g0 + g1 + g2);
        t[2][s] = 0.5f * (g0 - g1 + g2);
        t[3][s] = g2;
    }
    for (int a = 0; a < 4; a++) {   // (G g) G^T
        const float u0 = t[a][0], u1 = t[a][1], u2 = t[a][2];
        const float row[4] = {u0, 0.5f * (u0 + u1 + u2), 0.5f * (u0 - u1 + u2), u2};
        for (int b = 0; b < 4; b++) U[((size_t)(a * 4 + b) * K + k) * C + c] = row[b];
    }
}

__global__ void k_wino_input(const float* __restrict__ x, float* __restrict__ V, int N, int C, int H, int W) {
    const int TH = CEIL_DIV(H, 2), TW = CEIL_DIV(W, 2);
    const int T = N * TH * TW;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)T * C) return;
    const int t = (int)(idx % T), c = (int)(idx / T);
    const int n = t / (TH * TW), tt = t % (TH * TW), ty = tt / TW, tx = tt % TW;
    const float* xc = x + ((size_t)n * C + c) * H * W;
    float d[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            const int ih = 2 * ty - 1 + i, iw = 2 * tx - 1 + j;
            d[i][j] = (ih >= 0 && ih < H && iw >= 0 && iw < W) ? xc[ih * W + iw] : 0.f;
        }
    float u[4][4];   // B^T d
    for (int j = 0; j < 4; j++) {
        u[0][j] = d[0][j] - d[2][j];
        u[1][j] = d[1][j] + d[2][j];
        u[2][j] = d[2][j] - d[1][j];
        u[3][j] = d[1][j] - d[3][j];
    }
    for (int i = 0; i < 4; i++) {   // (B^T d) B
        const float v[4] = {u[i][0] - u[i][2], u[i][1] + u[i][2], u[i][2] - u[i][1], u[i][1] - u[i][3]};
        for (int j = 0; j < 4; j++) V[((size_t)(i * 4 + j) * C + c) * T + t] = v[j];
    }
}

__global__ void k_wino_output(const float* __restrict__ Mb, float* __restrict__ y, int N, int K, int H, int W) {
    const int TH = CEIL_DIV(H, 2), TW = CEIL_DIV(W, 2);
    const int T = N * TH * TW;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)T * K) return;
    const int t = (int)(idx % T), k = (int)(idx / T);
    const int n = t / (TH * TW), tt = t % (TH * TW), ty = tt / TW, tx = tt % TW;
    float m[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) m[i][j] = Mb[((size_t)(i * 4 + j) * K + k) * T + t];
    float u[2][4];   // A^T m
    for (int j = 0; j < 4; j++) {
        u[0][j] = m[0][j] + m[1][j] + m[2][j];
        u[1][j] = m[1][j] - m[2][j] - m[3][j];
    }
    float* yk = y + ((size_t)n * K + k) * H * W;
    for (int i = 0; i < 2; i++) {   // (A^T m) A
        const float o[2] = {u[i][0] + u[i][1] + u[i][2], u[i][1] - u[i][2] - u[i][3]};
        for (int j = 0; j < 2; j++) {
            const int p = 2 * ty + i, q = 2 * tx + j;
            if (p < H && q < W) yk[p * W + q] = o[j];
        }
    }
}

__global__ void conv_marker() {}

// =======================================================================================
// cuDNN with one algorithm forced (extra reference points; plan: "a small C++ wrapper can force each
// cuDNN algorithm"). FP32 with CUDNN_FMA_MATH, so no TF32 tensor cores: same precision as the ladder.
// =======================================================================================
#if defined(HAVE_CUDNN) && !defined(EMU)
struct CudnnCtx {
    cudnnHandle_t h = nullptr;
    cudnnTensorDescriptor_t xd, yd;
    cudnnFilterDescriptor_t wd;
    cudnnConvolutionDescriptor_t cd;
    ConvShape s{0, 0, 0, 0, 0};
    bool ok = false;
};

static CudnnCtx& cudnn_ctx(const ConvShape& s) {
    static CudnnCtx c;
    static bool tried = false;
    if (!tried) {
        tried = true;
        c.ok = cudnnCreate(&c.h) == CUDNN_STATUS_SUCCESS && cudnnCreateTensorDescriptor(&c.xd) == CUDNN_STATUS_SUCCESS &&
               cudnnCreateTensorDescriptor(&c.yd) == CUDNN_STATUS_SUCCESS &&
               cudnnCreateFilterDescriptor(&c.wd) == CUDNN_STATUS_SUCCESS &&
               cudnnCreateConvolutionDescriptor(&c.cd) == CUDNN_STATUS_SUCCESS;
    }
    if (c.ok && memcmp(&c.s, &s, sizeof(s)) != 0) {
        c.ok = cudnnSetTensor4dDescriptor(c.xd, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, s.N, s.C, s.H, s.W) == CUDNN_STATUS_SUCCESS &&
               cudnnSetTensor4dDescriptor(c.yd, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, s.N, s.K, s.H, s.W) == CUDNN_STATUS_SUCCESS &&
               cudnnSetFilter4dDescriptor(c.wd, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, s.K, s.C, 3, 3) == CUDNN_STATUS_SUCCESS &&
               cudnnSetConvolution2dDescriptor(c.cd, 1, 1, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT) == CUDNN_STATUS_SUCCESS &&
               cudnnSetConvolutionMathType(c.cd, CUDNN_FMA_MATH) == CUDNN_STATUS_SUCCESS;
        c.s = s;
    }
    return c;
}

static cudnnConvolutionFwdAlgo_t cudnn_algo(int v) {
    switch (v) {
        case V_CUDNN_IMPLICIT_GEMM: return CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
        case V_CUDNN_IMPLICIT_PRECOMP_GEMM: return CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
        case V_CUDNN_GEMM: return CUDNN_CONVOLUTION_FWD_ALGO_GEMM;
        case V_CUDNN_DIRECT: return CUDNN_CONVOLUTION_FWD_ALGO_DIRECT;
        case V_CUDNN_FFT: return CUDNN_CONVOLUTION_FWD_ALGO_FFT;
        case V_CUDNN_FFT_TILING: return CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING;
        case V_CUDNN_WINOGRAD: return CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD;
        default: return CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED;
    }
}

// workspace for the forced algorithm; false if cuDNN does not support it for this shape
static bool cudnn_ws(int v, const ConvShape& s, size_t& bytes) {
    CudnnCtx& c = cudnn_ctx(s);
    if (!c.ok) return false;
    return cudnnGetConvolutionForwardWorkspaceSize(c.h, c.xd, c.wd, c.cd, c.yd, cudnn_algo(v), &bytes) ==
           CUDNN_STATUS_SUCCESS;
}

static bool cudnn_forward(int v, const float* x, const float* w, float* y, void* ws, const ConvShape& s,
                          cudaStream_t st) {
    size_t bytes = 0;
    if (!cudnn_ws(v, s, bytes)) return false;
    CudnnCtx& c = cudnn_ctx(s);
    const float one = 1.f, zero = 0.f;
    cudnnSetStream(c.h, st);
    return cudnnConvolutionForward(c.h, &one, c.xd, x, c.wd, w, c.cd, cudnn_algo(v), ws, bytes, &zero, c.yd, y) ==
           CUDNN_STATUS_SUCCESS;
}
#endif

// =======================================================================================
// variant info + dispatch
// =======================================================================================
const char* variant_name(int v) {
    static const char* names[V_COUNT] = {"C0_naive_direct",       "C1_tiled_direct",
                                         "C2_im2col_gemm",        "C3_implicit_gemm",
                                         "C4_winograd",           "cudnn_implicit_gemm",
                                         "cudnn_implicit_precomp_gemm", "cudnn_gemm",
                                         "cudnn_direct",          "cudnn_fft",
                                         "cudnn_fft_tiling",      "cudnn_winograd",
                                         "cudnn_winograd_nonfused"};
    return (v >= 0 && v < V_COUNT) ? names[v] : "invalid";
}

const char* variant_plan_step(int v) {
    static const char* steps[V_OWN_COUNT] = {"K1", "K2", "K3", "K4", "K5"};
    if (v >= 0 && v < V_OWN_COUNT) return steps[v];
    return "cudnn";
}

bool variant_available(int v) {
    if (v < 0 || v >= V_COUNT) return false;
#if defined(HAVE_CUDNN) && !defined(EMU)
    return true;
#else
    return v < V_OWN_COUNT;
#endif
}

int variant_kernels(int v) {
    switch (v) {
        case V_C2_IM2COL: return 2;
        case V_C4_WINOGRAD: return 4;
        default: return v < V_OWN_COUNT ? 1 : 0;
    }
}

const char* variant_phase_name(int v, int phase) {
    if (phase < 0) return "all";
    if (v == V_C2_IM2COL) return phase == 0 ? "im2col" : "gemm";
    if (v == V_C4_WINOGRAD) {
        static const char* p[4] = {"filter_tf", "input_tf", "gemm", "output_tf"};
        return phase < 4 ? p[phase] : "invalid";
    }
    return "all";
}

bool variant_block_tunable(int v) { return v == V_C0_NAIVE; }
int variant_fixed_block(int v) { return (v == V_C0_NAIVE || v >= V_OWN_COUNT) ? 0 : 256; }   // 0 for cuDNN: its choice

static int wino_tiles(const ConvShape& s) { return s.N * CEIL_DIV(s.H, 2) * CEIL_DIV(s.W, 2); }

size_t variant_workspace_bytes(int v, const ConvShape& s) {
    if (v == V_C2_IM2COL) return (size_t)9 * s.C * s.N * s.H * s.W * sizeof(float);
    if (v == V_C4_WINOGRAD) {
        const size_t T = wino_tiles(s);
        return 16 * ((size_t)s.K * s.C + (size_t)s.C * T + (size_t)s.K * T) * sizeof(float);
    }
#if defined(HAVE_CUDNN) && !defined(EMU)
    size_t b = 0;
    if (v >= V_OWN_COUNT && cudnn_ws(v, s, b)) return b;
#endif
    return 0;
}

double conv_flops(const ConvShape& s) { return 2.0 * s.N * s.K * (double)s.H * s.W * s.C * 9; }

double variant_alg_flops(int v, const ConvShape& s, int phase) {
    const double direct = conv_flops(s);
    if (v == V_C2_IM2COL) return phase == 0 ? 0.0 : direct;   // im2col only copies
    if (v != V_C4_WINOGRAD) return direct;
    const double T = wino_tiles(s), K = s.K, C = s.C;
    // adds/muls per element of each transform, counted from the kernels above
    const double ph[4] = {42.0 * K * C, 32.0 * C * T, 2.0 * 16 * K * C * T, 24.0 * K * T};
    if (phase >= 0 && phase < 4) return ph[phase];
    return ph[0] + ph[1] + ph[2] + ph[3];
}

bool variant_supported(int v, const ConvShape& s, int block) {
    if (!variant_available(v)) return false;
    if (s.N <= 0 || s.C <= 0 || s.H <= 0 || s.W <= 0 || s.K <= 0) return false;
    // 32-bit element offsets inside the kernels
    if ((double)s.N * s.C * s.H * s.W >= 2147483647.0 || (double)s.N * s.K * s.H * s.W >= 2147483647.0) return false;
    switch (v) {
        case V_C0_NAIVE: return block == 64 || block == 128 || block == 256 || block == 512;
        case V_C1_TILED: return s.C % TD_CT == 0 && s.K % TD_KT == 0 && s.N <= 65535;
        case V_C2_IM2COL:
        case V_C3_IMPLICIT: return s.K % GB_M == 0 && (9 * s.C) % GB_K == 0;
        case V_C4_WINOGRAD: return s.K % GB_M == 0 && s.C % GB_K == 0 && (double)wino_tiles(s) * s.C < 2147483647.0;
        default: {
#if defined(HAVE_CUDNN) && !defined(EMU)
            size_t b = 0;
            return cudnn_ws(v, s, b);
#else
            return false;
#endif
        }
    }
}

bool launch_conv(int v, const float* x, const float* w, float* y, void* ws, const ConvShape& s, int block,
                 int phase, cudaStream_t st) {
    if (!variant_supported(v, s, block)) return false;
    const int N = s.N, C = s.C, H = s.H, W = s.W, K = s.K;
    const bool all = phase < 0;
    switch (v) {
        case V_C0_NAIVE: {
            const long long total = (long long)N * K * H * W;
            KLAUNCH(k_naive_direct, dim3((unsigned)CEIL_DIV(total, block)), dim3(block), 0, st, x, w, y, N, C, H, W, K);
            return true;
        }
        case V_C1_TILED: {
            const dim3 grid(CEIL_DIV(H, TD_T) * CEIL_DIV(W, TD_T), K / TD_KT, N);
            KLAUNCH(k_tiled_direct, grid, dim3(256), 0, st, x, w, y, N, C, H, W, K);
            return true;
        }
        case V_C2_IM2COL:
        case V_C3_IMPLICIT: {
            float* col = static_cast<float*>(ws);
            const int Nc = N * H * W;
            GemmArgs g{w, v == V_C2_IM2COL ? col : x, y, K, Nc, 9 * C, 0, 0, 0, C, H, W};
            const dim3 grid(CEIL_DIV(Nc, GB_N), K / GB_M, 1);
            if (v == V_C2_IM2COL) {
                if (all || phase == 0) {
                    const long long total = (long long)Nc * C * 9;
                    KLAUNCH(k_im2col, dim3((unsigned)CEIL_DIV(total, 256)), dim3(256), 0, st, x, col, N, C, H, W);
                }
                if (all || phase == 1) {
                    auto k1 = k_sgemm<false, true>;
                    KLAUNCH(k1, grid, dim3(256), 0, st, g);
                }
            } else {
                auto k1 = k_sgemm<true, true>;
                KLAUNCH(k1, grid, dim3(256), 0, st, g);
            }
            return true;
        }
        case V_C4_WINOGRAD: {
            const int T = wino_tiles(s);
            float* U = static_cast<float*>(ws);
            float* V = U + (size_t)16 * K * C;
            float* Mb = V + (size_t)16 * C * T;
            if (all || phase == 0)
                KLAUNCH(k_wino_filter, dim3(CEIL_DIV(K * C, 256)), dim3(256), 0, st, w, U, K, C);
            if (all || phase == 1)
                KLAUNCH(k_wino_input, dim3((unsigned)CEIL_DIV((long long)T * C, 256)), dim3(256), 0, st, x, V, N, C, H, W);
            if (all || phase == 2) {
                GemmArgs g{U, V, Mb, K, T, C, (size_t)K * C, (size_t)C * T, (size_t)K * T, C, H, W};
                auto k1 = k_sgemm<false, false>;
                KLAUNCH(k1, dim3(CEIL_DIV(T, GB_N), K / GB_M, 16), dim3(256), 0, st, g);
            }
            if (all || phase == 3)
                KLAUNCH(k_wino_output, dim3((unsigned)CEIL_DIV((long long)T * K, 256)), dim3(256), 0, st, Mb, y, N, K, H, W);
            return true;
        }
        default:
#if defined(HAVE_CUDNN) && !defined(EMU)
            return cudnn_forward(v, x, w, y, ws, s, st);
#else
            return false;
#endif
    }
}

void launch_marker(cudaStream_t st) { KLAUNCH(conv_marker, dim3(1), dim3(32), 0, st); }
