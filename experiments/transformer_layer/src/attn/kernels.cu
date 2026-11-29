#include "kernels.cuh"
#include <math.h>
#include <stdint.h>
#include <string.h>

#define CEIL_DIV(a, b) (((a) + (b) - 1) / (b))

// ---------------------------------------------------------------------------------------
// small PTX wrappers (sm_80+): mma.sync m16n8k16, ldmatrix.trans, cp.async, ex2.approx.
// Each has a CPU twin in emu.cuh for the -DEMU build.
// ---------------------------------------------------------------------------------------
#if defined(EMU) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define HAVE_SM80 1
#else
#define HAVE_SM80 0
#endif
#if defined(EMU) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
#define HAVE_SM70 1
#else
#define HAVE_SM70 0
#endif

// D(16x8 f32) += A(16x16 f16, row) * B(16x8 f16, col). Fragment layout: see emu_mma_16816.
__device__ __forceinline__ void mma_16816(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#ifdef EMU
    emu_mma_16816(d, a, b0, b1, d);
#elif HAVE_SM80
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

// Two 8x8 b16 tiles, transposed on the way into registers (lanes 0-15 give the 16 row addresses).
__device__ __forceinline__ void ldsm_x2_trans(uint32_t& r0, uint32_t& r1, const __half* p) {
#ifdef EMU
    emu_ldmatrix_x2_trans(r0, r1, p);
#elif HAVE_SM80
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
#endif
}

// Four 8x8 b16 tiles; lanes 8m..8m+7 give the row addresses of matrix m.
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const __half* p) {
#ifdef EMU
    emu_ldmatrix_x4(r0, r1, r2, r3, p, false);
#elif HAVE_SM80
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
#endif
}
__device__ __forceinline__ void ldsm_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const __half* p) {
#ifdef EMU
    emu_ldmatrix_x4(r0, r1, r2, r3, p, true);
#elif HAVE_SM80
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
#endif
}
// cp.async that also allocates in L1 (.ca). A7/A8 use .cg (L2 only).
__device__ __forceinline__ void cp_async16_ca(void* smem, const void* gmem) {
#ifdef EMU
    memcpy(smem, gmem, 16);
#elif HAVE_SM80
    const unsigned a = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(a), "l"(gmem));
#endif
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
#ifdef EMU
    memcpy(smem, gmem, 16);
#elif HAVE_SM80
    const unsigned a = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(a), "l"(gmem));
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if !defined(EMU) && HAVE_SM80
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N> __device__ __forceinline__ void cp_async_wait() {
#if !defined(EMU) && HAVE_SM80
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

__device__ __forceinline__ float ex2_approx(float x) {
#ifdef EMU
    return exp2f(x);
#else
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
#endif
}

__device__ __forceinline__ uint32_t ld32(const __half* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    uint32_t r;
    memcpy(&r, &h, 4);
    return r;
}

// ---------------------------------------------------------------------------------------
// online-softmax (max, norm) pair, as in the softmax ladder (used by A2's softmax pass)
// ---------------------------------------------------------------------------------------
struct MD { float m; float d; };
__device__ __forceinline__ MD md_identity() { MD r; r.m = -INFINITY; r.d = 0.f; return r; }
__device__ __forceinline__ MD md_combine(MD a, MD b) {
    float m = fmaxf(a.m, b.m);
    float da = (a.m == -INFINITY) ? 0.f : a.d * expf(a.m - m);
    float db = (b.m == -INFINITY) ? 0.f : b.d * expf(b.m - m);
    MD r; r.m = m; r.d = da + db;
    return r;
}
__device__ __forceinline__ void md_update(MD& s, float x) {
    if (x > s.m) { s.d = s.d * expf(s.m - x); s.m = x; }
    s.d += expf(x - s.m);
}
__device__ __forceinline__ MD warp_md_allreduce(MD v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        MD t;
        t.m = __shfl_xor_sync(0xffffffffu, v.m, o);
        t.d = __shfl_xor_sync(0xffffffffu, v.d, o);
        v = md_combine(v, t);
    }
    return v;
}
template <int BLOCK> __device__ __forceinline__ MD block_md_allreduce(MD v, MD* smem) {
    v = warp_md_allreduce(v);
    constexpr int NW = BLOCK / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    MD r = (lane < NW) ? smem[lane] : md_identity();
    return warp_md_allreduce(r);
}

// =======================================================================================
// Unfused rungs: S = scale * Q K^T  ->  P = softmax(S) (in place)  ->  O = P V
// S is BH x N x N fp16 in global memory: written once and read at least twice per call.
// causal: QK^T skips j > i (whole tiles in A1/A2), softmax only reads j <= i and writes P = 0 up to
// the end of the row's 64-wide tile (the tiled PV reads up to there), PV stops at the diagonal.
// =======================================================================================
__device__ __forceinline__ int causal_len(int i, int N, int causal) { return causal ? i + 1 : N; }
// end of the zero fill after a causal row (= end of its 64-key tile, what A1/A2's PV GEMM reads)
__device__ __forceinline__ int causal_zero_end(int i, int N, int causal) {
    return causal ? min(N, (i / 64 + 1) * 64) : N;
}

// ---- A0: one thread per S element / per O element, thread-per-row 3-pass softmax
template <int D>
__global__ void k_qk_naive(const __half* __restrict__ Q, const __half* __restrict__ K, __half* __restrict__ S,
                           int N, float scale, int causal) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const size_t bh = blockIdx.z;
    if (i >= N || j >= N || (causal && j > i)) return;
    const __half* q = Q + (bh * N + i) * D;
    const __half* k = K + (bh * N + j) * D;
    float acc = 0.f;
    for (int d = 0; d < D; d++) acc += __half2float(q[d]) * __half2float(k[d]);
    S[(bh * N + i) * N + j] = __float2half(acc * scale);
}

__global__ void k_softmax_naive(__half* __restrict__ S, long long R, int N, int causal) {
    const long long row = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= R) return;
    const int i = (int)(row % N), len = causal_len(i, N, causal), zend = causal_zero_end(i, N, causal);
    __half* x = S + row * N;
    float mx = -INFINITY;
    for (int c = 0; c < len; c++) mx = fmaxf(mx, __half2float(x[c]));
    float norm = 0.f;
    for (int c = 0; c < len; c++) norm += expf(__half2float(x[c]) - mx);
    for (int c = 0; c < len; c++) x[c] = __float2half(expf(__half2float(x[c]) - mx) / norm);
    for (int c = len; c < zend; c++) x[c] = __float2half(0.f);
}

template <int D>
__global__ void k_pv_naive(const __half* __restrict__ P, const __half* __restrict__ V, __half* __restrict__ O,
                           int N, int causal) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const size_t bh = blockIdx.z;
    if (i >= N || d >= D) return;
    const __half* p = P + (bh * N + i) * N;
    const __half* v = V + bh * N * D + d;
    const int len = causal_len(i, N, causal);
    float acc = 0.f;
    for (int j = 0; j < len; j++) acc += __half2float(p[j]) * __half2float(v[(size_t)j * D]);
    O[(bh * N + i) * D + d] = __float2half(acc);
}

// ---- A1: shared-memory tiled, register-blocked batched GEMM, fp16 in/out, fp32 accumulate
// C = alpha * A * op(B), A: M x Kd, op(B) = B^T (B stored Nc x Kd) if B_T, else B (Kd x Nc). C: M x Nc.
// 64x64 C tile per 256-thread block, BK = 16, each thread a 4x4 sub-tile.
// Needs M, Nc multiples of 64 and Kd a multiple of 16 (always true here: N % 64 == 0, D in {64,128}).
// causal: B_T (= QK^T) skips C tiles entirely above the diagonal; !B_T (= PV) stops the k loop at the
// diagonal tile (P is 0 beyond it).
template <bool B_T>
__global__ void __launch_bounds__(256) k_gemm_tiled(const __half* __restrict__ A, const __half* __restrict__ B,
                                                    __half* __restrict__ C, int M, int Nc, int Kd, size_t sA,
                                                    size_t sB, size_t sC, float alpha, int causal) {
    constexpr int BM = 64, BN = 64, BK = 16;
    __shared__ float As[BK][BM + 4];
    __shared__ float Bs[BK][BN + 4];
    const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    if (B_T && causal && n0 > m0 + BM - 1) return;  // whole tile above the diagonal (block-uniform)
    const int kmax = (!B_T && causal) ? min(Kd, m0 + BM) : Kd;
    A += blockIdx.z * sA;
    B += blockIdx.z * sB;
    C += blockIdx.z * sC;
    float acc[4][4];
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int c = 0; c < 4; c++) acc[r][c] = 0.f;

    for (int k0 = 0; k0 < kmax; k0 += BK) {
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const int idx = tid + l * 256;  // 0..1023 = 64 rows x 16 k
            const int r = idx / BK, c = idx % BK;
            As[c][r] = __half2float(A[(size_t)(m0 + r) * Kd + k0 + c]);
            if (B_T) {
                Bs[c][r] = __half2float(B[(size_t)(n0 + r) * Kd + k0 + c]);
            } else {
                const int kk = idx / BN, n = idx % BN;
                Bs[kk][n] = __half2float(B[(size_t)(k0 + kk) * Nc + n0 + n]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; k++) {
            float a[4], b[4];
#pragma unroll
            for (int r = 0; r < 4; r++) a[r] = As[k][ty * 4 + r];
#pragma unroll
            for (int c = 0; c < 4; c++) b[c] = Bs[k][tx * 4 + c];
#pragma unroll
            for (int r = 0; r < 4; r++)
#pragma unroll
                for (int c = 0; c < 4; c++) acc[r][c] += a[r] * b[c];
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int c = 0; c < 4; c += 2)
            *reinterpret_cast<__half2*>(&C[(size_t)(m0 + ty * 4 + r) * Nc + n0 + tx * 4 + c]) =
                __floats2half2_rn(alpha * acc[r][c], alpha * acc[r][c + 1]);
}

// ---- A2: block-per-row online softmax with warp-shuffle all-reduce (softmax ladder S3 on fp16
// storage, i.e. S8 with accurate expf), in place
template <int BLOCK>
__global__ void __launch_bounds__(BLOCK) k_softmax_shfl(__half* __restrict__ S, int N, int causal) {
    __shared__ MD sm[32];
    __half* x = S + (size_t)blockIdx.x * N;
    const int i = (int)(blockIdx.x % N), len = causal_len(i, N, causal), zend = causal_zero_end(i, N, causal);
    const int tid = threadIdx.x;
    MD s = md_identity();
    for (int c = tid; c < len; c += BLOCK) md_update(s, __half2float(x[c]));
    s = block_md_allreduce<BLOCK>(s, sm);
    for (int c = tid; c < len; c += BLOCK) x[c] = __float2half(expf(__half2float(x[c]) - s.m) / s.d);
    for (int c = len + tid; c < zend; c += BLOCK) x[c] = __float2half(0.f);
}

// =======================================================================================
// Fused rungs: one kernel, S and P never leave the chip. Global traffic ~ Q, K, V, O only
// (plus K/V re-reads, served by L2).
// =======================================================================================

// ---- A3: one thread per query row; every thread streams K and V (warp-uniform loads, L1/L2
// broadcast) and does the online-softmax update per key (rescales O when the max moves).
template <int D>
__global__ void k_fused_row(const __half* __restrict__ Q, const __half* __restrict__ K,
                            const __half* __restrict__ V, __half* __restrict__ O, int N, float scale, int causal) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t bh = blockIdx.y;
    if (i >= N) return;
    const __half* Kb = K + bh * N * D;
    const __half* Vb = V + bh * N * D;
    float q[D], o[D];
#pragma unroll
    for (int d = 0; d < D; d++) { q[d] = __half2float(Q[(bh * N + i) * D + d]) * scale; o[d] = 0.f; }
    float m = -INFINITY, l = 0.f;
    const int len = causal_len(i, N, causal);
    for (int j = 0; j < len; j++) {
        const __half2* kr = reinterpret_cast<const __half2*>(Kb + (size_t)j * D);
        float s = 0.f;
#pragma unroll
        for (int d = 0; d < D / 2; d++) {
            const float2 kf = __half22float2(kr[d]);
            s += q[2 * d] * kf.x + q[2 * d + 1] * kf.y;
        }
        if (s > m) {
            const float a = expf(m - s);
            l *= a;
#pragma unroll
            for (int d = 0; d < D; d++) o[d] *= a;
            m = s;
        }
        const float p = expf(s - m);
        l += p;
        const __half2* vr = reinterpret_cast<const __half2*>(Vb + (size_t)j * D);
#pragma unroll
        for (int d = 0; d < D / 2; d++) {
            const float2 vf = __half22float2(vr[d]);
            o[2 * d] += p * vf.x;
            o[2 * d + 1] += p * vf.y;
        }
    }
    const float inv = 1.f / l;
    __half2* o2 = reinterpret_cast<__half2*>(O + (bh * N + i) * D);
#pragma unroll
    for (int d = 0; d < D / 2; d++) o2[d] = __floats2half2_rn(o[2 * d] * inv, o[2 * d + 1] * inv);
}

// ---- A4: FlashAttention-1 style on CUDA cores. BR query rows per block (one per thread), BC = 32
// keys per K/V tile, converted to fp32 in smem and shared by the whole block (cuts K/V re-reads by BR),
// one O rescale per tile instead of per key. causal: tiles past the block's last row are skipped,
// keys past each thread's row are masked.
template <int D, int BR>
__global__ void __launch_bounds__(BR) k_fused_tiled(const __half* __restrict__ Q, const __half* __restrict__ K,
                                                    const __half* __restrict__ V, __half* __restrict__ O, int N,
                                                    float scale, int causal) {
    constexpr int BC = 32;
    __shared__ __align__(16) float Ks[BC * D];
    __shared__ __align__(16) float Vs[BC * D];
    const int tid = threadIdx.x;
    const int i = blockIdx.x * BR + tid;  // N % BR == 0, so every thread has a row
    const size_t bh = blockIdx.y;
    float q[D], o[D];
#pragma unroll
    for (int d = 0; d < D; d++) { q[d] = __half2float(Q[(bh * N + i) * D + d]) * scale; o[d] = 0.f; }
    float m = -INFINITY, l = 0.f;
    const int jend = causal ? (blockIdx.x + 1) * BR : N;
    for (int j0 = 0; j0 < jend; j0 += BC) {
        __syncthreads();  // everyone is done with the previous tile
        const uint4* Kg = reinterpret_cast<const uint4*>(K + (bh * N + j0) * D);
        const uint4* Vg = reinterpret_cast<const uint4*>(V + (bh * N + j0) * D);
        for (int x = tid; x < BC * D / 8; x += BR) {
            uint4 rk = Kg[x], rv = Vg[x];
            const __half2* hk = reinterpret_cast<const __half2*>(&rk);
            const __half2* hv = reinterpret_cast<const __half2*>(&rv);
#pragma unroll
            for (int u = 0; u < 4; u++) {
                float2 fk = __half22float2(hk[u]), fv = __half22float2(hv[u]);
                Ks[x * 8 + 2 * u] = fk.x; Ks[x * 8 + 2 * u + 1] = fk.y;
                Vs[x * 8 + 2 * u] = fv.x; Vs[x * 8 + 2 * u + 1] = fv.y;
            }
        }
        __syncthreads();
        // scores for this tile (all threads read the same smem word -> broadcast, no conflicts)
        float s[BC];
        float mt = m;
#pragma unroll
        for (int jj = 0; jj < BC; jj++) {
            float acc = 0.f;
#pragma unroll
            for (int d = 0; d < D; d++) acc += q[d] * Ks[jj * D + d];
            s[jj] = (causal && j0 + jj > i) ? -INFINITY : acc;
            mt = fmaxf(mt, s[jj]);
        }
        const float a = expf(m - mt);  // 0 on the first tile (m = -inf); key 0 is never masked
        l *= a;
#pragma unroll
        for (int d = 0; d < D; d++) o[d] *= a;
#pragma unroll
        for (int jj = 0; jj < BC; jj++) {
            const float p = expf(s[jj] - mt);  // masked: exp(-inf) = 0
            l += p;
#pragma unroll
            for (int d = 0; d < D; d++) o[d] += p * Vs[jj * D + d];
        }
        m = mt;
    }
    const float inv = 1.f / l;
    __half2* o2 = reinterpret_cast<__half2*>(O + (bh * N + i) * D);
#pragma unroll
    for (int d = 0; d < D / 2; d++) o2[d] = __floats2half2_rn(o[2 * d] * inv, o[2 * d + 1] * inv);
}
// ---- A5: tensor cores through the WMMA API. 4 warps x 16 query rows, BC = 64 keys per tile.
// Q fragments stay in registers; S = QK^T (WMMA) is stored to smem, the online softmax runs on
// smem (lane pair per row), P goes back to smem as fp16, and because the WMMA accumulator layout
// is opaque, rescaling O by alpha also needs a store -> scale -> reload through smem.
// causal: K/V tiles past the block's last query row are skipped; the diagonal tile is masked.
template <int D> struct WmmaCfg {
    static constexpr int BR = 64, BC = 64, LDK = D + 8, LDP = BC + 8, SW = (BC > D ? BC : D) + 4;
    static constexpr size_t SMEM = 2 * BC * LDK * 2 + 4 * 16 * LDP * 2 + 4 * 16 * SW * 4;
};

template <int D>
__global__ void __launch_bounds__(128) k_wmma(const __half* __restrict__ Q, const __half* __restrict__ K,
                                              const __half* __restrict__ V, __half* __restrict__ O, int N,
                                              float scale, int causal) {
#if HAVE_SM70
    using namespace nvcuda;
    typedef WmmaCfg<D> C;
    constexpr int BC = C::BC, LDK = C::LDK, LDP = C::LDP, SW = C::SW;
    DYN_SMEM(__half, Ks);                                     // [BC][LDK]
    __half* Vs = Ks + BC * LDK;                               // [BC][LDK]
    __half* Ps = Vs + BC * LDK;                               // [4 warps][16][LDP]
    float* Sc = reinterpret_cast<float*>(Ps + 4 * 16 * LDP);  // [4 warps][16][SW] scratch (S, then O)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t bh = blockIdx.y;
    const int q0 = blockIdx.x * C::BR + warp * 16;
    const __half* Kb = K + bh * N * D;
    const __half* Vb = V + bh * N * D;
    __half* Pw = Ps + warp * 16 * LDP;
    float* Sw = Sc + warp * 16 * SW;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qf[D / 16];
#pragma unroll
    for (int kk = 0; kk < D / 16; kk++) wmma::load_matrix_sync(qf[kk], Q + (bh * N + q0) * D + kk * 16, D);
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> of[D / 16];
#pragma unroll
    for (int dt = 0; dt < D / 16; dt++) wmma::fill_fragment(of[dt], 0.f);

    const int r = lane >> 1, hf = lane & 1;  // lanes 2r, 2r+1 own row r, half the columns each
    float m = -INFINITY, l = 0.f;

    const int jend = causal ? (blockIdx.x + 1) * C::BR : N;
    const int qrow = q0 + r;  // this lane pair's query row
    for (int j0 = 0; j0 < jend; j0 += BC) {
        __syncthreads();
        for (int x = tid; x < BC * D / 8; x += 128) {
            const int row = x / (D / 8), c8 = x % (D / 8);
            *reinterpret_cast<uint4*>(&Ks[row * LDK + c8 * 8]) =
                *reinterpret_cast<const uint4*>(&Kb[(size_t)(j0 + row) * D + c8 * 8]);
            *reinterpret_cast<uint4*>(&Vs[row * LDK + c8 * 8]) =
                *reinterpret_cast<const uint4*>(&Vb[(size_t)(j0 + row) * D + c8 * 8]);
        }
        __syncthreads();

        // S (16 x BC) = Q K^T  -> smem
#pragma unroll
        for (int nt = 0; nt < BC / 16; nt++) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf;
            wmma::fill_fragment(sf, 0.f);
#pragma unroll
            for (int kk = 0; kk < D / 16; kk++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kf;  // K^T
                wmma::load_matrix_sync(kf, Ks + nt * 16 * LDK + kk * 16, LDK);
                wmma::mma_sync(sf, qf[kk], kf, sf);
            }
            wmma::store_matrix_sync(Sw + nt * 16, sf, SW, wmma::mem_row_major);
        }
        __syncwarp();

        // online softmax on smem
        const float* srow = Sw + r * SW + hf * (BC / 2);
        const int kfirst = j0 + hf * (BC / 2);  // key index of srow[0]
        // causal: keys > qrow are masked; the pair always has key j0 <= qrow, so its max is finite
        const int cmax = causal ? max(0, min(BC / 2, qrow - kfirst + 1)) : BC / 2;
        float mx = -INFINITY;
#pragma unroll
        for (int c = 0; c < BC / 2; c++) if (c < cmax) mx = fmaxf(mx, srow[c]);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        const float m_new = fmaxf(m, mx * scale);
        const float alpha = expf(m - m_new);
        __half* prow = Pw + r * LDP + hf * (BC / 2);
        float sum = 0.f;
#pragma unroll
        for (int c = 0; c < BC / 2; c++) {
            const float p = (c < cmax) ? expf(srow[c] * scale - m_new) : 0.f;
            sum += p;
            prow[c] = __float2half(p);
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        l = l * alpha + sum;
        m = m_new;
        __syncwarp();  // S fully read and P fully written before the scratch is reused for O

        // O *= alpha (row-wise) through the scratch
#pragma unroll
        for (int dt = 0; dt < D / 16; dt++) wmma::store_matrix_sync(Sw + dt * 16, of[dt], SW, wmma::mem_row_major);
        __syncwarp();
        float* orow = Sw + r * SW + hf * (D / 2);
#pragma unroll
        for (int c = 0; c < D / 2; c++) orow[c] *= alpha;
        __syncwarp();
#pragma unroll
        for (int dt = 0; dt < D / 16; dt++) wmma::load_matrix_sync(of[dt], Sw + dt * 16, SW, wmma::mem_row_major);

        // O += P V
#pragma unroll
        for (int kk = 0; kk < BC / 16; kk++) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pf;
            wmma::load_matrix_sync(pf, Pw + kk * 16, LDP);
#pragma unroll
            for (int dt = 0; dt < D / 16; dt++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vf;
                wmma::load_matrix_sync(vf, Vs + kk * 16 * LDK + dt * 16, LDK);
                wmma::mma_sync(of[dt], pf, vf, of[dt]);
            }
        }
        __syncwarp();  // P / scratch reads done before the next tile overwrites them
    }

    // epilogue: O / l -> fp16
#pragma unroll
    for (int dt = 0; dt < D / 16; dt++) wmma::store_matrix_sync(Sw + dt * 16, of[dt], SW, wmma::mem_row_major);
    __syncwarp();
    const float inv = 1.f / l;
    const float* orow = Sw + r * SW + hf * (D / 2);
    __half* og = O + (bh * N + q0 + r) * D + hf * (D / 2);
#pragma unroll
    for (int c = 0; c < D / 2; c += 2)
        *reinterpret_cast<__half2*>(og + c) = __floats2half2_rn(orow[c] * inv, orow[c + 1] * inv);
#endif
}

// ---- A6 / A7 / A8: FlashAttention-2 style register dataflow with raw mma.sync m16n8k16.
// 4 warps, each owns 16 query rows (BR = 64); K/V tiles of BC = 64 keys in smem, padded rows
// (LDK = D + 8 halves) so the per-lane 32-bit K loads and the ldmatrix row reads are conflict-free.
//  * Q A-fragments are loaded once from global into registers.
//  * S accumulators (16 x 64 per warp = 8 n-tiles x 4 floats per lane) stay in registers.
//    Lane holds rows g = lane/4 and g+8; the 4 lanes of a quad share a row -> max via 2 shuffles.
//  * P is repacked from the S accumulator layout straight into A-fragments (no smem).
//  * V B-fragments come from ldmatrix.trans (V is row-major [key][dim] in smem).
//  * Row sums stay per-lane partial until the end (one quad reduction per row in total).
// causal: tiles past the block's last query row are skipped; only the diagonal tile is masked.
// ASYNC (A7): two K/V stages, the next tile's cp.async is in flight while this one is computed.
// EXP2 (A8): exp(x*scale - m) -> ex2.approx(x*scale*log2e - m'), one FFMA + one MUFU op.
template <int D, bool ASYNC> struct MmaCfg {
    static constexpr int BR = 64, BC = 64, LDK = D + 8, STAGES = ASYNC ? 2 : 1;
    static constexpr size_t SMEM = (size_t)STAGES * 2 * BC * LDK * 2;
};

template <int D, bool ASYNC, bool EXP2>
__global__ void __launch_bounds__(128) k_mma(const __half* __restrict__ Q, const __half* __restrict__ K,
                                             const __half* __restrict__ V, __half* __restrict__ O, int N,
                                             float scale, int causal) {
#if HAVE_SM80
    typedef MmaCfg<D, ASYNC> C;
    constexpr int BC = C::BC, LDK = C::LDK;
    DYN_SMEM(__half, smem);  // [STAGES][K tile, V tile][BC][LDK]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const size_t bh = blockIdx.y;
    const int q0 = blockIdx.x * C::BR + warp * 16;
    const __half* Kb = K + bh * N * D;
    const __half* Vb = V + bh * N * D;

    uint32_t qa[D / 16][4];
    const __half* Qw = Q + (bh * N + q0) * D;
#pragma unroll
    for (int kk = 0; kk < D / 16; kk++) {
        qa[kk][0] = ld32(Qw + g * D + kk * 16 + 2 * t);
        qa[kk][1] = ld32(Qw + (g + 8) * D + kk * 16 + 2 * t);
        qa[kk][2] = ld32(Qw + g * D + kk * 16 + 2 * t + 8);
        qa[kk][3] = ld32(Qw + (g + 8) * D + kk * 16 + 2 * t + 8);
    }
    float oacc[D / 8][4];
#pragma unroll
    for (int dn = 0; dn < D / 8; dn++) oacc[dn][0] = oacc[dn][1] = oacc[dn][2] = oacc[dn][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY;  // running max of rows g, g+8 (in the exponent's units)
    float l0 = 0.f, l1 = 0.f;              // this lane's partial row sums
    const float sl = EXP2 ? scale * 1.4426950408889634f : scale;

    // copy K/V tile starting at key j0 into stage st (16-byte chunks)
    auto load_tile = [&](int st, int j0) {
        __half* Ks = smem + st * 2 * BC * LDK;
        __half* Vs = Ks + BC * LDK;
        for (int x = tid; x < BC * D / 8; x += 128) {
            const int row = x / (D / 8), c8 = x % (D / 8);
            const size_t gofs = (size_t)(j0 + row) * D + c8 * 8;
            if (ASYNC) {
                cp_async16(&Ks[row * LDK + c8 * 8], Kb + gofs);
                cp_async16(&Vs[row * LDK + c8 * 8], Vb + gofs);
            } else {
                *reinterpret_cast<uint4*>(&Ks[row * LDK + c8 * 8]) = *reinterpret_cast<const uint4*>(Kb + gofs);
                *reinterpret_cast<uint4*>(&Vs[row * LDK + c8 * 8]) = *reinterpret_cast<const uint4*>(Vb + gofs);
            }
        }
    };

    const int T = causal ? blockIdx.x + 1 : N / BC;  // BR == BC: block x's diagonal tile is tile x
    if (ASYNC) { load_tile(0, 0); cp_async_commit(); }
    for (int it = 0; it < T; it++) {
        const int st = ASYNC ? (it & 1) : 0;
        if (ASYNC) {
            if (it + 1 < T) {
                load_tile((it + 1) & 1, (it + 1) * BC);
                cp_async_commit();
                cp_async_wait<1>();  // tile 'it' has landed (only the prefetch may be in flight)
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
        } else {
            __syncthreads();
            load_tile(0, it * BC);
            __syncthreads();
        }
        const __half* Ks = smem + st * 2 * BC * LDK;
        const __half* Vs = Ks + BC * LDK;

        // S = Q K^T
        float s[BC / 8][4];
#pragma unroll
        for (int nt = 0; nt < BC / 8; nt++) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < D / 16; kk++) {
                const __half* kp = Ks + (nt * 8 + g) * LDK + kk * 16 + 2 * t;
                mma_16816(s[nt], qa[kk], ld32(kp), ld32(kp + 8));
            }
        }

        if (causal && it == (int)blockIdx.x) {  // diagonal tile: mask key > query
#pragma unroll
            for (int nt = 0; nt < BC / 8; nt++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int key = it * BC + nt * 8 + 2 * t + (e & 1);
                    const int row = q0 + g + (e >= 2 ? 8 : 0);
                    if (key > row) s[nt][e] = -INFINITY;
                }
        }

        // online softmax in registers (masked scores give exp(-inf) = 0)
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < BC / 8; nt++) {
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
#pragma unroll
        for (int o = 1; o <= 2; o <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
        }
        const float mn0 = fmaxf(m0, mx0 * sl), mn1 = fmaxf(m1, mx1 * sl);
        float a0, a1;
        if (EXP2) { a0 = ex2_approx(m0 - mn0); a1 = ex2_approx(m1 - mn1); }
        else { a0 = expf(m0 - mn0); a1 = expf(m1 - mn1); }
        m0 = mn0; m1 = mn1;
        float rs0 = 0.f, rs1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < BC / 8; nt++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const float mm = (e < 2) ? mn0 : mn1;
                s[nt][e] = EXP2 ? ex2_approx(fmaf(s[nt][e], sl, -mm)) : expf(s[nt][e] * sl - mm);
            }
            rs0 += s[nt][0] + s[nt][1];
            rs1 += s[nt][2] + s[nt][3];
        }
        l0 = l0 * a0 + rs0;
        l1 = l1 * a1 + rs1;
#pragma unroll
        for (int dn = 0; dn < D / 8; dn++) {
            oacc[dn][0] *= a0; oacc[dn][1] *= a0;
            oacc[dn][2] *= a1; oacc[dn][3] *= a1;
        }

        // O += P V   (P's accumulator layout == the A-fragment layout of a 16x16 k-step)
#pragma unroll
        for (int k2 = 0; k2 < BC / 16; k2++) {
            uint32_t pa[4];
            pa[0] = pack_half2(s[2 * k2][0], s[2 * k2][1]);
            pa[1] = pack_half2(s[2 * k2][2], s[2 * k2][3]);
            pa[2] = pack_half2(s[2 * k2 + 1][0], s[2 * k2 + 1][1]);
            pa[3] = pack_half2(s[2 * k2 + 1][2], s[2 * k2 + 1][3]);
            const __half* vrow = Vs + (k2 * 16 + (lane & 15)) * LDK;
#pragma unroll
            for (int dn = 0; dn < D / 8; dn++) {
                uint32_t b0, b1;
                ldsm_x2_trans(b0, b1, vrow + dn * 8);
                mma_16816(oacc[dn], pa, b0, b1);
            }
        }
        if (ASYNC) __syncthreads();  // stage 'st' is refilled by the prefetch issued next iteration
    }

    // epilogue: finish the row sums across the quad, normalise, store fp16
#pragma unroll
    for (int o = 1; o <= 2; o <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    }
    const float inv0 = 1.f / l0, inv1 = 1.f / l1;
    __half* o0 = O + (bh * N + q0 + g) * D + 2 * t;
    __half* o1 = o0 + 8 * D;
#pragma unroll
    for (int dn = 0; dn < D / 8; dn++) {
        *reinterpret_cast<__half2*>(o0 + dn * 8) = __floats2half2_rn(oacc[dn][0] * inv0, oacc[dn][1] * inv0);
        *reinterpret_cast<__half2*>(o1 + dn * 8) = __floats2half2_rn(oacc[dn][2] * inv1, oacc[dn][3] * inv1);
    }
#endif
}

// ---- A10a-e: A9 (register dataflow + exp2, sync loads) with one or more of three changes that the
// Nsight data pointed at (each can be switched on alone, so the gain can be attributed):
//   ASYNC  (A10a) double-buffered cp.async.ca with HALF-size K/V tiles (BC = 32): the same 18-36 KB of
//          smem as A9, so 4 blocks/SM still fit, where A7/A8 (2 x 64-key stages, .cg) dropped to 2.
//   X4     (A10b) ldmatrix.x4 for both K (non-trans) and V (trans): 4x fewer shared-load instructions
//          for K than A9's 32-bit loads, 2x fewer for V.
//   NW = 8 (A10c) 128 query rows per block (8 warps x 16 rows, 256 threads): every K/V tile in smem is
//          used by twice as many rows, so L2->smem traffic halves; registers per thread do not change.
// Layouts are strided so the fused transformer layer can read Q/K/V straight out of the QKV GEMM
// output and write O already merged: element (bh, row, d) is at base + (bh/H)*sb + (bh%H)*sh + row*sr + d.
template <int D, int NW, int BC, bool ASYNC, bool X4>
struct Mma2Cfg {
    static constexpr int BR = NW * 16, LDK = D + 8, STAGES = ASYNC ? 2 : 1, THREADS = NW * 32;
    static constexpr size_t SMEM = (size_t)STAGES * 2 * BC * LDK * 2;
    static_assert(BR % BC == 0, "query tile must be a multiple of the key tile");
};

template <int D, int NW, int BC, bool ASYNC, bool X4>
__global__ void __launch_bounds__(NW * 32) k_mma2(const __half* __restrict__ Q, const __half* __restrict__ K,
                                                  const __half* __restrict__ V, __half* __restrict__ O, int N,
                                                  float scale, int causal, AttnLayout Li, AttnLayout Lo) {
#if HAVE_SM80
    typedef Mma2Cfg<D, NW, BC, ASYNC, X4> C;
    constexpr int LDK = C::LDK, TH = C::THREADS;
    DYN_SMEM(__half, smem);  // [STAGES][K tile, V tile][BC][LDK]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int bh = blockIdx.y;
    const long long bi = (long long)(bh / Li.H) * Li.sb + (long long)(bh % Li.H) * Li.sh;
    const long long bo = (long long)(bh / Lo.H) * Lo.sb + (long long)(bh % Lo.H) * Lo.sh;
    const int blk0 = blockIdx.x * C::BR;
    const int q0 = blk0 + warp * 16;
    const __half* Kb = K + bi;
    const __half* Vb = V + bi;

    uint32_t qa[D / 16][4];
    const __half* Qw = Q + bi + (long long)q0 * Li.sr;
#pragma unroll
    for (int kk = 0; kk < D / 16; kk++) {
        qa[kk][0] = ld32(Qw + (long long)g * Li.sr + kk * 16 + 2 * t);
        qa[kk][1] = ld32(Qw + (long long)(g + 8) * Li.sr + kk * 16 + 2 * t);
        qa[kk][2] = ld32(Qw + (long long)g * Li.sr + kk * 16 + 2 * t + 8);
        qa[kk][3] = ld32(Qw + (long long)(g + 8) * Li.sr + kk * 16 + 2 * t + 8);
    }
    float oacc[D / 8][4];
#pragma unroll
    for (int dn = 0; dn < D / 8; dn++) oacc[dn][0] = oacc[dn][1] = oacc[dn][2] = oacc[dn][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    const float sl = scale * 1.4426950408889634f;

    auto load_tile = [&](int st, int j0) {
        __half* Ks = smem + st * 2 * BC * LDK;
        __half* Vs = Ks + BC * LDK;
        for (int x = tid; x < BC * D / 8; x += TH) {
            const int row = x / (D / 8), c8 = x % (D / 8);
            const long long gofs = (long long)(j0 + row) * Li.sr + c8 * 8;
            if (ASYNC) {
                cp_async16_ca(&Ks[row * LDK + c8 * 8], Kb + gofs);
                cp_async16_ca(&Vs[row * LDK + c8 * 8], Vb + gofs);
            } else {
                *reinterpret_cast<uint4*>(&Ks[row * LDK + c8 * 8]) = *reinterpret_cast<const uint4*>(Kb + gofs);
                *reinterpret_cast<uint4*>(&Vs[row * LDK + c8 * 8]) = *reinterpret_cast<const uint4*>(Vb + gofs);
            }
        }
    };

    const int T = causal ? (blk0 + C::BR) / BC : N / BC;  // causal: keys up to the block's last row
    if (ASYNC) { load_tile(0, 0); cp_async_commit(); }
    for (int it = 0; it < T; it++) {
        const int st = ASYNC ? (it & 1) : 0;
        if (ASYNC) {
            if (it + 1 < T) {
                load_tile((it + 1) & 1, (it + 1) * BC);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
        } else {
            __syncthreads();
            load_tile(0, it * BC);
            __syncthreads();
        }
        const __half* Ks = smem + st * 2 * BC * LDK;
        const __half* Vs = Ks + BC * LDK;
        const int j0 = it * BC;
        // causal: this warp's 16 rows see none of this tile -> skip (warp-uniform), else mask if needed
        const bool active = !causal || j0 <= q0 + 15;
        if (active) {
            float s[BC / 8][4];
#pragma unroll
            for (int nt = 0; nt < BC / 8; nt++) {
                s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
                if (X4) {
#pragma unroll
                    for (int kk = 0; kk < D / 16; kk += 2) {
                        uint32_t b0, b1, b2, b3;
                        ldsm_x4(b0, b1, b2, b3,
                                Ks + (nt * 8 + (lane & 7)) * LDK + (kk + (lane >> 4)) * 16 + ((lane >> 3) & 1) * 8);
                        mma_16816(s[nt], qa[kk], b0, b1);
                        mma_16816(s[nt], qa[kk + 1], b2, b3);
                    }
                } else {
#pragma unroll
                    for (int kk = 0; kk < D / 16; kk++) {
                        const __half* kp = Ks + (nt * 8 + g) * LDK + kk * 16 + 2 * t;
                        mma_16816(s[nt], qa[kk], ld32(kp), ld32(kp + 8));
                    }
                }
            }
            if (causal && j0 + BC - 1 > q0) {
#pragma unroll
                for (int nt = 0; nt < BC / 8; nt++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int key = j0 + nt * 8 + 2 * t + (e & 1);
                        const int row = q0 + g + (e >= 2 ? 8 : 0);
                        if (key > row) s[nt][e] = -INFINITY;
                    }
            }
            float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < BC / 8; nt++) {
                mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
                mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
            }
#pragma unroll
            for (int o = 1; o <= 2; o <<= 1) {
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
            }
            const float mn0 = fmaxf(m0, mx0 * sl), mn1 = fmaxf(m1, mx1 * sl);
            // a row whose keys so far are all masked keeps m = -inf; use 0 so exp2(-inf - 0) = 0, not NaN
            const float ms0 = mn0 == -INFINITY ? 0.f : mn0, ms1 = mn1 == -INFINITY ? 0.f : mn1;
            const float a0 = ex2_approx(m0 - ms0), a1 = ex2_approx(m1 - ms1);
            m0 = mn0; m1 = mn1;
            float rs0 = 0.f, rs1 = 0.f;
#pragma unroll
            for (int nt = 0; nt < BC / 8; nt++) {
#pragma unroll
                for (int e = 0; e < 4; e++) s[nt][e] = ex2_approx(fmaf(s[nt][e], sl, -((e < 2) ? ms0 : ms1)));
                rs0 += s[nt][0] + s[nt][1];
                rs1 += s[nt][2] + s[nt][3];
            }
            l0 = l0 * a0 + rs0;
            l1 = l1 * a1 + rs1;
#pragma unroll
            for (int dn = 0; dn < D / 8; dn++) {
                oacc[dn][0] *= a0; oacc[dn][1] *= a0;
                oacc[dn][2] *= a1; oacc[dn][3] *= a1;
            }
#pragma unroll
            for (int k2 = 0; k2 < BC / 16; k2++) {
                uint32_t pa[4];
                pa[0] = pack_half2(s[2 * k2][0], s[2 * k2][1]);
                pa[1] = pack_half2(s[2 * k2][2], s[2 * k2][3]);
                pa[2] = pack_half2(s[2 * k2 + 1][0], s[2 * k2 + 1][1]);
                pa[3] = pack_half2(s[2 * k2 + 1][2], s[2 * k2 + 1][3]);
                if (X4) {
                    const __half* vrow = Vs + (k2 * 16 + (lane & 15)) * LDK + (lane >> 4) * 8;
#pragma unroll
                    for (int dn = 0; dn < D / 8; dn += 2) {
                        uint32_t b0, b1, b2, b3;
                        ldsm_x4_trans(b0, b1, b2, b3, vrow + dn * 8);
                        mma_16816(oacc[dn], pa, b0, b1);
                        mma_16816(oacc[dn + 1], pa, b2, b3);
                    }
                } else {
                    const __half* vrow = Vs + (k2 * 16 + (lane & 15)) * LDK;
#pragma unroll
                    for (int dn = 0; dn < D / 8; dn++) {
                        uint32_t b0, b1;
                        ldsm_x2_trans(b0, b1, vrow + dn * 8);
                        mma_16816(oacc[dn], pa, b0, b1);
                    }
                }
            }
        }
        if (ASYNC) __syncthreads();
    }
#pragma unroll
    for (int o = 1; o <= 2; o <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    }
    const float inv0 = 1.f / l0, inv1 = 1.f / l1;
    __half* o0 = O + bo + (long long)(q0 + g) * Lo.sr + 2 * t;
    __half* o1 = o0 + 8LL * Lo.sr;
#pragma unroll
    for (int dn = 0; dn < D / 8; dn++) {
        *reinterpret_cast<__half2*>(o0 + dn * 8) = __floats2half2_rn(oacc[dn][0] * inv0, oacc[dn][1] * inv0);
        *reinterpret_cast<__half2*>(o1 + dn * 8) = __floats2half2_rn(oacc[dn][2] * inv1, oacc[dn][3] * inv1);
    }
#endif
}

// =======================================================================================
// host side
// =======================================================================================
static int dev_cc() {
#ifdef EMU
    return 89;
#else
    int d = 0, ma = 0, mi = 0;
    cudaGetDevice(&d);
    cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, d);
    cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, d);
    return ma * 10 + mi;
#endif
}
static size_t dev_smem_optin() {
#ifdef EMU
    return 99 * 1024;
#else
    int d = 0, v = 0;
    cudaGetDevice(&d);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, d);
    return (size_t)v;
#endif
}

const char* variant_name(int v) {
    static const char* names[V_COUNT] = {"A0_naive_unfused", "A1_tiled_gemm", "A2_unfused_best",
                                         "A3_fused_row",     "A4_fused_tiled", "A5_wmma",
                                         "A6_mma_regs",      "A7_cp_async",   "A8_exp2",
                                         "A9_exp2_sync",     "A10a_async_half", "A10b_ldsm_x4",
                                         "A10c_br128",       "A10d_br128_x4",   "A10e_all"};
    return (v >= 0 && v < V_COUNT) ? names[v] : "invalid";
}
const char* variant_plan_step(int v) {
    static const char* steps[V_COUNT] = {"K1", "", "", "K2", "K3", "K4", "", "", "", "", "", "", "", "", ""};
    return (v >= 0 && v < V_COUNT) ? steps[v] : "";
}

int variant_kernels(int v) { return v <= V_A2_UNFUSED_BEST ? 3 : 1; }
bool variant_block_tunable(int v) { return v == V_A3_FUSED_ROW || v == V_A4_FUSED_TILED; }
int variant_fixed_block(int v) {
    if (v == V_A10C_BR128 || v == V_A10D_BR128_X4 || v == V_A10E_ALL) return 256;
    return v >= V_A5_WMMA ? 128 : 256;
}

size_t variant_workspace_bytes(int v, int BH, int N, int) {
    return v <= V_A2_UNFUSED_BEST ? (size_t)BH * N * N * sizeof(__half) : 0;
}

static size_t variant_smem(int v, int D) {
    if (v == V_A5_WMMA) return D == 64 ? WmmaCfg<64>::SMEM : WmmaCfg<128>::SMEM;
    if (v == V_A6_MMA || v == V_A9_EXP2_SYNC) return D == 64 ? MmaCfg<64, false>::SMEM : MmaCfg<128, false>::SMEM;
    if (v == V_A7_CPASYNC || v == V_A8_EXP2) return D == 64 ? MmaCfg<64, true>::SMEM : MmaCfg<128, true>::SMEM;
    if (v >= V_A10A_ASYNC_HALF) {  // A10a/e: 2 x 32-key stages; A10b/c/d: 1 x 64-key stage
        const bool half = (v == V_A10A_ASYNC_HALF || v == V_A10E_ALL);
        return (size_t)(half ? 2 : 1) * 2 * (half ? 32 : 64) * (D + 8) * 2;
    }
    return 0;
}

bool variant_supported(int v, int BH, int N, int D, int block) {
    if (v < 0 || v >= V_COUNT || BH <= 0 || BH > 65535 || N <= 0) return false;
    if (D != 64 && D != 128) return false;
    if (N % 64) return false;
    if ((v == V_A10C_BR128 || v == V_A10D_BR128_X4 || v == V_A10E_ALL) && N % 128) return false;
    switch (v) {
        case V_A3_FUSED_ROW: if (block != 64 && block != 128 && block != 256) return false; break;
        case V_A4_FUSED_TILED: if ((block != 64 && block != 128) || N % block) return false; break;
        default: break;
    }
    if (v == V_A5_WMMA && dev_cc() < 70) return false;
    if (v >= V_A6_MMA && dev_cc() < 80) return false;
    if (variant_smem(v, D) > dev_smem_optin()) return false;
    return true;
}

// raise the dynamic-smem limit once per kernel instantiation when it needs more than 48 KB
template <class F> static void smem_optin(F kfn, size_t bytes) {
    if (bytes > 48 * 1024) cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
}

template <int D, int NW, int BC, bool AS, bool X4>
static void launch_mma2_t(const __half* q, const __half* k, const __half* v, __half* o, int BH, int N, int causal,
                          AttnLayout Li, AttnLayout Lo, cudaStream_t s) {
    typedef Mma2Cfg<D, NW, BC, AS, X4> C;
    auto k1 = k_mma2<D, NW, BC, AS, X4>;
    static bool once = (smem_optin(k1, C::SMEM), true);
    (void)once;
    const float scale = 1.f / sqrtf((float)D);
    KLAUNCH(k1, dim3(N / C::BR, BH), dim3(C::THREADS), C::SMEM, s, q, k, v, o, N, scale, causal, Li, Lo);
}
template <int D>
static bool launch_mma2(int v, const __half* q, const __half* k, const __half* vv, __half* o, int BH, int N,
                        int causal, AttnLayout Li, AttnLayout Lo, cudaStream_t s) {
    switch (v) {
        case V_A9_EXP2_SYNC:    launch_mma2_t<D, 4, 64, false, false>(q, k, vv, o, BH, N, causal, Li, Lo, s); return true;
        case V_A10A_ASYNC_HALF: launch_mma2_t<D, 4, 32, true, false>(q, k, vv, o, BH, N, causal, Li, Lo, s); return true;
        case V_A10B_LDSM_X4:    launch_mma2_t<D, 4, 64, false, true>(q, k, vv, o, BH, N, causal, Li, Lo, s); return true;
        case V_A10C_BR128:      launch_mma2_t<D, 8, 64, false, false>(q, k, vv, o, BH, N, causal, Li, Lo, s); return true;
        case V_A10D_BR128_X4:   launch_mma2_t<D, 8, 64, false, true>(q, k, vv, o, BH, N, causal, Li, Lo, s); return true;
        case V_A10E_ALL:        launch_mma2_t<D, 8, 32, true, true>(q, k, vv, o, BH, N, causal, Li, Lo, s); return true;
    }
    return false;
}

template <int D>
static bool launch_d(int v, const void* q_, const void* k_, const void* v_, void* o_, void* ws, int BH, int N,
                     int block, int causal, cudaStream_t s) {
    const float scale = 1.f / sqrtf((float)D);
    const __half* qh = static_cast<const __half*>(q_);
    const __half* kh = static_cast<const __half*>(k_);
    const __half* vh = static_cast<const __half*>(v_);
    __half* oh = static_cast<__half*>(o_);
    __half* S = static_cast<__half*>(ws);
    const long long R = (long long)BH * N;  // rows of S
    const size_t sQ = (size_t)N * D, sS = (size_t)N * N;

    switch (v) {
        case V_A0_NAIVE: {
            auto k1 = k_qk_naive<D>;
            KLAUNCH(k1, dim3(N / 16, N / 16, BH), dim3(16, 16), 0, s, qh, kh, S, N, scale, causal);
            auto k2 = k_softmax_naive;
            KLAUNCH(k2, dim3((unsigned)CEIL_DIV(R, 256)), dim3(256), 0, s, S, R, N, causal);
            auto k3 = k_pv_naive<D>;
            KLAUNCH(k3, dim3(D / 32, N / 8, BH), dim3(32, 8), 0, s, S, vh, oh, N, causal);
            return true;
        }
        case V_A1_TILED:
        case V_A2_UNFUSED_BEST: {
            auto k1 = k_gemm_tiled<true>;
            KLAUNCH(k1, dim3(N / 64, N / 64, BH), dim3(256), 0, s, qh, kh, S, N, N, D, sQ, sQ, sS, scale, causal);
            if (v == V_A1_TILED) {
                auto k2 = k_softmax_naive;
                KLAUNCH(k2, dim3((unsigned)CEIL_DIV(R, 256)), dim3(256), 0, s, S, R, N, causal);
            } else {
                auto k2 = k_softmax_shfl<256>;
                KLAUNCH(k2, dim3((unsigned)R), dim3(256), 0, s, S, N, causal);
            }
            auto k3 = k_gemm_tiled<false>;
            KLAUNCH(k3, dim3(D / 64, N / 64, BH), dim3(256), 0, s, S, vh, oh, N, D, N, sS, sQ, sQ, 1.f, causal);
            return true;
        }
        case V_A3_FUSED_ROW: {
            auto k1 = k_fused_row<D>;
            KLAUNCH(k1, dim3(CEIL_DIV(N, block), BH), dim3(block), 0, s, qh, kh, vh, oh, N, scale, causal);
            return true;
        }
        case V_A4_FUSED_TILED: {
            if (block == 64) {
                auto k1 = k_fused_tiled<D, 64>;
                KLAUNCH(k1, dim3(N / 64, BH), dim3(64), 0, s, qh, kh, vh, oh, N, scale, causal);
            } else {
                auto k1 = k_fused_tiled<D, 128>;
                KLAUNCH(k1, dim3(N / 128, BH), dim3(128), 0, s, qh, kh, vh, oh, N, scale, causal);
            }
            return true;
        }
        case V_A5_WMMA: {
            auto k1 = k_wmma<D>;
            const size_t sm = WmmaCfg<D>::SMEM;
            static bool once = (smem_optin(k1, sm), true);
            (void)once;
            KLAUNCH(k1, dim3(N / 64, BH), dim3(128), sm, s, qh, kh, vh, oh, N, scale, causal);
            return true;
        }
        case V_A6_MMA: {
            auto k1 = k_mma<D, false, false>;
            const size_t sm = MmaCfg<D, false>::SMEM;
            static bool once = (smem_optin(k1, sm), true);
            (void)once;
            KLAUNCH(k1, dim3(N / 64, BH), dim3(128), sm, s, qh, kh, vh, oh, N, scale, causal);
            return true;
        }
        case V_A9_EXP2_SYNC: {
            auto k1 = k_mma<D, false, true>;
            const size_t sm = MmaCfg<D, false>::SMEM;
            static bool once = (smem_optin(k1, sm), true);
            (void)once;
            KLAUNCH(k1, dim3(N / 64, BH), dim3(128), sm, s, qh, kh, vh, oh, N, scale, causal);
            return true;
        }
        case V_A10A_ASYNC_HALF:
        case V_A10B_LDSM_X4:
        case V_A10C_BR128:
        case V_A10D_BR128_X4:
        case V_A10E_ALL: {
            const AttnLayout L{(long long)N * D, 0, D, 1};
            return launch_mma2<D>(v, qh, kh, vh, oh, BH, N, causal, L, L, s);
        }
        case V_A7_CPASYNC:
        case V_A8_EXP2: {
            const size_t sm = MmaCfg<D, true>::SMEM;
            if (v == V_A7_CPASYNC) {
                auto k1 = k_mma<D, true, false>;
                static bool once = (smem_optin(k1, sm), true);
                (void)once;
                KLAUNCH(k1, dim3(N / 64, BH), dim3(128), sm, s, qh, kh, vh, oh, N, scale, causal);
            } else {
                auto k1 = k_mma<D, true, true>;
                static bool once = (smem_optin(k1, sm), true);
                (void)once;
                KLAUNCH(k1, dim3(N / 64, BH), dim3(128), sm, s, qh, kh, vh, oh, N, scale, causal);
            }
            return true;
        }
    }
    return false;
}

bool launch_attention(int v, const void* q, const void* k, const void* vv, void* o, void* ws, int BH, int N, int D,
                      int block, int causal, cudaStream_t s) {
    if (!variant_supported(v, BH, N, D, block)) return false;
    if (!variant_block_tunable(v)) block = variant_fixed_block(v);
    return D == 64 ? launch_d<64>(v, q, k, vv, o, ws, BH, N, block, causal, s)
                   : launch_d<128>(v, q, k, vv, o, ws, BH, N, block, causal, s);
}

bool launch_attention_strided(int v, const void* q, const void* k, const void* vv, void* o, int BH, int N, int D,
                              int causal, AttnLayout in, AttnLayout out, cudaStream_t s) {
    if (v != V_A9_EXP2_SYNC && v < V_A10A_ASYNC_HALF) return false;
    if (!variant_supported(v, BH, N, D, 128)) return false;
    const __half* qh = static_cast<const __half*>(q);
    const __half* kh = static_cast<const __half*>(k);
    const __half* vh = static_cast<const __half*>(vv);
    __half* oh = static_cast<__half*>(o);
    return D == 64 ? launch_mma2<64>(v, qh, kh, vh, oh, BH, N, causal, in, out, s)
                   : launch_mma2<128>(v, qh, kh, vh, oh, BH, N, causal, in, out, s);
}
