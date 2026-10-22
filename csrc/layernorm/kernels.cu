#include "kernels.cuh"
#include "../softmax/common.cuh"
#include <math.h>

// Kernels follow github.com/aryagxr/cuda/tree/main/layernorm/kernels as closely as possible.
// Changes from that code:
//  * row offsets are computed in size_t, so M*N past 2^31 elements doesn't overflow
//  * EPSILON is LN_EPS (same value, 1e-6)
//  * L1: the variance reduction starts at stride blockDim.x/2 (the original starts at
//    blockDim.x and adds smem[tid + blockDim.x], which is past the reduced range)
//  * L3: adds the block-level reduction across warps. The original stops after the
//    warp shuffle, so with more than 32 threads each warp normalises with its own
//    partial sums (and only lane 0 holds even those)

#define WARP_SIZE 32

// ---------------------------------- L0: naive -------------------------------------------
__global__ void l0_naive(const float* __restrict__ X, float* __restrict__ P, int m, int n) {
    int row = threadIdx.x + (blockDim.x * blockIdx.x);
    if (row >= m) return;
    const float* x = X + (size_t)row * n;
    float* y = P + (size_t)row * n;

    float mean = 0.0;
    float var = 0.0;
    for (int col = 0; col < n; col++) mean += x[col];
    mean /= n;
    for (int col = 0; col < n; col++) var += (x[col] - mean) * (x[col] - mean);
    var /= n;
    // As in the original: var + EPSILON is a double, so this is a double-precision sqrt.
    float stddev = sqrt(var + (double)LN_EPS);
    for (int col = 0; col < n; col++) y[col] = (x[col] - mean) / stddev;
}

// ---------------------------------- L1: block + smem tree -------------------------------
// Tree reduction needs blockDim.x to be a power of two (<= 1024).
__global__ void l1_block_smem(const float* __restrict__ X, float* __restrict__ P, int m, int n) {
    __shared__ float smem[1024];
    int row = blockIdx.x;  // one block per row
    int tidx = threadIdx.x;
    if (row >= m) return;
    const float* row_in = X + (size_t)row * n;
    float* row_out = P + (size_t)row * n;

    float lmean = 0.0f;
    float lvar = 0.0f;
    // local sum and sum of squares
    for (int i = tidx; i < n; i += blockDim.x) {
        float a = row_in[i];
        lmean += a;
        lvar += (a * a);
    }

    __syncthreads();
    smem[tidx] = lmean;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tidx < stride) smem[tidx] += smem[tidx + stride];  // sum ends up in smem[0]
        __syncthreads();
    }
    float gmean = smem[0] / n;
    __syncthreads();

    smem[tidx] = lvar;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tidx < stride) smem[tidx] += smem[tidx + stride];
        __syncthreads();
    }
    float gvar = (smem[0] / n) - (gmean * gmean);
    float stddev = rsqrtf(gvar + LN_EPS);  // 1/stddev
    __syncthreads();

    for (int i = tidx; i < n; i += blockDim.x) row_out[i] = (row_in[i] - gmean) * stddev;
}

// ---------------------------------- L2: warp shuffle ------------------------------------
// blockDim.x must be a multiple of 32 (full-mask shuffles).
__global__ void l2_block_shfl(const float* __restrict__ X, float* __restrict__ P, int m, int n) {
    __shared__ float smem[1024];
    int row = blockIdx.x;  // one block per row
    int tidx = threadIdx.x;
    int warp_size = WARP_SIZE;
    if (row >= m) return;
    const float* row_in = X + (size_t)row * n;
    float* row_out = P + (size_t)row * n;

    float lmean = 0.0f;
    float lvar = 0.0f;
    for (int i = tidx; i < n; i += blockDim.x) {
        float a = row_in[i];
        lmean += a;
        lvar += (a * a);
    }
    __syncthreads();

    // ---- mean: warp-level shuffle, then the first warp combines the per-warp sums
    float lrmean = lmean;
    __syncthreads();
    for (int offset = warp_size / 2; offset > 0; offset /= 2)
        lrmean += __shfl_down_sync(0xffffffff, lrmean, offset);
    if (blockDim.x > warp_size) {
        if (tidx % warp_size == 0) smem[tidx / warp_size] = lrmean;
        __syncthreads();
        if (tidx < warp_size) {
            lrmean = (tidx < (blockDim.x + warp_size - 1) / warp_size) ? smem[tidx] : 0.0f;
            for (int offset = warp_size / 2; offset > 0; offset /= 2)
                lrmean += __shfl_down_sync(0xffffffff, lrmean, offset);
            if (tidx == 0) smem[0] = lrmean;
        }
    } else {
        if (tidx == 0) smem[0] = lrmean;
    }
    __syncthreads();
    float gmean = smem[0] / n;
    __syncthreads();

    // ---- sum of squares, same way
    float lrvar = lvar;
    for (int offset = warp_size / 2; offset > 0; offset /= 2)
        lrvar += __shfl_down_sync(0xffffffff, lrvar, offset);
    if (blockDim.x > warp_size) {
        if (tidx % warp_size == 0) smem[tidx / warp_size] = lrvar;
        __syncthreads();
        if (tidx < warp_size) {
            lrvar = (tidx < (blockDim.x + warp_size - 1) / warp_size) ? smem[tidx] : 0.0f;
            for (int offset = warp_size / 2; offset > 0; offset /= 2)
                lrvar += __shfl_down_sync(0xffffffff, lrvar, offset);
            if (tidx == 0) smem[0] = lrvar;
        }
    } else {
        if (tidx == 0) smem[0] = lrvar;
    }
    __syncthreads();

    float gvar = (smem[0] / n) - (gmean * gmean);
    gvar = fmaxf(gvar, 0.0f);
    float stddev = rsqrtf(gvar + LN_EPS);  // 1/stddev
    __syncthreads();

    for (int i = tidx; i < n; i += blockDim.x) row_out[i] = (row_in[i] - gmean) * stddev;
}

// ---------------------------------- L3: float4 ------------------------------------------
// blockDim.x must be a multiple of 32; rows must be 16-byte aligned (N % 4 == 0).
__global__ void l3_block_vec4(const float* __restrict__ X, float* __restrict__ P, int m, int n) {
    __shared__ float smem[2 * WARP_SIZE];
    int row = blockIdx.x;
    int tidx = threadIdx.x;
    if (row >= m) return;
    const float* row_in = X + (size_t)row * n;
    float* row_out = P + (size_t)row * n;
    float lmean = 0.0f;
    float lvar = 0.0f;

    int vec_iters = n / 4;
    // summing up the 4 elements loaded by each thread
    for (int i = tidx; i < vec_iters; i += blockDim.x) {
        float4 v = reinterpret_cast<const float4*>(row_in)[i];
        lmean += v.x + v.y + v.z + v.w;
        lvar += (v.x * v.x) + (v.y * v.y) + (v.z * v.z) + (v.w * v.w);
    }

    // reducing sum across warps
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        lmean += __shfl_down_sync(0xffffffff, lmean, offset);
        lvar += __shfl_down_sync(0xffffffff, lvar, offset);
    }

    // Added: combine the per-warp sums (as L2 does). smem[0..31] sums, smem[32..63] squares.
    const int lane = tidx % WARP_SIZE, warp = tidx / WARP_SIZE;
    const int nwarps = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;
    if (lane == 0) { smem[warp] = lmean; smem[WARP_SIZE + warp] = lvar; }
    __syncthreads();
    if (warp == 0) {
        lmean = (lane < nwarps) ? smem[lane] : 0.0f;
        lvar = (lane < nwarps) ? smem[WARP_SIZE + lane] : 0.0f;
        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
            lmean += __shfl_down_sync(0xffffffff, lmean, offset);
            lvar += __shfl_down_sync(0xffffffff, lvar, offset);
        }
        if (lane == 0) { smem[0] = lmean; smem[WARP_SIZE] = lvar; }
    }
    __syncthreads();
    lmean = smem[0];
    lvar = smem[WARP_SIZE];

    float gmean = lmean / n;
    float gvar = (lvar / n) - (gmean * gmean);
    float std_inv = rsqrtf(gvar + LN_EPS);

    for (int i = tidx; i < vec_iters; i += blockDim.x) {
        float4 v = reinterpret_cast<const float4*>(row_in)[i];
        v.x = (v.x - gmean) * std_inv;
        v.y = (v.y - gmean) * std_inv;
        v.z = (v.z - gmean) * std_inv;
        v.w = (v.w - gmean) * std_inv;
        reinterpret_cast<float4*>(row_out)[i] = v;
    }

    // remainder elements not included in vectors (none while N % 4 == 0 is required,
    // but kept from the original)
    for (int i = vec_iters * 4 + tidx; i < n; i += blockDim.x)
        row_out[i] = (row_in[i] - gmean) * std_inv;
}

// ---------------------------------------------------------------------------------------
const char* ln_variant_name(int v) {
    static const char* names[LN_COUNT] = {"L0_naive", "L1_block_smem", "L2_block_shfl", "L3_block_vec4"};
    return (v >= 0 && v < LN_COUNT) ? names[v] : "invalid";
}

bool ln_variant_is_fp16(int v) { return false; }

bool ln_variant_supported(int v, int M, int N, int block) {
    if (v < 0 || v >= LN_COUNT || M <= 0 || N <= 0) return false;
    if (block < 32 || block > 1024 || (block & (block - 1))) return false;
    switch (v) {
        case LN_L3_VEC4: return (N % 4) == 0;
        default:         return true;
    }
}

bool launch_layernorm(int v, const void* in, void* out, int M, int N, int block, cudaStream_t s) {
    if (!ln_variant_supported(v, M, N, block)) return false;
    const float* fi = static_cast<const float*>(in);
    float* fo = static_cast<float*>(out);
    switch (v) {
        case LN_L0_NAIVE: l0_naive<<<CEIL_DIV(M, block), block, 0, s>>>(fi, fo, M, N); return true;
        case LN_L1_SMEM:  l1_block_smem<<<M, block, 0, s>>>(fi, fo, M, N); return true;
        case LN_L2_SHFL:  l2_block_shfl<<<M, block, 0, s>>>(fi, fo, M, N); return true;
        case LN_L3_VEC4:  l3_block_vec4<<<M, block, 0, s>>>(fi, fo, M, N); return true;
    }
    return false;
}
