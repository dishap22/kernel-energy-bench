#include "kernels.cuh"
#include "common.cuh"
#include <cuda_fp16.h>
#include <math.h>

static const size_t SMEM_CACHE_BYTES = 48 * 1024 - 1024;  // headroom for static smem

// ---------------------------------------------------------------------------------------
// (max, norm) pair: norm = sum_i exp(x_i - max). Combining two pairs rescales the one with
// the smaller max. Reducing the PAIR (not max and norm separately) is what keeps online
// softmax correct across threads.
// ---------------------------------------------------------------------------------------
struct MD { float m; float d; };

template <bool FAST> __device__ __forceinline__ float ex(float x) {
    return FAST ? __expf(x) : expf(x);
}

template <bool FAST> __device__ __forceinline__ MD md_combine(MD a, MD b) {
    float m = fmaxf(a.m, b.m);
    float da = (a.m == -INFINITY) ? 0.f : a.d * ex<FAST>(a.m - m);
    float db = (b.m == -INFINITY) ? 0.f : b.d * ex<FAST>(b.m - m);
    MD r; r.m = m; r.d = da + db;
    return r;
}

template <bool FAST> __device__ __forceinline__ void md_update(MD& s, float x) {
    if (x > s.m) { s.d = s.d * ex<FAST>(s.m - x); s.m = x; }
    s.d += ex<FAST>(x - s.m);
}

__device__ __forceinline__ MD md_identity() { MD r; r.m = -INFINITY; r.d = 0.f; return r; }

template <bool FAST> __device__ __forceinline__ MD warp_md_allreduce(MD v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        MD t;
        t.m = __shfl_xor_sync(0xffffffffu, v.m, o);
        t.d = __shfl_xor_sync(0xffffffffu, v.d, o);
        v = md_combine<FAST>(v, t);
    }
    return v;  // every lane holds the result
}

// Block-wide all-reduce: warp shuffle, one smem hop, then every warp re-reduces the
// per-warp partials itself (no broadcast + second __syncthreads needed). 'smem' >= 32 MD.
template <int BLOCK, bool FAST> __device__ __forceinline__ MD block_md_allreduce(MD v, MD* smem) {
    v = warp_md_allreduce<FAST>(v);
    constexpr int NW = BLOCK / 32;
    if (NW == 1) return v;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    MD r = (lane < NW) ? smem[lane] : md_identity();
    return warp_md_allreduce<FAST>(r);
}

// ---------------------------------- S0: naive -------------------------------------------
__global__ void s0_naive(const float* __restrict__ in, float* __restrict__ out, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    const float* x = in + (size_t)row * N;
    float* y = out + (size_t)row * N;
    float mx = -INFINITY;
    for (int c = 0; c < N; c++) mx = fmaxf(mx, x[c]);
    float norm = 0.f;
    for (int c = 0; c < N; c++) norm += expf(x[c] - mx);
    for (int c = 0; c < N; c++) y[c] = expf(x[c] - mx) / norm;
}

// ---------------------------------- S1: online ------------------------------------------
__global__ void s1_online(const float* __restrict__ in, float* __restrict__ out, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    const float* x = in + (size_t)row * N;
    float* y = out + (size_t)row * N;
    MD s = md_identity();
    for (int c = 0; c < N; c++) md_update<false>(s, x[c]);
    for (int c = 0; c < N; c++) y[c] = expf(x[c] - s.m) / s.d;
}

// ---------------------------------- S2: block + smem tree -------------------------------
template <int BLOCK>
__global__ void s2_block_smem(const float* __restrict__ in, float* __restrict__ out, int M, int N) {
    __shared__ float sm_m[BLOCK];
    __shared__ float sm_d[BLOCK];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const float* x = in + (size_t)row * N;
    float* y = out + (size_t)row * N;

    MD s = md_identity();
    for (int i = tid; i < N; i += BLOCK) md_update<false>(s, x[i]);
    sm_m[tid] = s.m; sm_d[tid] = s.d;
    __syncthreads();
    for (int st = BLOCK / 2; st > 0; st >>= 1) {
        if (tid < st) {
            MD a, b;
            a.m = sm_m[tid];      a.d = sm_d[tid];
            b.m = sm_m[tid + st]; b.d = sm_d[tid + st];
            MD c = md_combine<false>(a, b);
            sm_m[tid] = c.m; sm_d[tid] = c.d;
        }
        __syncthreads();
    }
    const float mx = sm_m[0], norm = sm_d[0];
    for (int i = tid; i < N; i += BLOCK) y[i] = expf(x[i] - mx) / norm;
}

// ---------------------------------- S3 / S7: shuffle (+ fast math) ----------------------
template <int BLOCK, bool FAST>
__global__ void s3_block_shfl(const float* __restrict__ in, float* __restrict__ out, int M, int N) {
    __shared__ MD sm[32];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const float* x = in + (size_t)row * N;
    float* y = out + (size_t)row * N;

    MD s = md_identity();
    for (int i = tid; i < N; i += BLOCK) md_update<FAST>(s, x[i]);
    s = block_md_allreduce<BLOCK, FAST>(s, sm);
    if (FAST) {
        const float inv = 1.f / s.d;
        for (int i = tid; i < N; i += BLOCK) y[i] = ex<true>(x[i] - s.m) * inv;
    } else {
        for (int i = tid; i < N; i += BLOCK) y[i] = expf(x[i] - s.m) / s.d;
    }
}

// ---------------------------------- S4: float4 ------------------------------------------
template <int BLOCK>
__global__ void s4_block_vec4(const float* __restrict__ in, float* __restrict__ out, int M, int N) {
    __shared__ MD sm[32];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int N4 = N >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(in + (size_t)row * N);
    float4* y4 = reinterpret_cast<float4*>(out + (size_t)row * N);

    MD s = md_identity();
    for (int i = tid; i < N4; i += BLOCK) {
        float4 v = x4[i];
        md_update<false>(s, v.x); md_update<false>(s, v.y);
        md_update<false>(s, v.z); md_update<false>(s, v.w);
    }
    s = block_md_allreduce<BLOCK, false>(s, sm);
    for (int i = tid; i < N4; i += BLOCK) {
        float4 v = x4[i], o;
        o.x = expf(v.x - s.m) / s.d; o.y = expf(v.y - s.m) / s.d;
        o.z = expf(v.z - s.m) / s.d; o.w = expf(v.w - s.m) / s.d;
        y4[i] = o;
    }
}

// ---------------------------------- S5: warp per row ------------------------------------
template <int BLOCK>
__global__ void s5_warp_row(const float* __restrict__ in, float* __restrict__ out, int M, int N) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (BLOCK / 32) + warp;
    if (row >= M) return;  // warp-uniform; no block-level sync in this kernel
    const float* x = in + (size_t)row * N;
    float* y = out + (size_t)row * N;

    MD s = md_identity();
    for (int i = lane; i < N; i += 32) md_update<false>(s, x[i]);
    s = warp_md_allreduce<false>(s);
    for (int i = lane; i < N; i += 32) y[i] = expf(x[i] - s.m) / s.d;
}

// ---------------------------------- S6: row cached in smem (single global read) ---------
template <int BLOCK>
__global__ void s6_smem_cache(const float* __restrict__ in, float* __restrict__ out, int M, int N) {
    extern __shared__ float row_s[];
    __shared__ MD sm[32];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const float* x = in + (size_t)row * N;
    float* y = out + (size_t)row * N;

    MD s = md_identity();
    for (int i = tid; i < N; i += BLOCK) {
        float v = x[i];
        row_s[i] = v;  // same thread reads this index back below -> no extra sync needed
        md_update<false>(s, v);
    }
    s = block_md_allreduce<BLOCK, false>(s, sm);
    for (int i = tid; i < N; i += BLOCK) y[i] = expf(row_s[i] - s.m) / s.d;
}

// ---------------------------------- S8: fp16 storage, fp32 math -------------------------
template <int BLOCK>
__global__ void s8_fp16(const __half* __restrict__ in, __half* __restrict__ out, int M, int N) {
    __shared__ MD sm[32];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int N2 = N >> 1;
    const __half2* x2 = reinterpret_cast<const __half2*>(in + (size_t)row * N);
    __half2* y2 = reinterpret_cast<__half2*>(out + (size_t)row * N);

    MD s = md_identity();
    for (int i = tid; i < N2; i += BLOCK) {
        float2 f = __half22float2(x2[i]);
        md_update<true>(s, f.x);
        md_update<true>(s, f.y);
    }
    s = block_md_allreduce<BLOCK, true>(s, sm);
    const float inv = 1.f / s.d;
    for (int i = tid; i < N2; i += BLOCK) {
        float2 f = __half22float2(x2[i]);
        y2[i] = __floats2half2_rn(ex<true>(f.x - s.m) * inv, ex<true>(f.y - s.m) * inv);
    }
}

// ---------------------------------------------------------------------------------------
#define BLOCK_SWITCH(blk, ...)                                     \
    switch (blk) {                                                 \
        case 32:   { constexpr int B = 32;   __VA_ARGS__; } break; \
        case 64:   { constexpr int B = 64;   __VA_ARGS__; } break; \
        case 128:  { constexpr int B = 128;  __VA_ARGS__; } break; \
        case 256:  { constexpr int B = 256;  __VA_ARGS__; } break; \
        case 512:  { constexpr int B = 512;  __VA_ARGS__; } break; \
        case 1024: { constexpr int B = 1024; __VA_ARGS__; } break; \
        default: return false;                                     \
    }

const char* variant_name(int v) {
    static const char* names[V_COUNT] = {
        "S0_naive", "S1_online", "S2_block_smem", "S3_block_shfl", "S4_block_vec4",
        "S5_warp_per_row", "S6_smem_cache", "S7_fastmath", "S8_fp16_io"};
    return (v >= 0 && v < V_COUNT) ? names[v] : "invalid";
}

bool variant_is_fp16(int v) { return v == V_S8_FP16; }

bool variant_supported(int v, int M, int N, int block) {
    if (v < 0 || v >= V_COUNT || M <= 0 || N <= 0) return false;
    if (block < 32 || block > 1024 || (block & (block - 1))) return false;
    switch (v) {
        case V_S4_VEC4:      return (N % 4) == 0;
        case V_S6_SMEMCACHE: return (size_t)N * sizeof(float) <= SMEM_CACHE_BYTES;
        case V_S8_FP16:      return (N % 2) == 0;
        default:             return true;
    }
}

bool launch_softmax(int v, const void* in, void* out, int M, int N, int block, cudaStream_t s) {
    if (!variant_supported(v, M, N, block)) return false;
    const float* fi = static_cast<const float*>(in);
    float* fo = static_cast<float*>(out);
    switch (v) {
        case V_S0_NAIVE:
            s0_naive<<<CEIL_DIV(M, block), block, 0, s>>>(fi, fo, M, N);
            return true;
        case V_S1_ONLINE:
            s1_online<<<CEIL_DIV(M, block), block, 0, s>>>(fi, fo, M, N);
            return true;
        case V_S2_SMEM:
            BLOCK_SWITCH(block, (s2_block_smem<B><<<M, B, 0, s>>>(fi, fo, M, N)));
            return true;
        case V_S3_SHFL:
            BLOCK_SWITCH(block, (s3_block_shfl<B, false><<<M, B, 0, s>>>(fi, fo, M, N)));
            return true;
        case V_S4_VEC4:
            BLOCK_SWITCH(block, (s4_block_vec4<B><<<M, B, 0, s>>>(fi, fo, M, N)));
            return true;
        case V_S5_WARPROW:
            BLOCK_SWITCH(block, (s5_warp_row<B><<<CEIL_DIV(M, B / 32), B, 0, s>>>(fi, fo, M, N)));
            return true;
        case V_S6_SMEMCACHE:
            BLOCK_SWITCH(block, (s6_smem_cache<B><<<M, B, (size_t)N * sizeof(float), s>>>(fi, fo, M, N)));
            return true;
        case V_S7_FASTMATH:
            BLOCK_SWITCH(block, (s3_block_shfl<B, true><<<M, B, 0, s>>>(fi, fo, M, N)));
            return true;
        case V_S8_FP16:
            BLOCK_SWITCH(block, (s8_fp16<B><<<M, B, 0, s>>>(static_cast<const __half*>(in),
                                                            static_cast<__half*>(out), M, N)));
            return true;
    }
    return false;
}
