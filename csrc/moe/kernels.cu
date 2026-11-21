#include "kernels.cuh"
#include "../softmax/common.cuh"
#include <cuda_fp16.h>
#include <math.h>

// Every variant computes the same function (see kernels.cuh). Shared conventions:
//  * ties go to the lower expert id, so every variant picks the same experts
//  * k is a runtime value <= MOE_MAX_K; register arrays are MOE_MAX_K long and every loop over
//    them is unrolled with an `r < k` guard, so they stay in registers (a runtime index into a
//    register array would put it in local memory)
//  * weights are exp(x_r - x_0) / sum, with a real division (no fast maths anywhere)

// expert a (logit va) ranks above expert b: higher logit, ties to the lower id
__device__ __forceinline__ bool ranks_above(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

// ---------------------------------- R0: naive -------------------------------------------
// The structure of the PyTorch reference (softmax, then top-k, then renormalise), one thread
// per token. The "already picked" check reads back the ids this thread has written so far.
__global__ void r0_naive(const float* __restrict__ x, float* __restrict__ w, int* __restrict__ ids,
                         int M, int E, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    const float* xr = x + (size_t)row * E;
    float* wr = w + (size_t)row * k;
    int* ir = ids + (size_t)row * k;

    float mx = -INFINITY;
    for (int e = 0; e < E; e++) mx = fmaxf(mx, xr[e]);
    float sum = 0.f;
    for (int e = 0; e < E; e++) sum += expf(xr[e] - mx);

    float total = 0.f;
    for (int r = 0; r < k; r++) {
        float best = 0.f;
        int bi = -1;
        for (int e = 0; e < E; e++) {
            bool taken = false;
            for (int q = 0; q < r; q++) taken |= (ir[q] == e);
            if (taken) continue;
            const float p = expf(xr[e] - mx) / sum;
            if (bi < 0 || p > best) { best = p; bi = e; }  // strict >: the first (lowest id) max wins
        }
        ir[r] = bi;
        wr[r] = best;
        total += best;
    }
    for (int r = 0; r < k; r++) wr[r] /= total;
}

// ---------------------------------- R1: top-k on logits ---------------------------------
// R0 without the softmax: softmax is monotonic, so the top-k of the logits are the top-k of the
// probabilities, and the renormalisation cancels the denominator. 2k exps instead of E * (k + 1).
__global__ void r1_logit_topk(const float* __restrict__ x, float* __restrict__ w, int* __restrict__ ids,
                              int M, int E, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    const float* xr = x + (size_t)row * E;
    float* wr = w + (size_t)row * k;
    int* ir = ids + (size_t)row * k;

    for (int r = 0; r < k; r++) {
        float best = 0.f;
        int bi = -1;
        for (int e = 0; e < E; e++) {
            bool taken = false;
            for (int q = 0; q < r; q++) taken |= (ir[q] == e);
            if (taken) continue;
            const float v = xr[e];
            if (bi < 0 || v > best) { best = v; bi = e; }
        }
        ir[r] = bi;
        wr[r] = best;  // the logit for now
    }
    const float top = wr[0];
    float total = 0.f;
    for (int r = 0; r < k; r++) total += expf(wr[r] - top);
    for (int r = 0; r < k; r++) wr[r] = expf(wr[r] - top) / total;
}

// ---------------------------------- R2: register top-k ----------------------------------
// R1 in one pass: keep the k best so far sorted in registers and insert each logit.
__global__ void r2_reg_topk(const float* __restrict__ x, float* __restrict__ w, int* __restrict__ ids,
                            int M, int E, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    const float* xr = x + (size_t)row * E;
    float* wr = w + (size_t)row * k;
    int* ir = ids + (size_t)row * k;

    float tv[MOE_MAX_K];
    int ti[MOE_MAX_K];
#pragma unroll
    for (int r = 0; r < MOE_MAX_K; r++) { tv[r] = -INFINITY; ti[r] = -1; }

    for (int e = 0; e < E; e++) {
        float cv = xr[e];
        int ci = e;
        // find the first slot cv beats, then shift everything from there down by one.
        // strict >: an equal logit seen earlier has the lower id, so it stays ahead
        bool shifting = false;
#pragma unroll
        for (int r = 0; r < MOE_MAX_K; r++) {
            if (r < k && (shifting || ti[r] < 0 || cv > tv[r])) {
                const float t = tv[r]; tv[r] = cv; cv = t;
                const int u = ti[r]; ti[r] = ci; ci = u;
                shifting = true;
            }
        }
    }

    float ex[MOE_MAX_K];
    float total = 0.f;
#pragma unroll
    for (int r = 0; r < MOE_MAX_K; r++)
        if (r < k) { ex[r] = expf(tv[r] - tv[0]); total += ex[r]; }
#pragma unroll
    for (int r = 0; r < MOE_MAX_K; r++)
        if (r < k) { wr[r] = ex[r] / total; ir[r] = ti[r]; }
}

// ---------------------------------- R3-R6: G lanes per row ------------------------------
// G lanes (a power of 2 dividing 32) share a row; lane g of the group holds VPT logits in
// registers. Scalar loads: slot s holds expert g + G*s (lanes of a group read adjacent floats).
// VEC loads: slot s holds expert 4*(g + G*(s/4)) + s%4 (lanes read adjacent 16-byte chunks).
// Either way a lane's expert ids increase with s, so a strict > scan finds its lowest-id max.
// R3 is G = 32, VEC = false; R4 a smaller G; R5 adds VEC; R6 is R5 with T = __half.
template <bool VEC>
__device__ __forceinline__ int slot_expert(int s, int g, int G) {
    return VEC ? 4 * (g + G * (s >> 2)) + (s & 3) : g + G * s;
}

__device__ __forceinline__ float to_float(float v) { return v; }
__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }
template <typename T> __device__ __forceinline__ T from_float(float v);
template <> __device__ __forceinline__ float from_float<float>(float v) { return v; }
template <> __device__ __forceinline__ __half from_float<__half>(float v) { return __float2half(v); }

// 4 consecutive logits starting at p (16-byte aligned for float, 8-byte for half)
__device__ __forceinline__ void load4(const float* p, float* o) {
    const float4 t = *reinterpret_cast<const float4*>(p);
    o[0] = t.x; o[1] = t.y; o[2] = t.z; o[3] = t.w;
}
__device__ __forceinline__ void load4(const __half* p, float* o) {
    const uint2 t = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&t.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&t.y));
    o[0] = a.x; o[1] = a.y; o[2] = b.x; o[3] = b.y;
}

// a lane's VPT values of row xr (-inf for slots past E or for inactive lanes), in slot_expert order
template <int VPT, bool VEC, typename T>
__device__ __forceinline__ void load_row(const T* xr, bool active, int E, int g, int G, float* v) {
    if (VEC) {
#pragma unroll
        for (int c = 0; c < VPT / 4; c++) {
            const int e0 = slot_expert<true>(4 * c, g, G);
            if (active && e0 < E) {  // E % 4 == 0, so a chunk is all in or all out
                load4(xr + e0, v + 4 * c);
            } else {
#pragma unroll
                for (int q = 0; q < 4; q++) v[4 * c + q] = -INFINITY;
            }
        }
    } else {
#pragma unroll
        for (int s = 0; s < VPT; s++) {
            const int e = slot_expert<false>(s, g, G);
            v[s] = (active && e < E) ? to_float(xr[e]) : -INFINITY;
        }
    }
}

// what group_topk writes to w: R3-R6 write the weights from logits; the split variants write the raw
// top-k logits (R5_split_norm, normalised by a second kernel) or weights from probabilities (R5_split_softmax)
enum TopkOut { TOPK_WEIGHTS = 0, TOPK_LOGITS, TOPK_FROM_PROBS };

template <int VPT, bool VEC, int OUT, typename T>
__global__ void group_topk(const T* __restrict__ x, T* __restrict__ w, int* __restrict__ ids,
                           int M, int E, int k, int G) {
    const int g = threadIdx.x % G;  // lane within the row's group
    const int row = blockIdx.x * (blockDim.x / G) + threadIdx.x / G;
    // lanes past the last row still take part in the shuffles (full-warp masks), they just don't write
    const bool active = row < M;
    const T* xr = x + (size_t)(active ? row : 0) * E;

    float v[VPT];
    load_row<VPT, VEC>(xr, active, E, g, G, v);

    // k rounds of argmax over the group. every lane of the group ends each round with the winner
    float tv[MOE_MAX_K];
    int ti[MOE_MAX_K];
#pragma unroll
    for (int r = 0; r < MOE_MAX_K; r++) {
        if (r < k) {  // k is the same in every lane, so the shuffles below stay convergent
            float bv = v[0];
            int bi = slot_expert<VEC>(0, g, G);
#pragma unroll
            for (int s = 1; s < VPT; s++)
                if (v[s] > bv) { bv = v[s]; bi = slot_expert<VEC>(s, g, G); }
            // xor offsets below G stay inside the group
            for (int o = G / 2; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ranks_above(ov, oi, bv, bi)) { bv = ov; bi = oi; }
            }
            tv[r] = bv;
            ti[r] = bi;
            // the lane holding the winner drops it (only one slot of one lane matches)
#pragma unroll
            for (int s = 0; s < VPT; s++)
                if (slot_expert<VEC>(s, g, G) == bi) v[s] = -INFINITY;
        }
    }

    if (active && g == 0) {
        T* wr = w + (size_t)row * k;
        int* ir = ids + (size_t)row * k;
        if (OUT == TOPK_LOGITS) {
#pragma unroll
            for (int r = 0; r < MOE_MAX_K; r++)
                if (r < k) { wr[r] = from_float<T>(tv[r]); ir[r] = ti[r]; }
            return;
        }
        float ex[MOE_MAX_K];
        float total = 0.f;
#pragma unroll
        for (int r = 0; r < MOE_MAX_K; r++)
            if (r < k) { ex[r] = OUT == TOPK_FROM_PROBS ? tv[r] : expf(tv[r] - tv[0]); total += ex[r]; }
#pragma unroll
        for (int r = 0; r < MOE_MAX_K; r++)
            if (r < k) { wr[r] = from_float<T>(ex[r] / total); ir[r] = ti[r]; }
    }
}

// ---------------------------------- fusion ablation -------------------------------------
// R5_split_norm, kernel 2: one thread per row reads the k logits kernel 1 wrote (largest first) and
// overwrites them with exp(x_r - x_0) / sum, exactly R5's last step
__global__ void split_norm(float* __restrict__ w, int M, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    float* wr = w + (size_t)row * k;
    float tv[MOE_MAX_K], ex[MOE_MAX_K];
    float total = 0.f;
#pragma unroll
    for (int r = 0; r < MOE_MAX_K; r++)
        if (r < k) tv[r] = wr[r];
#pragma unroll
    for (int r = 0; r < MOE_MAX_K; r++)
        if (r < k) { ex[r] = expf(tv[r] - tv[0]); total += ex[r]; }
#pragma unroll
    for (int r = 0; r < MOE_MAX_K; r++)
        if (r < k) wr[r] = ex[r] / total;
}

// R5_split_softmax, kernel 1: softmax over all E experts with R5's layout (G lanes per row, float4
// loads), written to p with float4 stores
template <int VPT>
__global__ void group_softmax(const float* __restrict__ x, float* __restrict__ p, int M, int E, int G) {
    const int g = threadIdx.x % G;
    const int row = blockIdx.x * (blockDim.x / G) + threadIdx.x / G;
    const bool active = row < M;
    const size_t off = (size_t)(active ? row : 0) * E;

    float v[VPT];
    load_row<VPT, true>(x + off, active, E, g, G, v);
    float mx = -INFINITY;
#pragma unroll
    for (int s = 0; s < VPT; s++) mx = fmaxf(mx, v[s]);
    for (int o = G / 2; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float sum = 0.f;
#pragma unroll
    for (int s = 0; s < VPT; s++) { v[s] = expf(v[s] - mx); sum += v[s]; }  // empty slots: exp(-inf) = 0
    for (int o = G / 2; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (!active) return;
#pragma unroll
    for (int c = 0; c < VPT / 4; c++) {
        const int e0 = slot_expert<true>(4 * c, g, G);
        if (e0 < E)
            *reinterpret_cast<float4*>(p + off + e0) =
                make_float4(v[4 * c] / sum, v[4 * c + 1] / sum, v[4 * c + 2] / sum, v[4 * c + 3] / sum);
    }
}

// R5_split_softmax's p[M, E]. Grows on the first call of a bigger shape (the runner's correctness
// check, before any CUDA graph is captured) and is never freed: graphs captured earlier keep its address
static float* softmax_workspace(size_t bytes) {
    static float* buf = nullptr;
    static size_t cap = 0;
    if (bytes > cap) {
        float* bigger = nullptr;
        if (cudaMalloc(&bigger, bytes) != cudaSuccess) return nullptr;
        buf = bigger;
        cap = bytes;
    }
    return buf;
}

// ---------------------------------------------------------------------------------------
static int pow2_ceil(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

// lanes per row: 32 for R3; for R4-R6, enough that each lane holds about 4 logits
static int group_lanes(int v, int E) {
    if (v == MOE_R3_WARP_ROW) return 32;
    const int g = pow2_ceil(CEIL_DIV(E, 4));
    return g < 32 ? g : 32;
}

// R5, R6 and the split variants load 4 logits at a time
static bool is_vec(int v) {
    return v == MOE_R5_GROUP_VEC4 || v == MOE_R6_FP16 || v == MOE_R5_SPLIT_NORM || v == MOE_R5_SPLIT_SOFTMAX;
}

// logits per lane (a template parameter, so it's rounded up to a power of 2; VEC needs >= 4)
static int lane_slots(int v, int E) {
    const int vpt = pow2_ceil(CEIL_DIV(E, group_lanes(v, E)));
    return (is_vec(v) && vpt < 4) ? 4 : vpt;
}

template <bool VEC, int OUT, typename T>
static const void* group_kernel(int vpt) {
    switch (vpt) {
        case 1:  return reinterpret_cast<const void*>(group_topk<1, VEC, OUT, T>);
        case 2:  return reinterpret_cast<const void*>(group_topk<2, VEC, OUT, T>);
        case 4:  return reinterpret_cast<const void*>(group_topk<4, VEC, OUT, T>);
        case 8:  return reinterpret_cast<const void*>(group_topk<8, VEC, OUT, T>);
        case 16: return reinterpret_cast<const void*>(group_topk<16, VEC, OUT, T>);
    }
    return nullptr;
}

static const void* softmax_kernel(int vpt) {
    switch (vpt) {  // always >= 4 (lane_slots)
        case 4:  return reinterpret_cast<const void*>(group_softmax<4>);
        case 8:  return reinterpret_cast<const void*>(group_softmax<8>);
        case 16: return reinterpret_cast<const void*>(group_softmax<16>);
    }
    return nullptr;
}

static int max_block(const void* f) {
    cudaFuncAttributes a;
    if (!f || cudaFuncGetAttributes(&a, f) != cudaSuccess) return 0;
    return a.maxThreadsPerBlock;
}

// the biggest block the R3-R6 (or split) kernels for E experts can launch with: with many logits per
// lane they need more than the 64 registers per thread a 1024-thread block allows
static int group_max_block(int v, int E) {
    const int vpt = lane_slots(v, E);
    switch (v) {
        case MOE_R6_FP16:          return max_block(group_kernel<true, TOPK_WEIGHTS, __half>(vpt));
        case MOE_R5_GROUP_VEC4:    return max_block(group_kernel<true, TOPK_WEIGHTS, float>(vpt));
        case MOE_R5_SPLIT_NORM:    return max_block(group_kernel<true, TOPK_LOGITS, float>(vpt));
        case MOE_R5_SPLIT_SOFTMAX: {
            const int a = max_block(softmax_kernel(vpt));
            const int b = max_block(group_kernel<true, TOPK_FROM_PROBS, float>(vpt));
            return a < b ? a : b;
        }
        default:                   return max_block(group_kernel<false, TOPK_WEIGHTS, float>(vpt));
    }
}

const char* moe_variant_name(int v) {
    static const char* names[MOE_COUNT] = {"R0_naive", "R1_logit_topk", "R2_reg_topk", "R3_warp_row",
                                           "R4_group_row", "R5_group_vec4", "R6_fp16_io",
                                           "R5_split_norm", "R5_split_softmax"};
    return (v >= 0 && v < MOE_COUNT) ? names[v] : "invalid";
}

bool moe_variant_is_fp16(int v) { return v == MOE_R6_FP16; }

bool moe_variant_supported(int v, int M, int N, int block) {
    if (v < 0 || v >= MOE_COUNT || M <= 0 || N <= 0) return false;
    if (block < 32 || block > 1024 || (block & (block - 1))) return false;
    if (moe_topk(N) > N) return false;
    switch (v) {
        case MOE_R0_NAIVE:
        case MOE_R1_LOGIT_TOPK:
        case MOE_R2_REG_TOPK:   return true;
        case MOE_R3_WARP_ROW:
        case MOE_R4_GROUP_ROW:
            return lane_slots(v, N) <= MOE_MAX_VPT && block <= group_max_block(v, N);
        case MOE_R5_GROUP_VEC4:
        case MOE_R6_FP16:
        case MOE_R5_SPLIT_NORM:
        case MOE_R5_SPLIT_SOFTMAX:
            return N % 4 == 0 && lane_slots(v, N) <= MOE_MAX_VPT && block <= group_max_block(v, N);
    }
    return false;
}

template <bool VEC, int OUT = TOPK_WEIGHTS, typename T>
static void launch_group(const T* x, T* w, int* ids, int M, int E, int k, int G, int vpt, int block,
                         cudaStream_t s) {
    const int grid = CEIL_DIV(M, block / G);
    switch (vpt) {  // VEC always has vpt >= 4 (lane_slots)
        case 1:  group_topk<1, VEC, OUT, T><<<grid, block, 0, s>>>(x, w, ids, M, E, k, G); break;
        case 2:  group_topk<2, VEC, OUT, T><<<grid, block, 0, s>>>(x, w, ids, M, E, k, G); break;
        case 4:  group_topk<4, VEC, OUT, T><<<grid, block, 0, s>>>(x, w, ids, M, E, k, G); break;
        case 8:  group_topk<8, VEC, OUT, T><<<grid, block, 0, s>>>(x, w, ids, M, E, k, G); break;
        case 16: group_topk<16, VEC, OUT, T><<<grid, block, 0, s>>>(x, w, ids, M, E, k, G); break;
    }
}

static void launch_softmax(const float* x, float* p, int M, int E, int G, int vpt, int block, cudaStream_t s) {
    const int grid = CEIL_DIV(M, block / G);
    switch (vpt) {
        case 4:  group_softmax<4><<<grid, block, 0, s>>>(x, p, M, E, G); break;
        case 8:  group_softmax<8><<<grid, block, 0, s>>>(x, p, M, E, G); break;
        case 16: group_softmax<16><<<grid, block, 0, s>>>(x, p, M, E, G); break;
    }
}

bool launch_moe(int v, const void* in, void* weights, int* ids, int M, int N, int block, cudaStream_t s) {
    if (!moe_variant_supported(v, M, N, block)) return false;
    const int k = moe_topk(N);
    const float* fx = static_cast<const float*>(in);
    float* fw = static_cast<float*>(weights);
    const int G = group_lanes(v, N), vpt = lane_slots(v, N);
    switch (v) {
        case MOE_R0_NAIVE:      r0_naive<<<CEIL_DIV(M, block), block, 0, s>>>(fx, fw, ids, M, N, k); return true;
        case MOE_R1_LOGIT_TOPK: r1_logit_topk<<<CEIL_DIV(M, block), block, 0, s>>>(fx, fw, ids, M, N, k); return true;
        case MOE_R2_REG_TOPK:   r2_reg_topk<<<CEIL_DIV(M, block), block, 0, s>>>(fx, fw, ids, M, N, k); return true;
        case MOE_R3_WARP_ROW:
        case MOE_R4_GROUP_ROW:  launch_group<false>(fx, fw, ids, M, N, k, G, vpt, block, s); return true;
        case MOE_R5_GROUP_VEC4: launch_group<true>(fx, fw, ids, M, N, k, G, vpt, block, s); return true;
        case MOE_R6_FP16:
            launch_group<true>(static_cast<const __half*>(in), static_cast<__half*>(weights), ids,
                               M, N, k, G, vpt, block, s);
            return true;
        case MOE_R5_SPLIT_NORM:
            launch_group<true, TOPK_LOGITS>(fx, fw, ids, M, N, k, G, vpt, block, s);
            split_norm<<<CEIL_DIV(M, block), block, 0, s>>>(fw, M, k);
            return true;
        case MOE_R5_SPLIT_SOFTMAX: {
            // if the workspace can't be allocated nothing is launched, and the cudaMalloc error is what
            // the caller's cudaGetLastError() reports
            float* p = softmax_workspace((size_t)M * N * sizeof(float));
            if (!p) return true;
            launch_softmax(fx, p, M, N, G, vpt, block, s);
            launch_group<true, TOPK_FROM_PROBS>(static_cast<const float*>(p), fw, ids, M, N, k, G, vpt, block, s);
            return true;
        }
    }
    return false;
}
