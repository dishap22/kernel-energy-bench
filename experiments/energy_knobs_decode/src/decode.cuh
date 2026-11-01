#pragma once
// Decode attention (one new query token per sequence against a KV cache), fp16 in/out, fp32 math.
//   Q [B][Hq][D]   K, V [B][Hkv][L][D]   O [B][Hq][D]     g = Hq / Hkv query heads share one KV head
// Ladder:
//   D0 unfused      3 kernels: scores (thread per key), softmax (block per row), P*V (thread per dim)
//   D1 fused_warp   one block per query head; a warp takes one key at a time, lanes split D
//                   (D/32 halves per lane), full-warp shuffle reduction per key, online softmax
//   D2 fused_vec    D1 with 16-byte loads: 8 halves per lane, D/8 lanes per key, so a warp works on
//                   32/(D/8) keys at once and the dot product needs only log2(D/8) shuffles
//   D3 split_kv     D2 + the key range split over several blocks (Flash-Decoding), then a small
//                   combine kernel; fills the GPU when B*Hq blocks are too few
//   D4 gqa          D3, but one block serves all g query heads of a KV head: K/V read once, used g times
// Every fused kernel is persistent over "virtual blocks", so it can also run on exactly k SMs
// (sms=k mode: 512-thread blocks + a shared-memory pad that allows one block per SM).
#include "emu.cuh"
#include <algorithm>

enum DecVariant { DV_D0_UNFUSED = 0, DV_D1_WARP, DV_D2_VEC, DV_D3_SPLIT, DV_D4_GQA, DV_COUNT };
inline const char* dec_name(int v) {
    static const char* n[DV_COUNT] = {"D0_unfused", "D1_fused_warp", "D2_fused_vec", "D3_split_kv", "D4_gqa"};
    return (v >= 0 && v < DV_COUNT) ? n[v] : "invalid";
}

struct DecShape {
    int B, Hq, Hkv, L, D;
    __host__ __device__ int g() const { return Hq / Hkv; }
};

// ------------------------------------------------------------------ D0: unfused
__global__ void k_d0_scores(const __half* __restrict__ Q, const __half* __restrict__ K, float* __restrict__ S,
                            DecShape s, float scale) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;  // over B*Hq*L
    const long long total = (long long)s.B * s.Hq * s.L;
    if (idx >= total) return;
    const int l = (int)(idx % s.L);
    const int bh = (int)(idx / s.L), b = bh / s.Hq, hq = bh % s.Hq, hk = hq / s.g();
    const __half* q = Q + (size_t)bh * s.D;
    const __half* k = K + (((size_t)b * s.Hkv + hk) * s.L + l) * s.D;
    float acc = 0.f;
    for (int d = 0; d < s.D; d++) acc += __half2float(q[d]) * __half2float(k[d]);
    S[idx] = acc * scale;
}

__global__ void k_d0_softmax(float* __restrict__ S, int L) {  // block (256) per row, in place
    __shared__ float red[32];
    float* row = S + (size_t)blockIdx.x * L;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    float m = -INFINITY;
    for (int i = tid; i < L; i += blockDim.x) m = fmaxf(m, row[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = -INFINITY;
    for (int w = 0; w < nw; w++) m = fmaxf(m, red[w]);
    __syncthreads();
    float sum = 0.f;
    for (int i = tid; i < L; i += blockDim.x) { const float e = __expf(row[i] - m); row[i] = e; sum += e; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    sum = 0.f;
    for (int w = 0; w < nw; w++) sum += red[w];
    const float inv = 1.f / sum;
    for (int i = tid; i < L; i += blockDim.x) row[i] *= inv;
}

__global__ void k_d0_pv(const float* __restrict__ P, const __half* __restrict__ V, __half* __restrict__ O, DecShape s) {
    const int bh = blockIdx.x, d = threadIdx.x;  // block of D threads per query head
    const int b = bh / s.Hq, hk = (bh % s.Hq) / s.g();
    const float* p = P + (size_t)bh * s.L;
    const __half* v = V + ((size_t)b * s.Hkv + hk) * s.L * s.D;
    float acc = 0.f;
    for (int l = 0; l < s.L; l++) acc += p[l] * __half2float(v[(size_t)l * s.D + d]);
    O[(size_t)bh * s.D + d] = __float2half(acc);
}

// ------------------------------------------------------------------ fused D1-D4
template <int VEC> struct Vec;
template <> struct Vec<2> { typedef unsigned T; };
template <> struct Vec<4> { typedef uint2 T; };
template <> struct Vec<8> { typedef uint4 T; };

template <int VEC> __device__ __forceinline__ void load_vec(const __half* p, float* f) {
    typename Vec<VEC>::T raw = *reinterpret_cast<const typename Vec<VEC>::T*>(p);
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int i = 0; i < VEC / 2; i++) {
        const float2 t = __half22float2(h[i]);
        f[2 * i] = t.x;
        f[2 * i + 1] = t.y;
    }
}

// Partial result layout in the workspace (split kernels): per (b, hq, split): o[D] (unnormalised,
// relative to m), then m, then s.  m is in log2 units (scores are pre-multiplied by log2(e)).
// Virtual block vb -> (split, unit): unit = query head (G == 1) or KV head (G > 1).
template <int D, int VEC, int G>
__global__ void __launch_bounds__(512) k_dec(const __half* __restrict__ Q, const __half* __restrict__ K,
                                              const __half* __restrict__ V, __half* __restrict__ O,
                                              float* __restrict__ W, DecShape s, int nsplit, float qscale) {
    constexpr int LPK = D / VEC;   // lanes per key
    constexpr int KPW = 32 / LPK;  // keys per warp step
    DYN_SMEM(float, sm);           // [slots][D + 2]
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int grp = lane / LPK, sub = lane % LPK;
    const int slots = nw * KPW;
    const int units = (G == 1) ? s.B * s.Hq : s.B * s.Hkv;
    const int nvb = units * nsplit;
    const int chunk = (s.L + nsplit - 1) / nsplit;
    for (int vb = blockIdx.x; vb < nvb; vb += gridDim.x) {
        const int split = vb % nsplit, unit = vb / nsplit;
        int b, hk, hq0;
        if (G == 1) { b = unit / s.Hq; hq0 = unit % s.Hq; hk = hq0 / s.g(); }
        else { b = unit / s.Hkv; hk = unit % s.Hkv; hq0 = hk * G; }
        const int l0 = split * chunk, l1 = min(s.L, l0 + chunk);
        const __half* Kb = K + ((size_t)b * s.Hkv + hk) * s.L * D;
        const __half* Vb = V + ((size_t)b * s.Hkv + hk) * s.L * D;

        float q[G][VEC], acc[G][VEC], m[G], ssum[G];
#pragma unroll
        for (int j = 0; j < G; j++) {
            load_vec<VEC>(Q + ((size_t)b * s.Hq + hq0 + j) * D + sub * VEC, q[j]);
#pragma unroll
            for (int e = 0; e < VEC; e++) { q[j][e] *= qscale; acc[j][e] = 0.f; }
            m[j] = -INFINITY;
            ssum[j] = 0.f;
        }
        for (int base = l0 + warp * KPW; base < l1; base += nw * KPW) {  // warp-uniform trip count
            const int l = base + grp;
            const bool valid = l < l1;
            float kf[VEC], vf[VEC];
            if (valid) {
                load_vec<VEC>(Kb + (size_t)l * D + sub * VEC, kf);
                load_vec<VEC>(Vb + (size_t)l * D + sub * VEC, vf);
            } else {
#pragma unroll
                for (int e = 0; e < VEC; e++) { kf[e] = 0.f; vf[e] = 0.f; }
            }
#pragma unroll
            for (int j = 0; j < G; j++) {
                float dot = 0.f;
#pragma unroll
                for (int e = 0; e < VEC; e++) dot += q[j][e] * kf[e];
#pragma unroll
                for (int o = LPK / 2; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
                if (valid) {
                    const float mn = fmaxf(m[j], dot);
                    const float c = exp2f(m[j] - mn), p = exp2f(dot - mn);
                    ssum[j] = ssum[j] * c + p;
#pragma unroll
                    for (int e = 0; e < VEC; e++) acc[j][e] = acc[j][e] * c + p * vf[e];
                    m[j] = mn;
                }
            }
        }
        // block combine, one query head at a time
        const int slot = warp * KPW + grp;
#pragma unroll
        for (int j = 0; j < G; j++) {
            float* row = sm + (size_t)slot * (D + 2);
#pragma unroll
            for (int e = 0; e < VEC; e++) row[sub * VEC + e] = acc[j][e];
            if (sub == 0) { row[D] = m[j]; row[D + 1] = ssum[j]; }
            __syncthreads();
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                float M = -INFINITY;
                for (int t = 0; t < slots; t++) M = fmaxf(M, sm[(size_t)t * (D + 2) + D]);
                float S = 0.f, od = 0.f;
                if (M != -INFINITY)
                    for (int t = 0; t < slots; t++) {
                        const float* r = sm + (size_t)t * (D + 2);
                        if (r[D] == -INFINITY) continue;
                        const float w = exp2f(r[D] - M);
                        S += r[D + 1] * w;
                        od += r[d] * w;
                    }
                const size_t bhq = (size_t)b * s.Hq + hq0 + j;
                if (nsplit == 1) {
                    O[bhq * D + d] = __float2half(S > 0.f ? od / S : 0.f);
                } else {
                    float* wp = W + (bhq * nsplit + split) * (D + 2);
                    wp[d] = od;
                    if (d == 0) { wp[D] = M; wp[D + 1] = S; }
                }
            }
            __syncthreads();
        }
    }
}

template <int D>
__global__ void k_dec_combine(const float* __restrict__ W, __half* __restrict__ O, int nsplit) {
    const int bhq = blockIdx.x, d = threadIdx.x;  // block of D threads
    const float* w = W + (size_t)bhq * nsplit * (D + 2);
    float M = -INFINITY;
    for (int i = 0; i < nsplit; i++) M = fmaxf(M, w[(size_t)i * (D + 2) + D]);
    float S = 0.f, od = 0.f;
    for (int i = 0; i < nsplit; i++) {
        const float* r = w + (size_t)i * (D + 2);
        if (r[D] == -INFINITY) continue;
        const float c = exp2f(r[D] - M);
        S += r[D + 1] * c;
        od += r[d] * c;
    }
    O[(size_t)bhq * D + d] = __float2half(S > 0.f ? od / S : 0.f);
}

// ------------------------------------------------------------------ host side
struct DecPlan {
    int nsplit = 1, G = 1, VEC = 8, units = 0;
    bool ok = false;
};

// nsplit for D3/D4: enough virtual blocks for ~2 per SM, at least 256 keys per split.
inline DecPlan dec_plan(int v, const DecShape& s, int nSM) {
    DecPlan p;
    if (s.Hq % s.Hkv || (s.D != 64 && s.D != 128)) return p;
    p.VEC = (v == DV_D1_WARP) ? s.D / 32 : 8;
    p.G = (v == DV_D4_GQA) ? s.g() : 1;
    if (p.G != 1 && p.G != 2 && p.G != 4 && p.G != 8) return p;
    p.units = (p.G == 1) ? s.B * s.Hq : s.B * s.Hkv;
    if (v == DV_D3_SPLIT || v == DV_D4_GQA) {
        const int want = (2 * nSM + p.units - 1) / p.units;
        p.nsplit = std::max(1, std::min(want, s.L / 256));
    }
    p.ok = true;
    return p;
}

inline size_t dec_workspace_bytes(int v, const DecShape& s, int nSM) {
    if (v == DV_D0_UNFUSED) return (size_t)s.B * s.Hq * s.L * sizeof(float);
    DecPlan p = dec_plan(v, s, nSM);
    return p.nsplit > 1 ? (size_t)s.B * s.Hq * p.nsplit * (s.D + 2) * sizeof(float) : 0;
}

inline size_t dec_smem_bytes(int block, int D, int VEC) { return (size_t)(block / 32) * (32 / (D / VEC)) * (D + 2) * sizeof(float); }

template <int D, int VEC, int G>
inline void dec_launch_fused(const __half* q, const __half* k, const __half* vv, __half* o, float* w, DecShape s,
                             int nsplit, int grid, int block, size_t smem, cudaStream_t st) {
    const float qscale = 1.4426950408889634f / sqrtf((float)D);
    auto kern = k_dec<D, VEC, G>;
    static bool once = (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024), true);
    (void)once;
    KLAUNCH(kern, grid, block, smem, st, q, k, vv, o, w, s, nsplit, qscale);
    if (nsplit > 1) {
        auto comb = k_dec_combine<D>;
        KLAUNCH(comb, s.B * s.Hq, D, 0, st, w, o, nsplit);
    }
}

template <int D, int VEC>
inline bool dec_launch_g(int G, const __half* q, const __half* k, const __half* vv, __half* o, float* w, DecShape s,
                         int nsplit, int grid, int block, size_t smem, cudaStream_t st) {
    switch (G) {
        case 1: dec_launch_fused<D, VEC, 1>(q, k, vv, o, w, s, nsplit, grid, block, smem, st); return true;
        case 2: dec_launch_fused<D, VEC, 2>(q, k, vv, o, w, s, nsplit, grid, block, smem, st); return true;
        case 4: dec_launch_fused<D, VEC, 4>(q, k, vv, o, w, s, nsplit, grid, block, smem, st); return true;
        case 8: dec_launch_fused<D, VEC, 8>(q, k, vv, o, w, s, nsplit, grid, block, smem, st); return true;
    }
    return false;
}

// sms <= 0: native (128-thread blocks, one per virtual block). sms = k: k blocks of 512 threads,
// each with 'pad' bytes of dynamic smem (>= what the combine needs) so only one fits per SM.
inline bool dec_launch(int v, const __half* q, const __half* k, const __half* vv, __half* o, void* ws, DecShape s,
                       int nSM, int sms, size_t pad, cudaStream_t st) {
    if (v == DV_D0_UNFUSED) {
        if (sms > 0) return false;
        float* S = static_cast<float*>(ws);
        const long long n = (long long)s.B * s.Hq * s.L;
        KLAUNCH(k_d0_scores, (unsigned)((n + 255) / 256), 256, 0, st, q, k, S, s, 1.f / sqrtf((float)s.D));
        KLAUNCH(k_d0_softmax, s.B * s.Hq, 256, 0, st, S, s.L);
        KLAUNCH(k_d0_pv, s.B * s.Hq, s.D, 0, st, S, vv, o, s);
        return true;
    }
    DecPlan p = dec_plan(v, s, nSM);
    if (!p.ok) return false;
    const int block = sms > 0 ? 512 : 128;
    const int grid = sms > 0 ? sms : p.units * p.nsplit;
    const size_t need = dec_smem_bytes(block, s.D, p.VEC);
    const size_t smem = sms > 0 ? std::max(pad, need) : need;
    float* w = static_cast<float*>(ws);
    if (s.D == 64) {
        if (p.VEC == 2) return dec_launch_g<64, 2>(p.G, q, k, vv, o, w, s, p.nsplit, grid, block, smem, st);
        return dec_launch_g<64, 8>(p.G, q, k, vv, o, w, s, p.nsplit, grid, block, smem, st);
    }
    if (p.VEC == 4) return dec_launch_g<128, 4>(p.G, q, k, vv, o, w, s, p.nsplit, grid, block, smem, st);
    return dec_launch_g<128, 8>(p.G, q, k, vv, o, w, s, p.nsplit, grid, block, smem, st);
}
