#pragma once
// Memory-bound row ops on fp16 [M][N] tensors, written so the number of SMs they occupy can be
// chosen at launch. Every kernel is warp-per-row and grid-stride (persistent): any grid size
// covers all M rows.
//   OP_COPY       y = x                                  (pure streaming reference)
//   OP_SOFTMAX    y = softmax(x) per row, online (max, sum) pair, __expf, fp32 math (= softmax S8)
//   OP_LAYERNORM  y = (x - mean) * rstd * gamma + beta    (fp32 sum and sum of squares)
//   OP_ADD        y = x + r                              (residual add, the op before every LayerNorm)
//   OP_ADD_LN     h = x + r; y = LayerNorm(h)            (fused: writes both h and y, reads x and r once)
//                 unfused add + layernorm moves 10 bytes/element, fused moves 8 (-20%)
//   OP_GELU       y = gelu(x), tanh approximation, fp32 math (the MLP activation)
// Two ways to launch (see launch_op):
//   native : 256-thread blocks, grid = M / 8, no padding -> the hardware spreads work over every SM
//   sms=k  : 1024-thread blocks with a dynamic-smem pad big enough that only ONE block fits on an
//            SM, grid = k -> exactly k SMs do the work and the other SMs stay idle.
#include "emu.cuh"

enum Op { OP_COPY = 0, OP_SOFTMAX, OP_LAYERNORM, OP_ADD, OP_ADD_LN, OP_GELU, OP_COUNT };
inline const char* op_name(int op) {
    static const char* n[OP_COUNT] = {"copy", "softmax", "layernorm", "add", "add_layernorm", "gelu"};
    return (op >= 0 && op < OP_COUNT) ? n[op] : "invalid";
}

// minimum DRAM bytes per element for each op (fp16 tensors)
inline double op_bytes_per_elem(int op) { return op == OP_ADD ? 6.0 : op == OP_ADD_LN ? 8.0 : 4.0; }

struct MDp { float m, d; };

__device__ __forceinline__ __half2 add_h2(__half2 a, __half2 b) {  // fp32 add, one rounding to fp16
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    return __floats2half2_rn(fa.x + fb.x, fa.y + fb.y);
}

__device__ __forceinline__ float gelu_f(float x) {  // 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
    return 0.5f * x * (1.f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ MDp md_comb(MDp a, MDp b) {
    const float m = fmaxf(a.m, b.m);
    const float da = (a.m == -INFINITY) ? 0.f : a.d * __expf(a.m - m);
    const float db = (b.m == -INFINITY) ? 0.f : b.d * __expf(b.m - m);
    MDp r; r.m = m; r.d = da + db;
    return r;
}

__device__ __forceinline__ void md_add(MDp& s, float x) {
    if (x > s.m) { s.d = s.d * __expf(s.m - x); s.m = x; }
    s.d += __expf(x - s.m);
}

template <int OP>
__global__ void __launch_bounds__(1024) k_row(const __half* __restrict__ in, __half* __restrict__ out,
                                              const __half* __restrict__ gamma, const __half* __restrict__ beta,
                                              int M, int N, const __half* __restrict__ res,
                                              __half* __restrict__ hout) {
    DYN_SMEM(unsigned char, pad);  // only there to cap residency at one block per SM (never touched)
    (void)pad;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int N2 = N >> 1;
    const __half2* g2 = reinterpret_cast<const __half2*>(gamma);
    const __half2* b2 = reinterpret_cast<const __half2*>(beta);
    for (int row = blockIdx.x * nw + warp; row < M; row += gridDim.x * nw) {
        const __half2* x = reinterpret_cast<const __half2*>(in + (size_t)row * N);
        __half2* y = reinterpret_cast<__half2*>(out + (size_t)row * N);
        if (OP == OP_COPY) {
#pragma unroll 4
            for (int i = lane; i < N2; i += 32) y[i] = x[i];
        } else if (OP == OP_SOFTMAX) {
            MDp s; s.m = -INFINITY; s.d = 0.f;
#pragma unroll 4
            for (int i = lane; i < N2; i += 32) {
                const float2 f = __half22float2(x[i]);
                md_add(s, f.x);
                md_add(s, f.y);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                MDp t;
                t.m = __shfl_xor_sync(0xffffffffu, s.m, o);
                t.d = __shfl_xor_sync(0xffffffffu, s.d, o);
                s = md_comb(s, t);
            }
            const float inv = 1.f / s.d;
#pragma unroll 4
            for (int i = lane; i < N2; i += 32) {
                const float2 f = __half22float2(x[i]);
                y[i] = __floats2half2_rn(__expf(f.x - s.m) * inv, __expf(f.y - s.m) * inv);
            }
        } else if (OP == OP_GELU) {
#pragma unroll 4
            for (int i = lane; i < N2; i += 32) {
                const float2 f = __half22float2(x[i]);
                y[i] = __floats2half2_rn(gelu_f(f.x), gelu_f(f.y));
            }
        } else if (OP == OP_ADD) {
            const __half2* r = reinterpret_cast<const __half2*>(res + (size_t)row * N);
#pragma unroll 4
            for (int i = lane; i < N2; i += 32) y[i] = add_h2(x[i], r[i]);
        } else {  // OP_LAYERNORM, OP_ADD_LN
            const __half2* r = reinterpret_cast<const __half2*>(res + (size_t)row * N);
            __half2* h = reinterpret_cast<__half2*>(hout + (size_t)row * N);
            if (OP == OP_ADD_LN) x = h;  // the second pass re-reads h (same lanes wrote it; usually an L2 hit)
            float sum = 0.f, sq = 0.f;
#pragma unroll 4
            for (int i = lane; i < N2; i += 32) {
                __half2 v;
                if (OP == OP_ADD_LN) { v = add_h2(reinterpret_cast<const __half2*>(in + (size_t)row * N)[i], r[i]); h[i] = v; }
                else v = x[i];
                const float2 f = __half22float2(v);
                sum += f.x + f.y;
                sq += f.x * f.x + f.y * f.y;
            }
            sum = warp_sum(sum);
            sq = warp_sum(sq);
            const float mean = sum / N;
            const float var = fmaxf(sq / N - mean * mean, 0.f);
            const float rstd = 1.f / sqrtf(var + 1e-5f);
#pragma unroll 4
            for (int i = lane; i < N2; i += 32) {
                const float2 f = __half22float2(x[i]), g = __half22float2(g2[i]), b = __half22float2(b2[i]);
                y[i] = __floats2half2_rn((f.x - mean) * rstd * g.x + b.x, (f.y - mean) * rstd * g.y + b.y);
            }
        }
    }
}

// sms <= 0 -> native launch. pad_bytes = dynamic smem that forces one block per SM (0 for native).
inline void launch_op(int op, const __half* in, __half* out, const __half* g, const __half* b, int M, int N,
                      int sms, size_t pad_bytes, cudaStream_t s, const __half* res = nullptr, __half* hout = nullptr) {
    const int block = sms > 0 ? 1024 : 256;
    const int grid = sms > 0 ? sms : (M + block / 32 - 1) / (block / 32);
    const size_t smem = sms > 0 ? pad_bytes : 0;
    switch (op) {
        case OP_COPY: KLAUNCH(k_row<OP_COPY>, grid, block, smem, s, in, out, g, b, M, N, res, hout); break;
        case OP_SOFTMAX: KLAUNCH(k_row<OP_SOFTMAX>, grid, block, smem, s, in, out, g, b, M, N, res, hout); break;
        case OP_ADD: KLAUNCH(k_row<OP_ADD>, grid, block, smem, s, in, out, g, b, M, N, res, hout); break;
        case OP_GELU: KLAUNCH(k_row<OP_GELU>, grid, block, smem, s, in, out, g, b, M, N, res, hout); break;
        case OP_ADD_LN: KLAUNCH(k_row<OP_ADD_LN>, grid, block, smem, s, in, out, g, b, M, N, res, hout); break;
        default: KLAUNCH(k_row<OP_LAYERNORM>, grid, block, smem, s, in, out, g, b, M, N, res, hout); break;
    }
}
