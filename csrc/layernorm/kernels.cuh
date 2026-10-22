#pragma once
#include <cuda_runtime.h>

// LayerNorm optimisation ladder, from https://aryagxr.com/blogs/cuda-optimizing-layernorm
// (code: github.com/aryagxr/cuda/tree/main/layernorm). y = (x - mean) / sqrt(var + eps) over
// each row, no gamma/beta (the post benchmarks against nn.LayerNorm(elementwise_affine=False)).
//  L0 naive          thread/row, 3 passes over global memory (mean, variance, normalise)
//  L1 block_smem     block/row, strided coalesced loads, one pass for sum and sum of squares,
//                    smem tree reductions, var = E[x^2] - mean^2, rsqrtf
//  L2 block_shfl     L1 but warp-shuffle (__shfl_down_sync) reductions, smem only across warps
//  L3 block_vec4     L2 + float4 loads/stores                (needs N % 4 == 0)
enum LnVariant {
    LN_L0_NAIVE = 0,
    LN_L1_SMEM,
    LN_L2_SHFL,
    LN_L3_VEC4,
    LN_COUNT
};

// Epsilon from the post (1e-6, not PyTorch's 1e-5 default). References must use the same value.
constexpr float LN_EPS = 1e-6f;

const char* ln_variant_name(int v);
bool ln_variant_is_fp16(int v);
// false for configs a variant cannot run (alignment, bad block size)
bool ln_variant_supported(int v, int M, int N, int block);
// Asynchronous launch on stream s. 'in'/'out' are float* (or __half* for fp16 variants).
// Returns false if the config is unsupported (nothing launched).
bool launch_layernorm(int v, const void* in, void* out, int M, int N, int block, cudaStream_t s);
