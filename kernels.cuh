#pragma once
#include <cuda_runtime.h>

// Softmax optimisation ladder. One change per step, so profiling attributes cleanly.
//  S0 naive          thread/row, 3 passes (max, sum-exp, normalise)
//  S1 online         thread/row, fused max+norm (online softmax), 2 passes
//  S2 block_smem     block/row, strided coalesced loads, smem tree reduction of (max,norm) pairs
//  S3 block_shfl     S2 but warp-shuffle (xor) reductions, 1 smem hop, no per-step __syncthreads
//  S4 block_vec4     S3 + float4 loads/stores              (needs N % 4 == 0)
//  S5 warp_per_row   one warp per row, no smem / no __syncthreads (intended for short rows)
//  S6 smem_cache     S3 but row cached in shared memory => single global read (N <= ~12000)
//  S7 fastmath       S3 + __expf and reciprocal-multiply (approximate)
//  S8 fp16_io        fp16 storage, fp32 accumulate, __expf, half2 loads (needs N % 2 == 0)
enum Variant {
    V_S0_NAIVE = 0,
    V_S1_ONLINE,
    V_S2_SMEM,
    V_S3_SHFL,
    V_S4_VEC4,
    V_S5_WARPROW,
    V_S6_SMEMCACHE,
    V_S7_FASTMATH,
    V_S8_FP16,
    V_COUNT
};

const char* variant_name(int v);
bool variant_is_fp16(int v);
// false for configs a variant cannot run (alignment, shared-memory capacity, bad block size)
bool variant_supported(int v, int M, int N, int block);
// Asynchronous launch on stream s. 'in'/'out' are float* (or __half* for fp16 variants).
// Returns false if the config is unsupported (nothing launched).
bool launch_softmax(int v, const void* in, void* out, int M, int N, int block, cudaStream_t s);
