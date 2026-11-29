#pragma once
#include <cstddef>
#include "emu.cuh"   // no-op on the GPU build; a CPU stand-in for CUDA when built with -DEMU

// Attention forward (prefill), O = softmax(Q K^T / sqrt(D) [+ causal mask]) V.
// Layout: Q, K, V, O are [BH][N][D] contiguous fp16 (batch and heads folded, same as torch's (B,H,N,D)).
// Precision is the same on every rung: fp16 in/out, fp32 accumulate. The unfused rungs store the
// N x N scores/probabilities in fp16 too (as torch's eager fp16 attention does).
// causal = 1: key j is masked for query i when j > i, and every rung skips the work above the
// diagonal (whole tiles where the rung is tiled, single elements where it isn't).
//
// Ladder, one change per step so profiling attributes cleanly (K* = step names in the Eval plan):
//  unfused (S materialised in global memory, 3 kernels per call)
//  A0 naive_unfused   K1: thread/element QK^T, thread/row 3-pass softmax, thread/element PV
//  A1 tiled_gemm      A0 with smem-tiled register-blocked GEMMs (64x64 tile, 4x4 per thread)
//  A2 unfused_best    A1 with block/row online softmax, warp-shuffle reduction (softmax ladder's S3/S8)
//  fused (S never leaves the chip)
//  A3 fused_row       K2: thread/query row, K/V straight from global, per-key online softmax
//  A4 fused_tiled     K3: FlashAttention-1 style, K/V tiles in smem reused by the block, CUDA cores
//  A5 wmma            K4: tensor cores via WMMA; S, P and the O rescale staged in smem
//  A6 mma_regs        FlashAttention-2 style: mma.sync m16n8k16, Q/S/P/O live in registers,
//                     each warp owns 16 query rows, softmax stats via quad shuffles
//  A7 cp_async        A6 + double-buffered cp.async prefetch of the next K/V tile
//  A8 exp2            A7 + scale*log2(e) folded into one FFMA and ex2.approx instead of accurate expf
//  A9 exp2_sync       A6 + the exp2 trick, no cp.async (added after ncu showed cp.async raising L2 traffic on L40S)
//  A10a-e  A9 + the fixes the Nsight data pointed at (Eval 3): see kernels.cu
//  K5 (causal tile skipping) = --causal 1 on any rung.
enum Variant {
    V_A0_NAIVE = 0,
    V_A1_TILED,
    V_A2_UNFUSED_BEST,
    V_A3_FUSED_ROW,
    V_A4_FUSED_TILED,
    V_A5_WMMA,
    V_A6_MMA,
    V_A7_CPASYNC,
    V_A8_EXP2,
    V_A9_EXP2_SYNC,
    V_A10A_ASYNC_HALF,  // A9 + double-buffered cp.async.ca with 32-key tiles (same smem as A9 -> 4 blocks/SM)
    V_A10B_LDSM_X4,     // A9 + ldmatrix.x4 for K and V
    V_A10C_BR128,       // A9 with 128 query rows per block (8 warps): half the K/V tile traffic per row
    V_A10D_BR128_X4,    // A10c + A10b
    V_A10E_ALL,         // A10a + A10b + A10c
    V_COUNT
};

const char* variant_name(int v);
const char* variant_plan_step(int v);  // "K1".."K4" or "" (extra step between plan steps)
int variant_kernels(int v);    // kernel launches per attention call (3 for the unfused rungs)
// Threads per block. Tunable variants (A3, A4: one thread per query row) take the --blocks value;
// the others have a fixed block and return it here (and ignore --blocks).
bool variant_block_tunable(int v);
int variant_fixed_block(int v);
// Extra global memory the variant needs (the materialised N x N fp16 score matrix for A0-A2), bytes.
size_t variant_workspace_bytes(int v, int BH, int N, int D);
// false for configs a variant cannot run (D not 64/128, N not a multiple of 64, smem, block, arch)
bool variant_supported(int v, int BH, int N, int D, int block);
// Asynchronous launch on stream s. q/k/v/o are __half*; 'ws' must hold variant_workspace_bytes().
// Returns false if unsupported (nothing launched).
bool launch_attention(int v, const void* q, const void* k, const void* vv, void* o, void* ws,
                      int BH, int N, int D, int block, int causal, cudaStream_t s);

// Strided Q/K/V/O for the fused transformer layer: element (bh, row, d) of a tensor is at
// base + (bh / H) * sb + (bh % H) * sh + row * sr + d   (halves). The contiguous [BH][N][D] layout is
// {sb = N*D, sh = 0, sr = D, H = 1}. Q, K and V share one layout (different base pointers).
struct AttnLayout { long long sb, sh; int sr, H; };
// Only A9 and A10a-e (v = V_A9_EXP2_SYNC or >= V_A10A_ASYNC_HALF). N must be a multiple of 128 for A10c-e.
bool launch_attention_strided(int v, const void* q, const void* k, const void* vv, void* o, int BH, int N, int D,
                              int causal, AttnLayout in, AttnLayout out, cudaStream_t s);
