#pragma once
#include <cstddef>
#include "emu.cuh"   // no-op on the GPU build; a CPU stand-in for CUDA when built with -DEMU

// 3x3 convolution forward, stride 1, padding 1 (output H x W = input H x W), FP32 everywhere.
// Layout (PyTorch defaults): x [N][C][H][W], w [K][C][3][3], y [N][K][H][W], all fp32 contiguous.
// Precision never changes along the ladder: fp32 in/out, fp32 accumulate, CUDA cores only.
//
// Ladder, one change per step so profiling attributes cleanly (K* = step names in the Eval plan):
//  C0 naive_direct    K1: one thread per output, loops over C x 3 x 3, every read from global
//  C1 tiled_direct    K2: input tile + halo and the filters in smem, 8 output channels per thread
//  C2 im2col_gemm     K3: unfold x into a [C*9][N*H*W] buffer (9x the input), then a tiled SGEMM
//  C3 implicit_gemm   K4: the SAME SGEMM, but the B tile is gathered from x with the im2col index math
//                         on the fly (no buffer). C2 vs C3 isolates the cost of the buffer's traffic.
//  C4 winograd        K5: F(2x2, 3x3): filter transform, input transform, 16 batched SGEMMs (the same
//                         SGEMM kernel again), output transform. 2.25x fewer multiplies in the GEMM.
// With -DHAVE_CUDNN, cuDNN forward with each algorithm forced (FP32, FMA math: no TF32 tensor cores)
// is added as extra reference points after C4.
enum Variant {
    V_C0_NAIVE = 0,
    V_C1_TILED,
    V_C2_IM2COL,
    V_C3_IMPLICIT,
    V_C4_WINOGRAD,
    V_OWN_COUNT,          // our kernels end here; cuDNN algorithms follow (only when built with cuDNN)
    V_CUDNN_IMPLICIT_GEMM = V_OWN_COUNT,
    V_CUDNN_IMPLICIT_PRECOMP_GEMM,
    V_CUDNN_GEMM,
    V_CUDNN_DIRECT,
    V_CUDNN_FFT,
    V_CUDNN_FFT_TILING,
    V_CUDNN_WINOGRAD,
    V_CUDNN_WINOGRAD_NONFUSED,
    V_COUNT
};

struct ConvShape {
    int N, C, H, W, K;   // batch, in channels, spatial (in = out), out channels; R = S = 3, pad 1, stride 1
};

const char* variant_name(int v);
const char* variant_plan_step(int v);  // "K1".."K5", "cudnn" for the forced cuDNN algorithms
bool variant_available(int v);         // false for the cuDNN variants in a build without cuDNN
// Kernel launches per call (0 = not known: cuDNN). Multi-kernel variants can run one kernel alone
// (--phases 1 in the harness): phase i in [0, variant_kernels) runs only kernel i, -1 runs all.
int variant_kernels(int v);
const char* variant_phase_name(int v, int phase);  // "im2col", "gemm", "input_tf", ...; "all" for -1
// Threads per block. C0 takes the --blocks value; the others have a fixed block and return it here.
bool variant_block_tunable(int v);
int variant_fixed_block(int v);
// Extra global memory the variant needs (im2col buffer, Winograd U/V/M, cuDNN workspace), bytes.
size_t variant_workspace_bytes(int v, const ConvShape& s);
// FLOPs the algorithm actually executes (Winograd: the batched GEMM plus the transforms; direct and
// GEMM rungs: the direct-convolution count, im2col adds none), for the whole call (phase -1) or one
// kernel of it. Useful FLOPs (conv_flops) are the same for every variant.
double conv_flops(const ConvShape& s);
double variant_alg_flops(int v, const ConvShape& s, int phase = -1);
// false for configs a variant cannot run (channel counts, block size, cuDNN refusing the algorithm)
bool variant_supported(int v, const ConvShape& s, int block);
// Asynchronous launch on stream st. x/w/y are float*; 'ws' must hold variant_workspace_bytes().
// Returns false if unsupported (nothing launched).
bool launch_conv(int v, const float* x, const float* w, float* y, void* ws, const ConvShape& s, int block,
                 int phase, cudaStream_t st);
// An empty kernel named conv_marker. Profile mode launches one before every call so merge_ncu.py can
// split ncu's kernel list into calls without knowing how many kernels each call launches (cuDNN).
void launch_marker(cudaStream_t st);
