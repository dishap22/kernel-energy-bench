#pragma once
#include <cuda_runtime.h>

// MoE routing (top-k gating) optimisation ladder. For each token (row) of router logits x[T, E]:
//   p = softmax(x);  (w, ids) = top-k of p;  w /= sum(w)
// as in Mixtral and Qwen3-MoE (norm_topk_prob). Outputs w[T, k] (same dtype as x) and ids[T, k]
// (int32), largest weight first, ties going to the lower expert id.
//
// Because w is renormalised, w_j = exp(x_j - x_max) / sum over the k winners of exp(x_i - x_max):
// the softmax over all E experts cancels out. R1 uses that.
//
// One change per step, so profiling attributes cleanly:
//  R0 naive        thread/row: softmax (max pass, sum-exp pass), then k argmax passes over the
//                  probabilities (recomputing exp), skipping experts already picked; renormalise
//  R1 logit_topk   R0 without the softmax: the k argmax passes compare logits, exp only the k winners
//  R2 reg_topk     R1 in one pass: a sorted top-k list in registers, so the row is read once
//  R3 warp_row     one warp per row: lane l holds experts l, l+32, ... in registers (coalesced loads),
//                  k rounds of warp argmax (xor shuffles); the lane holding each winner drops it
//  R4 group_row    R3 with G = min(32, ceil(E/4) rounded up to a power of 2) lanes per row and 32/G
//                  rows per warp, so short rows (E = 8, 16) don't leave most of the warp idle
//  R5 group_vec4   R4 + float4 loads                               (needs E % 4 == 0)
//  R6 fp16_io      R5 with fp16 logits and weights, fp32 maths, 8-byte loads of 4 halves (E % 4 == 0)
//
// Fusion ablation: R5 split into two kernels, with the intermediate going through memory. Same maths
// and same thread layout as R5, so the difference from R5 is the cost of not fusing:
//  R5_split_norm     kernel 1 = R5's top-k, writing the k raw logits and ids; kernel 2 reads the k
//                    logits back and turns them into weights in place. Tiny intermediate: M x k floats
//  R5_split_softmax  kernel 1 = softmax over all E experts, writing p[M, E] to a workspace; kernel 2 =
//                    R5's top-k over p, weights p_r / sum(p). Input-sized intermediate: M x E floats,
//                    like PyTorch's softmax -> top-k path, but with our kernels
enum MoeVariant {
    MOE_R0_NAIVE = 0,
    MOE_R1_LOGIT_TOPK,
    MOE_R2_REG_TOPK,
    MOE_R3_WARP_ROW,
    MOE_R4_GROUP_ROW,
    MOE_R5_GROUP_VEC4,
    MOE_R6_FP16,
    MOE_R5_SPLIT_NORM,
    MOE_R5_SPLIT_SOFTMAX,
    MOE_COUNT
};

constexpr int MOE_MAX_K = 8;     // top-k lists live in registers, unrolled to this size
constexpr int MOE_MAX_VPT = 16;  // R3-R6: logits per lane, so E <= 16 * lanes per row (512)

// k for E experts: 2 for E = 8 (Mixtral), 4 for E = 16 (DBRX), 8 from E = 32 up (OLMoE,
// Qwen3-MoE, DeepSeek-V3). keb/workloads/moe.py has the same rule and refuses a library that disagrees.
__host__ __device__ inline int moe_topk(int E) {
    int k = E / 4;
    return k < 1 ? 1 : (k > MOE_MAX_K ? MOE_MAX_K : k);
}

const char* moe_variant_name(int v);
bool moe_variant_is_fp16(int v);
// false for configs a variant cannot run (alignment, too many experts, bad block size)
bool moe_variant_supported(int v, int M, int N, int block);
// Asynchronous launch on stream s. 'in' is M x N logits, 'weights' M x k (float*, or __half* for
// fp16 variants), 'ids' M x k int32, with k = moe_topk(N).
// Returns false if the config is unsupported (nothing launched).
bool launch_moe(int v, const void* in, void* weights, int* ids, int M, int N, int block, cudaStream_t s);
