#pragma once
// Layout changes around attention, 16-byte (8 x fp16) vector copies, grid-stride so they can run
// natively or on exactly k SMs (1024-thread blocks + one-block-per-SM smem pad, as in rowops.cuh).
//   PERM_SPLIT   qkv [B*S][3][H][D]  ->  Q, K, V each [B][H][S][D]           (after the QKV GEMM, prefill)
//   PERM_MERGE   O [B][H][S][D]      ->  [B*S][H*D]                          (before the O GEMM, prefill)
//   PERM_APPEND  qkv [B][3][H][D]    ->  Q [B][H][D], K/V cache [B][H][L][D] at position pos (decode)
// D must be a multiple of 8.
#include "emu.cuh"
#include <algorithm>

enum PermMode { PERM_SPLIT = 0, PERM_MERGE, PERM_APPEND };

template <int MODE>
__global__ void __launch_bounds__(1024) k_perm(const __half* __restrict__ in, __half* __restrict__ o0,
                                               __half* __restrict__ o1, __half* __restrict__ o2, int B, int S,
                                               int H, int D, int L, int pos) {
    DYN_SMEM(unsigned char, pad);
    (void)pad;
    const int dv = D / 8;
    const long long nvec = (MODE == PERM_MERGE ? 1LL : 3LL) * B * S * H * dv;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < nvec; i += stride) {
        const int c = (int)(i % dv);
        long long r = i / dv;
        const int h = (int)(r % H);
        r /= H;
        const __half* src;
        __half* dst;
        if (MODE == PERM_MERGE) {  // i walks the output [t][h][c]
            const int s = (int)(r % S), b = (int)(r / S);
            src = in + (((size_t)b * H + h) * S + s) * D + c * 8;
            dst = o0 + (size_t)i * 8;
        } else {  // i walks the input [t][w][h][c]
            const int w = (int)(r % 3);
            const long long t = r / 3;
            const int s = (int)(t % S), b = (int)(t / S);
            src = in + (size_t)i * 8;
            __half* base = w == 0 ? o0 : (w == 1 ? o1 : o2);
            if (MODE == PERM_SPLIT) dst = base + (((size_t)b * H + h) * S + s) * D + c * 8;
            else dst = (w == 0) ? o0 + ((size_t)b * H + h) * D + c * 8
                                : base + (((size_t)b * H + h) * L + pos) * D + c * 8;
        }
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    }
}

// elements moved (each read once and written once, 4 bytes per element)
inline double perm_elems(int mode, int B, int S, int H, int D) { return (mode == PERM_MERGE ? 1.0 : 3.0) * B * S * H * D; }

// sms <= 0: native (256-thread blocks, one vector per thread). sms = k: k blocks of 1024 + pad.
inline void launch_perm(int mode, const __half* in, __half* o0, __half* o1, __half* o2, int B, int S, int H, int D,
                        int L, int pos, int sms, size_t pad, cudaStream_t st) {
    const long long nvec = (long long)perm_elems(mode, B, S, H, D) / 8;
    const int block = sms > 0 ? 1024 : 256;
    const int grid = sms > 0 ? sms : (int)std::min<long long>((nvec + block - 1) / block, 1 << 30);
    const size_t smem = sms > 0 ? pad : 0;
    switch (mode) {
        case PERM_SPLIT: KLAUNCH(k_perm<PERM_SPLIT>, grid, block, smem, st, in, o0, o1, o2, B, S, H, D, L, pos); break;
        case PERM_MERGE: KLAUNCH(k_perm<PERM_MERGE>, grid, block, smem, st, in, o0, o1, o2, B, S, H, D, L, pos); break;
        default: KLAUNCH(k_perm<PERM_APPEND>, grid, block, smem, st, in, o0, o1, o2, B, S, H, D, L, pos); break;
    }
}
