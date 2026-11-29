#pragma once
// GPU build: just the CUDA headers plus two macros (dynamic smem, kernel launch).
// CPU build (-DEMU): a small CUDA stand-in so the kernels can be RUN and checked on a machine with
// no GPU (emu/test_emu.cpp). Every CUDA thread is a std::thread; blocks run one at a time;
// __syncthreads / __syncwarp are std::barrier; shuffles, mma.sync and ldmatrix exchange
// registers through a per-warp buffer, using the fragment layouts from the PTX ISA manual.
// It checks indexing, fragment layouts and synchronisation placement, not speed or races that
// depend on real warp scheduling (cp.async is a plain synchronous copy here).
#ifndef EMU
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#define DYN_SMEM(T, name) \
    extern __shared__ __align__(16) unsigned char dyn_smem_[]; T* name = reinterpret_cast<T*>(dyn_smem_)
#define KLAUNCH(kernel, grid, block, smem, stream, ...) kernel<<<grid, block, smem, stream>>>(__VA_ARGS__)
#else
#include <cstdint>
#include <cstring>
#include <cmath>
#include <thread>
#include <barrier>
#include <vector>
#include <memory>
#include <algorithm>
#include <type_traits>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__ __restrict
#define __launch_bounds__(...)
#define __align__(n) __attribute__((aligned(n)))
#define __shared__ static  // blocks run one at a time, so a function-static is per-block storage

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
inline thread_local dim3 threadIdx, blockIdx;
inline dim3 blockDim, gridDim;

typedef void* cudaStream_t;
typedef int cudaError_t;
enum { cudaSuccess = 0 };
enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize };
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
template <class F> cudaError_t cudaFuncSetAttribute(F, cudaFuncAttribute, int) { return cudaSuccess; }

struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct uint2 { unsigned x, y; };
struct uint4 { unsigned x, y, z, w; };

struct __half { _Float16 v; };
struct __half2 { __half x, y; };
inline __half __float2half(float f) { __half h; h.v = (_Float16)f; return h; }  // round to nearest even
inline float __half2float(__half h) { return (float)h.v; }
inline __half2 __floats2half2_rn(float a, float b) { __half2 r; r.x = __float2half(a); r.y = __float2half(b); return r; }
inline float2 __half22float2(__half2 h) { float2 r; r.x = __half2float(h.x); r.y = __half2float(h.y); return r; }
inline float __expf(float x) { return expf(x); }
inline float __fdividef(float a, float b) { return a / b; }
using std::min;
using std::max;

// ---------------------------------------------------------------- per-block state
struct EmuBlock {
    std::barrier<> bar;
    std::vector<std::unique_ptr<std::barrier<>>> wbar;
    std::vector<unsigned char> dyn;
    std::vector<unsigned char> xch;  // [warp][lane][64 bytes] register exchange
    EmuBlock(int nt, size_t dyn_bytes) : bar(nt), dyn(dyn_bytes + 16), xch((size_t)((nt + 31) / 32) * 32 * 64) {
        for (int w = 0; w < (nt + 31) / 32; w++)
            wbar.emplace_back(new std::barrier<>(std::min(32, nt - 32 * w)));
    }
};
inline EmuBlock* g_blk = nullptr;
inline thread_local int t_warp = 0, t_lane = 0;

inline void __syncthreads() { g_blk->bar.arrive_and_wait(); }
inline void __syncwarp(unsigned = 0xffffffffu) { g_blk->wbar[t_warp]->arrive_and_wait(); }
inline unsigned char* emu_slot(int lane) { return &g_blk->xch[((size_t)t_warp * 32 + lane) * 64]; }

template <class T> T __shfl_xor_sync(unsigned, T v, int o) {
    memcpy(emu_slot(t_lane), &v, sizeof(T));
    __syncwarp();
    T r;
    memcpy(&r, emu_slot(t_lane ^ o), sizeof(T));
    __syncwarp();
    return r;
}

inline float emu_h(uint32_t r, int hi) {
    uint16_t b = hi ? (uint16_t)(r >> 16) : (uint16_t)(r & 0xffff);
    __half h; memcpy(&h, &b, 2);
    return __half2float(h);
}

// mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32  (PTX ISA "Matrix Fragments for mma.m16n8k16")
// groupID g = lane>>2, t = lane%4.
//  A (16x16): a0 (g, 2t..2t+1)  a1 (g+8, 2t..)  a2 (g, 2t+8..)  a3 (g+8, 2t+8..)   lower half = lower column
//  B (16x8):  b0 (k=2t..2t+1, n=g)  b1 (k=2t+8..2t+9, n=g)
//  C/D (16x8): c0,c1 (g, 2t..2t+1)  c2,c3 (g+8, 2t..2t+1)
inline void emu_mma_16816(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1, const float c[4]) {
    uint32_t mine[6] = {a[0], a[1], a[2], a[3], b0, b1};
    memcpy(emu_slot(t_lane), mine, sizeof(mine));
    __syncwarp();
    float A[16][16], B[16][8];
    for (int L = 0; L < 32; L++) {
        uint32_t f[6];
        memcpy(f, emu_slot(L), sizeof(f));
        const int g = L >> 2, t = L & 3;
        for (int h = 0; h < 2; h++) {
            A[g][2 * t + h] = emu_h(f[0], h);
            A[g + 8][2 * t + h] = emu_h(f[1], h);
            A[g][2 * t + 8 + h] = emu_h(f[2], h);
            A[g + 8][2 * t + 8 + h] = emu_h(f[3], h);
            B[2 * t + h][g] = emu_h(f[4], h);
            B[2 * t + 8 + h][g] = emu_h(f[5], h);
        }
    }
    __syncwarp();
    const int g = t_lane >> 2, t = t_lane & 3;
    const int rows[4] = {g, g, g + 8, g + 8}, cols[4] = {2 * t, 2 * t + 1, 2 * t, 2 * t + 1};
    float out[4];
    for (int i = 0; i < 4; i++) {
        float acc = c[i];
        for (int k = 0; k < 16; k++) acc += A[rows[i]][k] * B[k][cols[i]];
        out[i] = acc;
    }
    for (int i = 0; i < 4; i++) d[i] = out[i];
}

// ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16: lanes 0-7 give the row addresses of matrix 0,
// lanes 8-15 of matrix 1 (8 x 16-bit per row). With .trans, lane L receives
// (M[2t][g], M[2t+1][g]) of matrix m in register m.
inline void emu_ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* p) {
    memcpy(emu_slot(t_lane), &p, sizeof(p));
    __syncwarp();
    const int g = t_lane >> 2, t = t_lane & 3;
    uint32_t r[2];
    for (int m = 0; m < 2; m++) {
        const void *p0, *p1;
        memcpy(&p0, emu_slot(8 * m + 2 * t), sizeof(p0));
        memcpy(&p1, emu_slot(8 * m + 2 * t + 1), sizeof(p1));
        uint16_t h0, h1;
        memcpy(&h0, (const char*)p0 + 2 * g, 2);
        memcpy(&h1, (const char*)p1 + 2 * g, 2);
        r[m] = (uint32_t)h0 | ((uint32_t)h1 << 16);
    }
    __syncwarp();
    r0 = r[0]; r1 = r[1];
}

// ldmatrix.sync.aligned.m8n8.x4[.trans].shared.b16: lanes 8m..8m+7 give the row addresses of matrix m.
// Without .trans lane L receives (M[g][2t], M[g][2t+1]) of matrix m in register m; with .trans
// (M[2t][g], M[2t+1][g]).
inline void emu_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p, bool trans) {
    memcpy(emu_slot(t_lane), &p, sizeof(p));
    __syncwarp();
    const int g = t_lane >> 2, t = t_lane & 3;
    uint32_t r[4];
    for (int m = 0; m < 4; m++) {
        uint16_t h0, h1;
        if (trans) {
            const void *p0, *p1;
            memcpy(&p0, emu_slot(8 * m + 2 * t), sizeof(p0));
            memcpy(&p1, emu_slot(8 * m + 2 * t + 1), sizeof(p1));
            memcpy(&h0, (const char*)p0 + 2 * g, 2);
            memcpy(&h1, (const char*)p1 + 2 * g, 2);
        } else {
            const void* pr;
            memcpy(&pr, emu_slot(8 * m + g), sizeof(pr));
            memcpy(&h0, (const char*)pr + 4 * t, 2);
            memcpy(&h1, (const char*)pr + 4 * t + 2, 2);
        }
        r[m] = (uint32_t)h0 | ((uint32_t)h1 << 16);
    }
    __syncwarp();
    r0 = r[0]; r1 = r[1]; r2 = r[2]; r3 = r[3];
}

// ---------------------------------------------------------------- WMMA (16x16x16 only)
// Each lane keeps the whole logical tile (the real layout is opaque anyway); only lane 0 stores,
// so a missing __syncwarp before other lanes read a stored tile shows up as wrong results.
namespace nvcuda { namespace wmma {
struct matrix_a {}; struct matrix_b {}; struct accumulator {};
struct row_major {}; struct col_major {};
enum layout_t { mem_row_major, mem_col_major };
template <class Use, int M, int N, int K, class T, class Layout = void> struct fragment { float v[256]; };
template <class F> void fill_fragment(F& f, float x) { for (float& e : f.v) e = x; }
template <class Use, class L>
void load_matrix_sync(fragment<Use, 16, 16, 16, __half, L>& f, const __half* p, unsigned ldm) {
    const bool rm = std::is_same<L, row_major>::value;
    for (int r = 0; r < 16; r++)
        for (int c = 0; c < 16; c++) f.v[r * 16 + c] = __half2float(rm ? p[r * ldm + c] : p[c * ldm + r]);
}
inline void load_matrix_sync(fragment<accumulator, 16, 16, 16, float>& f, const float* p, unsigned ldm, layout_t l) {
    for (int r = 0; r < 16; r++)
        for (int c = 0; c < 16; c++) f.v[r * 16 + c] = (l == mem_row_major) ? p[r * ldm + c] : p[c * ldm + r];
}
inline void store_matrix_sync(float* p, const fragment<accumulator, 16, 16, 16, float>& f, unsigned ldm, layout_t l) {
    if (t_lane != 0) return;
    for (int r = 0; r < 16; r++)
        for (int c = 0; c < 16; c++) ((l == mem_row_major) ? p[r * ldm + c] : p[c * ldm + r]) = f.v[r * 16 + c];
}
template <class LA, class LB>
void mma_sync(fragment<accumulator, 16, 16, 16, float>& d, const fragment<matrix_a, 16, 16, 16, __half, LA>& a,
              const fragment<matrix_b, 16, 16, 16, __half, LB>& b, const fragment<accumulator, 16, 16, 16, float>& c) {
    float t[256];
    for (int r = 0; r < 16; r++)
        for (int n = 0; n < 16; n++) {
            float acc = c.v[r * 16 + n];
            for (int k = 0; k < 16; k++) acc += a.v[r * 16 + k] * b.v[k * 16 + n];
            t[r * 16 + n] = acc;
        }
    memcpy(d.v, t, sizeof(t));
}
}}  // namespace nvcuda::wmma

// ---------------------------------------------------------------- launch
template <class F> void emu_launch(dim3 grid, dim3 block, size_t dyn, F fn) {
    const int nt = block.x * block.y * block.z;
    blockDim = block; gridDim = grid;
    for (unsigned bz = 0; bz < grid.z; bz++)
        for (unsigned by = 0; by < grid.y; by++)
            for (unsigned bx = 0; bx < grid.x; bx++) {
                EmuBlock b(nt, dyn);
                g_blk = &b;
                std::vector<std::thread> th;
                th.reserve(nt);
                for (int i = 0; i < nt; i++)
                    th.emplace_back([&, i] {
                        threadIdx = dim3(i % block.x, (i / block.x) % block.y, i / (block.x * block.y));
                        blockIdx = dim3(bx, by, bz);
                        t_warp = i / 32; t_lane = i % 32;
                        fn();
                        // an exited thread no longer takes part in barriers (as on the GPU)
                        b.bar.arrive_and_drop();
                        b.wbar[t_warp]->arrive_and_drop();
                    });
                for (auto& t : th) t.join();
            }
}
#define DYN_SMEM(T, name) T* name = reinterpret_cast<T*>(g_blk->dyn.data())
#define KLAUNCH(kernel, grid, block, smem, stream, ...) \
    emu_launch(dim3(grid), dim3(block), smem, [=] { kernel(__VA_ARGS__); })
#endif
