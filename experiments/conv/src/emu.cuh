#pragma once
// GPU build: just the CUDA headers plus two macros (dynamic smem, kernel launch).
// CPU build (-DEMU): a small CUDA stand-in so the kernels can be RUN and checked on a machine with
// no GPU (emu/test_emu.cpp). Every CUDA thread is a std::thread; blocks run one at a time;
// __syncthreads / __syncwarp are std::barrier; shuffles exchange registers through a per-warp buffer.
// It checks indexing, tiling and synchronisation placement, not speed or races that depend on real
// warp scheduling. Trimmed copy of experiments/attention/src/emu.cuh: conv is fp32 only, so the
// fp16 / mma.sync / ldmatrix / WMMA parts are left out (they also need g++ >= 12 for _Float16).
#ifndef EMU
#include <cuda_runtime.h>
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

inline float __expf(float x) { return expf(x); }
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
