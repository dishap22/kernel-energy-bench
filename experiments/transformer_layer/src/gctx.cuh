#pragma once
// Executors: where a kernel runs. The primary one is the normal CUDA context (all SMs). A green one
// is a CUDA green context (driver API, CUDA 12.4+) that owns exactly k SMs: any kernel launched on
// its stream, including cuBLAS kernels and our attention kernels, can only use those k SMs.
// Driver functions are fetched with cudaGetDriverEntryPointByVersion, so there is no -lcuda link.
// Every executor has its own stream, cuBLAS handle and event (events order steps across executors).
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cublas_v2.h>
#include <string>
#include <cstdio>
#include "common.cuh"

#define CUBLAS_CHECK(x)                                                                 \
    do {                                                                                \
        cublasStatus_t s_ = (x);                                                        \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                              \
            fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)s_);   \
            exit(1);                                                                    \
        }                                                                               \
    } while (0)

struct Drv {
    PFN_cuDeviceGet_v2000 deviceGet = nullptr;
    PFN_cuCtxGetCurrent_v4000 ctxGetCurrent = nullptr;
    PFN_cuCtxSetCurrent_v4000 ctxSetCurrent = nullptr;
    PFN_cuDeviceGetDevResource_v12040 getDevResource = nullptr;
    PFN_cuDevSmResourceSplitByCount_v12040 split = nullptr;
    PFN_cuDevResourceGenerateDesc_v12040 genDesc = nullptr;
    PFN_cuGreenCtxCreate_v12040 greenCreate = nullptr;
    PFN_cuCtxFromGreenCtx_v12040 fromGreen = nullptr;
    PFN_cuGreenCtxStreamCreate_v12050 greenStream = nullptr;
    bool basic = false, green = false;

    template <class T> bool get(const char* name, T& fn, unsigned ver) {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q;
        if (cudaGetDriverEntryPointByVersion(name, &p, ver, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess || !p) {
            fprintf(stderr, "  driver function %s (v%u) not available\n", name, ver);
            return false;
        }
        fn = reinterpret_cast<T>(p);
        return true;
    }
    void load() {
        basic = get("cuDeviceGet", deviceGet, 2000) & get("cuCtxGetCurrent", ctxGetCurrent, 4000) &
                get("cuCtxSetCurrent", ctxSetCurrent, 4000);
        green = basic & get("cuDeviceGetDevResource", getDevResource, 12040) &
                get("cuDevSmResourceSplitByCount", split, 12040) & get("cuDevResourceGenerateDesc", genDesc, 12040) &
                get("cuGreenCtxCreate", greenCreate, 12040) & get("cuCtxFromGreenCtx", fromGreen, 12040) &
                get("cuGreenCtxStreamCreate", greenStream, 12050);
    }
};
inline Drv g_drv;

#define CU_TRY(x, what)                                                                        \
    do {                                                                                       \
        CUresult r_ = (x);                                                                     \
        if (r_ != CUDA_SUCCESS) {                                                              \
            fprintf(stderr, "  %s failed (CUresult %d)\n", what, (int)r_);                     \
            return false;                                                                      \
        }                                                                                      \
    } while (0)

struct Exec {
    std::string name = "native";
    int k = 0, k_actual = 0;  // k = 0: all SMs
    bool green = false;
    CUcontext ctx = nullptr;
    cudaStream_t st = nullptr;
    cublasHandle_t blas = nullptr;
    cudaEvent_t ev = nullptr;
};

inline void use(const Exec& e) {
    if (g_drv.basic && e.ctx) {
        CUresult r = g_drv.ctxSetCurrent(e.ctx);
        if (r != CUDA_SUCCESS) { fprintf(stderr, "cuCtxSetCurrent failed (%d)\n", (int)r); exit(1); }
    }
}

// after cudaSetDevice + cudaFree(0): the primary context is current
inline bool make_primary(Exec& e, int nSM) {
    e = Exec();
    e.k_actual = nSM;
    if (g_drv.basic) CU_TRY(g_drv.ctxGetCurrent(&e.ctx), "cuCtxGetCurrent");
    CUDA_CHECK(cudaStreamCreateWithFlags(&e.st, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&e.ev, cudaEventDisableTiming));
    CUBLAS_CHECK(cublasCreate(&e.blas));
    CUBLAS_CHECK(cublasSetStream(e.blas, e.st));
    return true;
}

// a green context over an SM resource (one group from cuDevSmResourceSplitByCount, or its remainder)
inline bool green_from(Exec& e, CUdevice dev, CUdevResource& res, int k_req, const Exec& primary) {
    e = Exec();
    CUdevResourceDesc desc;
    CU_TRY(g_drv.genDesc(&desc, &res, 1), "cuDevResourceGenerateDesc");
    CUgreenCtx g;
    CU_TRY(g_drv.greenCreate(&g, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM), "cuGreenCtxCreate");
    CU_TRY(g_drv.fromGreen(&e.ctx, g), "cuCtxFromGreenCtx");
    CUstream s;
    CU_TRY(g_drv.greenStream(&s, g, CU_STREAM_NON_BLOCKING, 0), "cuGreenCtxStreamCreate");
    e.st = (cudaStream_t)s;
    e.k = k_req;
    e.k_actual = (int)res.sm.smCount;
    e.green = true;
    e.name = "gctx" + std::to_string(e.k_actual);
    use(e);
    bool ok = cudaEventCreateWithFlags(&e.ev, cudaEventDisableTiming) == cudaSuccess &&
              cublasCreate(&e.blas) == CUBLAS_STATUS_SUCCESS && cublasSetStream(e.blas, e.st) == CUBLAS_STATUS_SUCCESS;
    use(primary);
    if (!ok) fprintf(stderr, "  event / cuBLAS setup in green context k=%d failed\n", k_req);
    return ok;
}

// k SMs taken from the whole device and the remainder; small = the k-SM group, rest = the other SMs
inline bool green_split(int device, int k, CUdevResource& part, CUdevResource& rest, CUdevice& dev) {
    if (!g_drv.green) return false;
    CU_TRY(g_drv.deviceGet(&dev, device), "cuDeviceGet");
    CUdevResource all;
    CU_TRY(g_drv.getDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM), "cuDeviceGetDevResource");
    unsigned n = 1;
    CU_TRY(g_drv.split(&part, &n, &all, &rest, 0, (unsigned)k), "cuDevSmResourceSplitByCount");
    if (n < 1) { fprintf(stderr, "  split gave no group for k=%d\n", k); return false; }
    return true;
}

// a green context with k SMs (k is rounded up by the driver to its granularity: 2 SMs on sm_8x/sm_9x)
inline bool make_green(Exec& e, int device, int k, const Exec& primary) {
    CUdevResource part, rest;
    CUdevice dev;
    if (!green_split(device, k, part, rest, dev)) return false;
    return green_from(e, dev, part, k, primary);
}

// two green contexts on DISJOINT SMs: 'small' gets k SMs, 'rest' gets all the others
inline bool make_green_pair(Exec& small, Exec& rest_e, int device, int k, const Exec& primary) {
    CUdevResource part, rest;
    CUdevice dev;
    if (!green_split(device, k, part, rest, dev)) return false;
    return green_from(small, dev, part, k, primary) && green_from(rest_e, dev, rest, 0, primary);
}

// which SMs a launch actually lands on: many short blocks, each sets a bit for its %smid
__global__ void k_smid_probe(unsigned* mask) {
    unsigned id;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
    if (threadIdx.x == 0) atomicOr(&mask[(id >> 5) & 31], 1u << (id & 31));
    const long long t0 = clock64();
    while (clock64() - t0 < 20000) {}
}

inline int count_sms_used(const Exec& e, unsigned* dmask, unsigned* hout = nullptr) {
    use(e);
    CUDA_CHECK(cudaMemsetAsync(dmask, 0, 32 * sizeof(unsigned), e.st));
    k_smid_probe<<<4096, 64, 0, e.st>>>(dmask);
    unsigned h[32];
    CUDA_CHECK(cudaMemcpyAsync(h, dmask, sizeof(h), cudaMemcpyDeviceToHost, e.st));
    CUDA_CHECK(cudaStreamSynchronize(e.st));
    int c = 0;
    for (int i = 0; i < 32; i++) { c += __builtin_popcount(h[i]); if (hout) hout[i] = h[i]; }
    return c;
}
