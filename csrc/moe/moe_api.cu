// Plain-C entry points so Python (via ctypes) can call the MoE routing kernels.
// Each function here just forwards to kernels.cu with C linkage and simple int / pointer arguments.
#include <cuda_runtime.h>
#include "kernels.cuh"

#ifdef _WIN32
#define KEB_API extern "C" __declspec(dllexport)
#else
#define KEB_API extern "C"
#endif

KEB_API int keb_moe_variant_count() { return MOE_COUNT; }

KEB_API const char* keb_moe_variant_name(int v) { return moe_variant_name(v); }

KEB_API int keb_moe_variant_is_fp16(int v) { return moe_variant_is_fp16(v) ? 1 : 0; }

// k the kernels use for E experts, so the Python side can check it uses the same.
KEB_API int keb_moe_topk(int E) { return moe_topk(E); }

KEB_API int keb_moe_supported(int v, int M, int N, int block) {
    return moe_variant_supported(v, M, N, block) ? 1 : 0;
}

// Launch asynchronously on 'stream' (a cudaStream_t passed as a plain pointer).
// Returns 0 on success, 1 if the variant can't run this config, 2 if the launch failed.
KEB_API int keb_moe_launch(int v, const void* in, void* weights, void* ids, int M, int N, int block, void* stream) {
    if (!launch_moe(v, in, weights, static_cast<int*>(ids), M, N, block, static_cast<cudaStream_t>(stream)))
        return 1;
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}
