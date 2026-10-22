// Plain-C entry points so Python (via ctypes) can call the LayerNorm kernels.
// Each function here just forwards to kernels.cu with C linkage and simple int / pointer arguments.
#include <cuda_runtime.h>
#include "kernels.cuh"

#ifdef _WIN32
#define KEB_API extern "C" __declspec(dllexport)
#else
#define KEB_API extern "C"
#endif

KEB_API int keb_layernorm_variant_count() { return LN_COUNT; }

KEB_API const char* keb_layernorm_variant_name(int v) { return ln_variant_name(v); }

KEB_API int keb_layernorm_variant_is_fp16(int v) { return ln_variant_is_fp16(v) ? 1 : 0; }

// The epsilon the kernels use, so the Python reference can match it.
KEB_API float keb_layernorm_eps() { return LN_EPS; }

KEB_API int keb_layernorm_supported(int v, int M, int N, int block) {
    return ln_variant_supported(v, M, N, block) ? 1 : 0;
}

// Launch asynchronously on 'stream' (a cudaStream_t passed as a plain pointer).
// Returns 0 on success, 1 if the variant can't run this config, 2 if the launch failed.
KEB_API int keb_layernorm_launch(int v, const void* in, void* out, int M, int N, int block, void* stream) {
    if (!launch_layernorm(v, in, out, M, N, block, static_cast<cudaStream_t>(stream))) return 1;
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}
