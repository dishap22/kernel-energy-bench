// Energy of one whole transformer layer (Llama-2-7B sized, MHA, GELU MLP), kernel by kernel, when
// each kernel may run on a different number of SMs. Two phases:
//   prefill: B=4 sequences x S=2048 tokens (T = 8192), causal
//            LN -> QKV GEMM -> split heads -> attention (A9) -> merge heads -> O GEMM
//            -> fused add+LN -> MLP up GEMM -> GELU -> MLP down GEMM -> residual add
//   decode : one new token for B=16 sequences against a KV cache of L=4096
//            LN -> QKV GEMM -> append to KV cache -> decode attention (D4) -> O GEMM
//            -> fused add+LN -> MLP up -> GELU -> MLP down -> residual add
// GEMMs are cuBLAS (fp16 in/out, fp32 accumulate); everything else is our kernels.
// Part 1 (per kernel): each kernel alone, natively, on a green context with k SMs ("gctx"), and, for
//   our grid-stride kernels, as a persistent launch of k one-block-per-SM blocks ("pad").
// Part 2 (whole layer): the full sequence of kernels back to back, with
//   native            everything on all SMs
//   uniform_k         everything on a k-SM green context
//   best_tolX         per kernel, the setting with the lowest energy whose time is <= X * native
//                     (picked from part 1, at the current clock)
// Run it once per SM clock (scripts/run_block.sh locks the clocks); the analysis combines clocks.
// Eval 3 additions:
//   --phases prefill_fused   the prefill layer with 4 memory-only kernels removed: attention reads Q/K/V
//                            straight from the QKV GEMM output and writes O merged (no split/merge heads),
//                            GELU is a cuBLASLt epilogue of the up GEMM, the residual add is beta = 1 in the
//                            down GEMM. --fattn picks the attention rung (9 = A9, 10-14 = A10a-e).
//   --dvar V                 decode attention rung in the decode layer (4 = D4, 6 = D6 more loads in flight)
//   --tail_mhz F             (--coloc 2, root) extra "split_dK_tail" settings: when prefill finishes first,
//                            lock the SM clock to F MHz for the decode-only tail, then restore.
//   --weights DIR            real Llama-2-7B layer-0 weights + real token embeddings as the layer input
//                            (files from tools/get_llama_layer.py). Layer structure stays ours: LayerNorm
//                            (not RMSNorm, biases 0) and a GELU MLP (the gate projection is not used).
//   --coloc 3 --trace F,F..  after the fixed-mix calibration (as --coloc 2), run a whole trace of mixes back
//                            to back in one energy window per policy: serial, each static split, and
//                            "dynamic" = per segment the setting that was cheapest for that mix.
//   --pair 1                 co-locate a different pair: causal attention alone (--fattn rung, B x H x S x D
//                            of the layer) as the "prefill" side and softmax rows (--pm x --pn) as the
//                            "decode" side (compute-bound + memory-bound). Output names use attn / softmax.
#include "common.cuh"
#include "energy.cuh"
#include "rowops.cuh"
#include "permute.cuh"
#include "decode.cuh"
#include "gctx.cuh"
#include "attn/kernels.cuh"
#include <cublasLt.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

struct Args {
    std::string phases = "prefill,decode", ks = "96,64,48,32", mechs = "gctx,pad", tols = "1.02,1.10";
    std::string out = "results_block_kernels.csv", bout = "results_block.csv", cout = "results_coloc.csv";
    std::string splits = "16,24,32,48,64,96", mixes = "0.1,0.25,0.5,0.75,0.9", mout = "results_mix.csv";
    double mwork = 3.0, tp_ref = 0, td_ref = 0;  // per-layer times that set the work (0: this clock's alone rows)
    int coloc = 0, dbatch = 8, fattn = 9, dvar = 4, tail_mhz = 0, pair = 0, pm = 16384, pn = 4096;
    std::string weights, trace = "0.75,0.25,0.5,0.1,0.9", tout = "results_trace.csv";
    double cwindow = 3.0;
    int B = 4, S = 2048, dB = 16, L = 4096, d = 4096, H = 32, F = 11008;
    int trials = 3, device = 0, lock = 0, check = 1, block_sweep = 1;
    int profile = 0;  // 1: ncu mode (scripts/profile_ncu.sh): each step once, no timing or energy
    std::string manifest = "profile_manifest.csv";
    double window = 1.5, bwindow = 3.0, warmup = 2.0, idle = 3.0, cooldown = 0.1;
};

static std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> r;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ',')) if (!t.empty()) r.push_back(t);
    return r;
}

static Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--phases") a.phases = v;
        else if (k == "--ks") a.ks = v;
        else if (k == "--mechs") a.mechs = v;
        else if (k == "--tols") a.tols = v;
        else if (k == "--out") a.out = v;
        else if (k == "--bout") a.bout = v;
        else if (k == "--B") a.B = atoi(v.c_str());
        else if (k == "--S") a.S = atoi(v.c_str());
        else if (k == "--dB") a.dB = atoi(v.c_str());
        else if (k == "--L") a.L = atoi(v.c_str());
        else if (k == "--d") a.d = atoi(v.c_str());
        else if (k == "--H") a.H = atoi(v.c_str());
        else if (k == "--F") a.F = atoi(v.c_str());
        else if (k == "--trials") a.trials = atoi(v.c_str());
        else if (k == "--device") a.device = atoi(v.c_str());
        else if (k == "--lock") a.lock = atoi(v.c_str());
        else if (k == "--check") a.check = atoi(v.c_str());
        else if (k == "--block_sweep") a.block_sweep = atoi(v.c_str());
        else if (k == "--window") a.window = atof(v.c_str());
        else if (k == "--bwindow") a.bwindow = atof(v.c_str());
        else if (k == "--warmup") a.warmup = atof(v.c_str());
        else if (k == "--idle") a.idle = atof(v.c_str());
        else if (k == "--cooldown") a.cooldown = atof(v.c_str());
        else if (k == "--coloc") a.coloc = atoi(v.c_str());
        else if (k == "--splits") a.splits = v;
        else if (k == "--cwindow") a.cwindow = atof(v.c_str());
        else if (k == "--dbatch") a.dbatch = atoi(v.c_str());
        else if (k == "--cout") a.cout = v;
        else if (k == "--mixes") a.mixes = v;
        else if (k == "--mout") a.mout = v;
        else if (k == "--mwork") a.mwork = atof(v.c_str());
        else if (k == "--tp_ref") a.tp_ref = atof(v.c_str());
        else if (k == "--td_ref") a.td_ref = atof(v.c_str());
        else if (k == "--fattn") a.fattn = atoi(v.c_str());
        else if (k == "--dvar") a.dvar = atoi(v.c_str());
        else if (k == "--tail_mhz") a.tail_mhz = atoi(v.c_str());
        else if (k == "--weights") a.weights = v;
        else if (k == "--trace") a.trace = v;
        else if (k == "--tout") a.tout = v;
        else if (k == "--pair") a.pair = atoi(v.c_str());
        else if (k == "--pm") a.pm = atoi(v.c_str());
        else if (k == "--pn") a.pn = atoi(v.c_str());
        else if (k == "--profile") a.profile = atoi(v.c_str());
        else if (k == "--manifest") a.manifest = v;
        else { fprintf(stderr, "unknown arg %s\n", k.c_str()); exit(1); }
    }
    return a;
}

// ------------------------------------------------------------------ deterministic random fill
__host__ __device__ inline float hrand(unsigned seed, unsigned long long i) {  // uniform in [-1, 1)
    unsigned long long z = i * 0x9E3779B97F4A7C15ull + (seed + 1ull) * 0xD1B54A32D192ED03ull;
    z ^= z >> 31; z *= 0xBF58476D1CE4E5B9ull; z ^= z >> 27; z *= 0x94D049BB133111EBull; z ^= z >> 31;
    return (float)(z >> 40) * (2.f / 16777216.f) - 1.f;
}
__global__ void k_fill(__half* p, size_t n, unsigned seed, float scale, float offset) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = __float2half(offset + scale * hrand(seed, i));
}
// profile mode: launched before each profiled step, so merge_ncu.py can split cuBLAS's kernels by step
__global__ void layer_marker() {}

static unsigned g_seed = 1;
static __half* dalloc(size_t n, float scale = 0.f, float offset = 0.f) {
    __half* p;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(__half)));
    k_fill<<<1024, 256>>>(p, n, g_seed++, scale, offset);
    CUDA_CHECK(cudaGetLastError());
    return p;
}
static std::vector<__half> d2h(const __half* p, size_t n) {
    std::vector<__half> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), p, n * sizeof(__half), cudaMemcpyDeviceToHost));
    return h;
}
static inline double hf(__half x) { return __half2float(x); }

// ------------------------------------------------------------------ real weights (--weights)
static std::vector<__half> g_x;  // real token embeddings [rows][d]; empty = random layer input
static bool read_f16(const std::string& path, size_t n, std::vector<__half>& h) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); return false; }
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n == 0) n = (size_t)sz / 2;
    if ((size_t)sz != n * 2) { fprintf(stderr, "%s: %ld bytes, expected %zu\n", path.c_str(), sz, n * 2); fclose(f); return false; }
    h.resize(n);
    const size_t r = fread(h.data(), 2, n, f);
    fclose(f);
    return r == n;
}
static inline __half to_h(__half raw, bool bf16) {  // checkpoint value -> fp16
    if (!bf16) return raw;
    unsigned short u;
    memcpy(&u, &raw, 2);
    const unsigned int f = (unsigned int)u << 16;
    float x;
    memcpy(&x, &f, 4);
    return __float2half(x);
}
static void load_x(__half* x, size_t rows, int d) {  // layer input = real embeddings (repeated if fewer rows)
    if (g_x.empty()) return;
    const size_t have = g_x.size() / d;
    for (size_t r = 0; r < rows; r += have)
        CUDA_CHECK(cudaMemcpy(x + r * d, g_x.data(), std::min(have, rows - r) * d * 2, cudaMemcpyHostToDevice));
}
static inline double relerr(double got, double want, double floor_ = 1e-2) {
    return std::isfinite(got) ? std::fabs(got - want) / (floor_ + std::fabs(want)) : 1e30;
}

// ------------------------------------------------------------------ steps
enum Mech { M_NATIVE = 0, M_GCTX, M_PAD };
static const char* mech_name(int m) { return m == M_NATIVE ? "native" : m == M_GCTX ? "gctx" : "pad"; }

struct Step {
    std::string name, kind;
    double flops = 0, bytes = 0;
    bool padable = false;
    std::function<void(cudaStream_t, cublasHandle_t, int)> run;  // (stream, cuBLAS handle, pad k or 0)
    std::function<double()> check;                                // CPU check after a native run, max rel err
    const __half* out = nullptr;                                  // compared across settings
    size_t out_n = 0;
};

struct Gemm {
    int M, N, K;
    const __half* A;
    std::vector<__half*> W;  // identical copies, rotated so a small weight is not served from L2 when repeated alone
    __half* C;
    size_t rot = 0;
    void run(cublasHandle_t h) {
        const float al = 1.f, be = 0.f;
        const __half* w = W[rot++ % W.size()];
        // row-major C[M][N] = A[M][K] W[K][N]  ==  column-major C^T = W^T A^T
        CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &al, w, CUDA_R_16F, N, A, CUDA_R_16F, K, &be,
                                  C, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
    double check() const {
        double e = 0;
        std::mt19937 r(5);
        std::vector<__half> a(K), w(K);
        for (int s = 0; s < 24; s++) {
            const int i = (s == 0) ? 0 : (s == 1 ? M - 1 : (int)(r() % M)), j = (s == 0) ? 0 : (s == 1 ? N - 1 : (int)(r() % N));
            CUDA_CHECK(cudaMemcpy(a.data(), A + (size_t)i * K, K * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy2D(w.data(), 2, W[0] + j, (size_t)N * 2, 2, K, cudaMemcpyDeviceToHost));
            double want = 0;
            for (int k = 0; k < K; k++) want += hf(a[k]) * hf(w[k]);
            __half got;
            CUDA_CHECK(cudaMemcpy(&got, C + (size_t)i * N + j, 2, cudaMemcpyDeviceToHost));
            e = std::max(e, relerr(hf(got), want));
        }
        return e;
    }
};

static std::vector<__half*> weight_copies(int K, int N, unsigned seed) {
    const size_t n = (size_t)K * N, bytes = n * 2;
    const int copies = (int)std::min<size_t>(8, std::max<size_t>(1, (256ull << 20) / bytes + 1));
    std::vector<__half*> w;
    for (int c = 0; c < copies; c++) {
        __half* p;
        CUDA_CHECK(cudaMalloc(&p, bytes));
        k_fill<<<1024, 256>>>(p, n, seed, std::sqrt(3.f / K), 0.f);  // same seed -> identical copies, var 1/K
        w.push_back(p);
    }
    CUDA_CHECK(cudaGetLastError());
    return w;
}

// CPU reference for one row of a row op
static double rowop_check(int op, const __half* x, const __half* res, const __half* g, const __half* b,
                          const __half* y, const __half* hout, int M, int N) {
    double e = 0;
    const auto G = d2h(g, N), Bt = d2h(b, N);
    for (int row : {0, M / 2 + 1, M - 1}) {
        auto X = d2h(x + (size_t)row * N, N), Y = d2h(y + (size_t)row * N, N);
        std::vector<double> v(N);
        if (op == OP_ADD || op == OP_ADD_LN) {
            auto R = d2h(res + (size_t)row * N, N);
            for (int i = 0; i < N; i++) v[i] = hf(__float2half((float)(hf(X[i]) + hf(R[i]))));
        } else {
            for (int i = 0; i < N; i++) v[i] = hf(X[i]);
        }
        if (op == OP_ADD_LN) {
            auto Hh = d2h(hout + (size_t)row * N, N);
            for (int i = 0; i < N; i++) e = std::max(e, relerr(hf(Hh[i]), v[i]));
        }
        double mean = 0, var = 0;
        for (double t : v) mean += t;
        mean /= N;
        for (double t : v) var += (t - mean) * (t - mean);
        var /= N;
        if (op == OP_SOFTMAX) {
            double mx = -1e300, sum = 0;
            for (double t : v) mx = std::max(mx, t);
            for (double t : v) sum += std::exp(t - mx);
            for (int i = 0; i < N; i++) e = std::max(e, relerr(hf(Y[i]) * N, std::exp(v[i] - mx) / sum * N));
            continue;
        }
        for (int i = 0; i < N; i++) {
            double want;
            if (op == OP_ADD || op == OP_COPY) want = v[i];
            else if (op == OP_GELU) want = 0.5 * v[i] * (1 + std::tanh(0.7978845608 * (v[i] + 0.044715 * v[i] * v[i] * v[i])));
            else want = (v[i] - mean) / std::sqrt(var + 1e-5) * hf(G[i]) + hf(Bt[i]);
            e = std::max(e, relerr(hf(Y[i]), want));
        }
    }
    return e;
}

// exact check of a layout change on sampled 8-element vectors
static double perm_check(int mode, const __half* in, const __half* o0, const __half* o1, const __half* o2, int B,
                         int S, int H, int D, int L, int pos) {
    const long long nvec = (long long)perm_elems(mode, B, S, H, D) / 8;
    const int dv = D / 8;
    std::mt19937_64 r(3);
    double e = 0;
    for (int s_ = 0; s_ < 64; s_++) {
        const long long i = s_ == 0 ? 0 : (s_ == 1 ? nvec - 1 : (long long)(r() % nvec));
        const int c = (int)(i % dv);
        long long q = i / dv;
        const int h = (int)(q % H);
        q /= H;
        const __half *src, *dst;
        if (mode == PERM_MERGE) {
            const int s = (int)(q % S), b = (int)(q / S);
            src = in + (((size_t)b * H + h) * S + s) * D + c * 8;
            dst = o0 + (size_t)i * 8;
        } else {
            const int w = (int)(q % 3);
            const long long t = q / 3;
            const int s = (int)(t % S), b = (int)(t / S);
            src = in + (size_t)i * 8;
            const __half* base = w == 0 ? o0 : (w == 1 ? o1 : o2);
            dst = mode == PERM_SPLIT ? base + (((size_t)b * H + h) * S + s) * D + c * 8
                                     : (w == 0 ? o0 + ((size_t)b * H + h) * D + c * 8
                                               : base + (((size_t)b * H + h) * L + pos) * D + c * 8);
        }
        auto a = d2h(src, 8), bb = d2h(dst, 8);
        for (int j = 0; j < 8; j++) e = std::max(e, hf(a[j]) == hf(bb[j]) ? 0.0 : 1.0);
    }
    return e;
}

// one query row of attention against keys [0, nk) of one (b, h); q/K/V rows of length D
static double attn_row_check(const __half* q, const __half* K, const __half* V, const __half* o, int nk, int D) {
    auto Q = d2h(q, D), Kh = d2h(K, (size_t)nk * D), Vh = d2h(V, (size_t)nk * D), O = d2h(o, D);
    std::vector<double> s(nk);
    double m = -1e300;
    for (int j = 0; j < nk; j++) {
        double t = 0;
        for (int d = 0; d < D; d++) t += hf(Q[d]) * hf(Kh[(size_t)j * D + d]);
        s[j] = t / std::sqrt((double)D);
        m = std::max(m, s[j]);
    }
    double z = 0;
    for (auto& t : s) { t = std::exp(t - m); z += t; }
    double e = 0;
    for (int d = 0; d < D; d++) {
        double want = 0;
        for (int j = 0; j < nk; j++) want += s[j] * hf(Vh[(size_t)j * D + d]);
        e = std::max(e, relerr(hf(O[d]), want / z, 2e-2));
    }
    return e;
}

// same, for a decode rung that reads the fp8 cache: the reference uses the dequantized fp8 values it reads
static double attn_row_check_f8(const __half* q, const unsigned char* K8, const unsigned char* V8, const __half* o, int nk, int D) {
    auto Q = d2h(q, D), O = d2h(o, D);
    std::vector<unsigned char> Kb((size_t)nk * D), Vb((size_t)nk * D);
    CUDA_CHECK(cudaMemcpy(Kb.data(), K8, Kb.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(Vb.data(), V8, Vb.size(), cudaMemcpyDeviceToHost));
    std::vector<double> s(nk);
    double m = -1e300;
    for (int j = 0; j < nk; j++) {
        double t = 0;
        for (int d = 0; d < D; d++) t += hf(Q[d]) * f8_decode(Kb[(size_t)j * D + d]);
        s[j] = t / std::sqrt((double)D);
        m = std::max(m, s[j]);
    }
    double z = 0;
    for (auto& t : s) { t = std::exp(t - m); z += t; }
    double e = 0;
    for (int d = 0; d < D; d++) {
        double want = 0;
        for (int j = 0; j < nk; j++) want += s[j] * f8_decode(Vb[(size_t)j * D + d]);
        e = std::max(e, relerr(hf(O[d]), want / z, 2e-2));
    }
    return e;
}
// fp8 copy of the cache row the kv_append step just wrote (position pos of every [b][h])
__global__ void k_append_f8(const __half* __restrict__ K, const __half* __restrict__ V, unsigned char* __restrict__ K8,
                            unsigned char* __restrict__ V8, int BH, int L, int D, int pos) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < BH * D; i += gridDim.x * blockDim.x) {
        const size_t at = ((size_t)(i / D) * L + pos) * D + i % D;
        K8[at] = f8_encode(__half2float(K[at]));
        V8[at] = f8_encode(__half2float(V[at]));
    }
}

static double mean(const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return v.empty() ? NAN : s / v.size(); }
static double stdev(const std::vector<double>& v) {
    if (v.size() < 2) return 0;
    double m = mean(v), s = 0;
    for (double x : v) s += (x - m) * (x - m);
    return std::sqrt(s / (v.size() - 1));
}

// ------------------------------------------------------------------ the two phases
struct Weights {
    std::vector<__half*> qkv, o, up, down;
    __half *g1, *b1, *g2, *b2;
};

static std::vector<Step> build_prefill(const Args& a, const Weights& W, std::vector<std::unique_ptr<Gemm>>& gemms,
                                       size_t pad, const __half** final_out, size_t* final_n) {
    const int B = a.B, S = a.S, T = B * S, d = a.d, H = a.H, D = d / H, F = a.F;
    const size_t Td = (size_t)T * d;
    __half* x = dalloc(Td, std::sqrt(3.f));
    load_x(x, T, d);
    __half* xn = dalloc(Td);
    __half* qkv = dalloc(3 * Td);
    __half *Q = dalloc(Td), *K = dalloc(Td), *V = dalloc(Td), *O = dalloc(Td);
    __half *ao = dalloc(Td), *y = dalloc(Td), *h = dalloc(Td), *xn2 = dalloc(Td);
    __half *u = dalloc((size_t)T * F), *ug = dalloc((size_t)T * F), *z = dalloc(Td), *out = dalloc(Td);
    const size_t ws_bytes = variant_workspace_bytes(V_A9_EXP2_SYNC, B * H, S, D);
    void* ws = nullptr;
    if (ws_bytes) CUDA_CHECK(cudaMalloc(&ws, ws_bytes));
    if (!variant_supported(V_A9_EXP2_SYNC, B * H, S, D, 128)) { fprintf(stderr, "A9 does not support this shape\n"); exit(1); }
    auto G = [&](int M, int N, int Kd, const __half* A, const std::vector<__half*>& w, __half* C) {
        gemms.emplace_back(new Gemm{M, N, Kd, A, w, C});
        return gemms.back().get();
    };
    Gemm* gq = G(T, 3 * d, d, xn, W.qkv, qkv);
    Gemm* go = G(T, d, d, ao, W.o, y);
    Gemm* gu = G(T, F, d, xn2, W.up, u);
    Gemm* gd = G(T, d, F, ug, W.down, z);
    std::vector<Step> st;
    auto rowop = [&](const char* name, int op, const __half* in, const __half* res, __half* outp, __half* hout,
                     const __half* g, const __half* b, int N) {
        Step s;
        s.name = name; s.kind = "rowop"; s.padable = true;
        s.bytes = op_bytes_per_elem(op) * T * N;
        s.run = [=](cudaStream_t q, cublasHandle_t, int k) { launch_op(op, in, outp, g, b, T, N, k, pad, q, res, hout); };
        s.check = [=]() { return rowop_check(op, in, res, g, b, outp, hout, T, N); };
        s.out = outp; s.out_n = (size_t)T * N;
        return s;
    };
    auto gemm = [&](const char* name, Gemm* g) {
        Step s;
        s.name = name; s.kind = "gemm";
        s.flops = 2.0 * g->M * g->N * g->K;
        s.bytes = 2.0 * ((double)g->M * g->K + (double)g->K * g->N + (double)g->M * g->N);
        s.run = [=](cudaStream_t, cublasHandle_t hb, int) { g->run(hb); };
        s.check = [=]() { return g->check(); };
        s.out = g->C; s.out_n = (size_t)g->M * g->N;
        return s;
    };
    auto perm = [&](const char* name, int mode, const __half* in, __half* o0, __half* o1, __half* o2) {
        Step s;
        s.name = name; s.kind = "permute"; s.padable = true;
        s.bytes = 4.0 * perm_elems(mode, B, S, H, D);
        s.run = [=](cudaStream_t q, cublasHandle_t, int k) { launch_perm(mode, in, o0, o1, o2, B, S, H, D, 0, 0, k, pad, q); };
        s.check = [=]() { return perm_check(mode, in, o0, o1, o2, B, S, H, D, 0, 0); };
        s.out = o0; s.out_n = (size_t)T * d;
        return s;
    };
    st.push_back(rowop("ln1", OP_LAYERNORM, x, nullptr, xn, nullptr, W.g1, W.b1, d));
    st.push_back(gemm("qkv_gemm", gq));
    st.push_back(perm("split_heads", PERM_SPLIT, qkv, Q, K, V));
    {
        Step s;
        s.name = "attention_A9"; s.kind = "attention";
        s.flops = 4.0 * B * H * (double)S * S * D / 2;  // causal: half the score matrix
        s.bytes = 4.0 * Td * 2;
        s.run = [=](cudaStream_t q, cublasHandle_t, int) {
            if (!launch_attention(V_A9_EXP2_SYNC, Q, K, V, O, ws, B * H, S, D, 128, 1, q)) { fprintf(stderr, "A9 launch failed\n"); exit(1); }
        };
        s.check = [=]() {
            double e = 0;
            for (auto bi : {std::pair<int, int>{0, 0}, {B * H - 1, S - 1}, {B * H / 2, S / 3}}) {
                const size_t base = (size_t)bi.first * S * D;
                e = std::max(e, attn_row_check(Q + base + (size_t)bi.second * D, K + base, V + base,
                                               O + base + (size_t)bi.second * D, bi.second + 1, D));
            }
            return e;
        };
        s.out = O; s.out_n = Td;
        st.push_back(s);
    }
    st.push_back(perm("merge_heads", PERM_MERGE, O, ao, nullptr, nullptr));
    st.push_back(gemm("o_gemm", go));
    st.push_back(rowop("add_ln2", OP_ADD_LN, x, y, xn2, h, W.g2, W.b2, d));
    st.push_back(gemm("up_gemm", gu));
    st.push_back(rowop("gelu", OP_GELU, u, nullptr, ug, nullptr, W.g2, W.b2, F));
    st.push_back(gemm("down_gemm", gd));
    st.push_back(rowop("add_out", OP_ADD, h, z, out, nullptr, W.g2, W.b2, d));
    *final_out = out;
    *final_n = Td;
    return st;
}

// ------------------------------------------------------------------ fused prefill (Eval 3)
// row-major C[M][N] = epilogue(A[M][K] W[K][N]) (+ R[M][N] if R): column-major D^T = W^T A^T (+ R^T)
struct LtGemm {
    int M, N, K;
    const __half* A;
    std::vector<__half*> W;
    const __half* R;  // residual (beta = 1) or nullptr
    __half* C;
    bool gelu;
    size_t rot = 0;
    cublasLtHandle_t lt = nullptr;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulAlgo_t algo;
    void* ws = nullptr;
    size_t wsb = 32u << 20;
    static void ck(cublasStatus_t st, const char* what) {
        if (st != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLASLt %s failed (%d)\n", what, (int)st); exit(1); }
    }
    void init() {
        ck(cublasLtCreate(&lt), "create");
        ck(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
        cublasLtEpilogue_t epi = gelu ? CUBLASLT_EPILOGUE_GELU : CUBLASLT_EPILOGUE_DEFAULT;
        ck(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)), "epilogue");
        ck(cublasLtMatrixLayoutCreate(&la, CUDA_R_16F, N, K, N), "layout W");
        ck(cublasLtMatrixLayoutCreate(&lb, CUDA_R_16F, K, M, K), "layout A");
        ck(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, N, M, N), "layout C");
        CUDA_CHECK(cudaMalloc(&ws, wsb));
        cublasLtMatmulPreference_t pref;
        ck(cublasLtMatmulPreferenceCreate(&pref), "pref");
        ck(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb)), "pref ws");
        cublasLtMatmulHeuristicResult_t h;
        int n = 0;
        ck(cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 1, &h, &n), "heuristic");
        if (n < 1) { fprintf(stderr, "cuBLASLt: no algorithm for %dx%dx%d%s\n", M, N, K, gelu ? " +GELU" : ""); exit(1); }
        algo = h.algo;
        cublasLtMatmulPreferenceDestroy(pref);
    }
    void run(cudaStream_t s) {
        const float al = 1.f, be = R ? 1.f : 0.f;
        const __half* w = W[rot++ % W.size()];
        ck(cublasLtMatmul(lt, op, &al, w, la, A, lb, &be, R ? R : C, lc, C, lc, &algo, ws, wsb, s), "matmul");
    }
    double check() const {
        double e = 0;
        std::mt19937 r(5);
        std::vector<__half> a(K), w(K);
        for (int s_ = 0; s_ < 24; s_++) {
            const int i = (s_ == 0) ? 0 : (s_ == 1 ? M - 1 : (int)(r() % M)), j = (s_ == 0) ? 0 : (s_ == 1 ? N - 1 : (int)(r() % N));
            CUDA_CHECK(cudaMemcpy(a.data(), A + (size_t)i * K, K * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy2D(w.data(), 2, W[0] + j, (size_t)N * 2, 2, K, cudaMemcpyDeviceToHost));
            double want = 0;
            for (int k = 0; k < K; k++) want += hf(a[k]) * hf(w[k]);
            if (gelu) want = 0.5 * want * (1 + std::tanh(0.7978845608 * (want + 0.044715 * want * want * want)));
            if (R) { __half rv; CUDA_CHECK(cudaMemcpy(&rv, R + (size_t)i * N + j, 2, cudaMemcpyDeviceToHost)); want += hf(rv); }
            __half got;
            CUDA_CHECK(cudaMemcpy(&got, C + (size_t)i * N + j, 2, cudaMemcpyDeviceToHost));
            e = std::max(e, relerr(hf(got), want));
        }
        return e;
    }
};

// one query row of attention for (b, h) with Q/K/V rows 'sr' halves apart (the QKV GEMM output), O merged
static double attn_row_check_strided(const __half* q, const __half* K, const __half* V, const __half* o, int nk, int D,
                                     int sr) {
    std::vector<__half> Q(D), Kh((size_t)nk * D), Vh((size_t)nk * D), O(D);
    CUDA_CHECK(cudaMemcpy(Q.data(), q, D * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy2D(Kh.data(), D * 2, K, (size_t)sr * 2, D * 2, nk, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy2D(Vh.data(), D * 2, V, (size_t)sr * 2, D * 2, nk, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(O.data(), o, D * 2, cudaMemcpyDeviceToHost));
    std::vector<double> s(nk);
    double m = -1e300;
    for (int j = 0; j < nk; j++) {
        double t = 0;
        for (int d = 0; d < D; d++) t += hf(Q[d]) * hf(Kh[(size_t)j * D + d]);
        s[j] = t / std::sqrt((double)D);
        m = std::max(m, s[j]);
    }
    double z = 0;
    for (auto& t : s) { t = std::exp(t - m); z += t; }
    double e = 0;
    for (int d = 0; d < D; d++) {
        double want = 0;
        for (int j = 0; j < nk; j++) want += s[j] * hf(Vh[(size_t)j * D + d]);
        e = std::max(e, relerr(hf(O[d]), want / z, 2e-2));
    }
    return e;
}

static std::vector<std::unique_ptr<LtGemm>> g_lt;  // kept alive for the whole run
static std::vector<Step> build_prefill_fused(const Args& a, const Weights& W, std::vector<std::unique_ptr<Gemm>>& gemms,
                                             size_t pad, const __half** final_out, size_t* final_n) {
    const int B = a.B, S = a.S, T = B * S, d = a.d, H = a.H, D = d / H, F = a.F;
    const size_t Td = (size_t)T * d;
    __half* x = dalloc(Td, std::sqrt(3.f));
    load_x(x, T, d);
    __half* xn = dalloc(Td);
    __half* qkv = dalloc(3 * Td);
    __half *ao = dalloc(Td), *y = dalloc(Td), *h = dalloc(Td), *xn2 = dalloc(Td);
    __half *ug = dalloc((size_t)T * F), *out = dalloc(Td);
    const int fv = a.fattn;
    if (!variant_supported(fv, B * H, S, D, 128) || (fv != V_A9_EXP2_SYNC && fv < V_A10A_ASYNC_HALF)) {
        fprintf(stderr, "--fattn %d not usable for this shape\n", fv); exit(1);
    }
    auto G = [&](int M, int N, int Kd, const __half* A, const std::vector<__half*>& w, __half* C) {
        gemms.emplace_back(new Gemm{M, N, Kd, A, w, C});
        return gemms.back().get();
    };
    auto L = [&](int M, int N, int Kd, const __half* A, const std::vector<__half*>& w, const __half* R, __half* C, bool gelu) {
        g_lt.emplace_back(new LtGemm{M, N, Kd, A, w, R, C, gelu});
        g_lt.back()->init();
        return g_lt.back().get();
    };
    Gemm* gq = G(T, 3 * d, d, xn, W.qkv, qkv);
    Gemm* go = G(T, d, d, ao, W.o, y);
    LtGemm* gu = L(T, F, d, xn2, W.up, nullptr, ug, true);
    LtGemm* gd = L(T, d, F, ug, W.down, h, out, false);
    std::vector<Step> st;
    auto rowop = [&](const char* name, int op, const __half* in, const __half* res, __half* outp, __half* hout,
                     const __half* g, const __half* b, int N) {
        Step s;
        s.name = name; s.kind = "rowop"; s.padable = true;
        s.bytes = op_bytes_per_elem(op) * T * N;
        s.run = [=](cudaStream_t q, cublasHandle_t, int k) { launch_op(op, in, outp, g, b, T, N, k, pad, q, res, hout); };
        s.check = [=]() { return rowop_check(op, in, res, g, b, outp, hout, T, N); };
        s.out = outp; s.out_n = (size_t)T * N;
        return s;
    };
    auto gemm = [&](const char* name, Gemm* g) {
        Step s;
        s.name = name; s.kind = "gemm";
        s.flops = 2.0 * g->M * g->N * g->K;
        s.bytes = 2.0 * ((double)g->M * g->K + (double)g->K * g->N + (double)g->M * g->N);
        s.run = [=](cudaStream_t, cublasHandle_t hb, int) { g->run(hb); };
        s.check = [=]() { return g->check(); };
        s.out = g->C; s.out_n = (size_t)g->M * g->N;
        return s;
    };
    auto ltgemm = [&](const char* name, LtGemm* g) {
        Step s;
        s.name = name; s.kind = "gemm";
        s.flops = 2.0 * g->M * g->N * g->K;
        s.bytes = 2.0 * ((double)g->M * g->K + (double)g->K * g->N + (double)g->M * g->N * (g->R ? 2 : 1));
        s.run = [=](cudaStream_t q, cublasHandle_t, int) { g->run(q); };
        s.check = [=]() { return g->check(); };
        s.out = g->C; s.out_n = (size_t)g->M * g->N;
        return s;
    };
    st.push_back(rowop("ln1", OP_LAYERNORM, x, nullptr, xn, nullptr, W.g1, W.b1, d));
    st.push_back(gemm("qkv_gemm", gq));
    {
        Step s;
        s.name = std::string("attention_strided_") + variant_name(fv); s.kind = "attention";
        s.flops = 4.0 * B * H * (double)S * S * D / 2;
        s.bytes = 4.0 * Td * 2;
        const AttnLayout Li{(long long)S * 3 * d, D, 3 * d, H}, Lo{(long long)S * d, D, d, H};
        s.run = [=](cudaStream_t q, cublasHandle_t, int) {
            if (!launch_attention_strided(fv, qkv, qkv + d, qkv + 2 * d, ao, B * H, S, D, 1, Li, Lo, q)) {
                fprintf(stderr, "strided attention launch failed\n"); exit(1);
            }
        };
        s.check = [=]() {
            double e = 0;
            for (auto bi : {std::pair<int, int>{0, 0}, {B * H - 1, S - 1}, {B * H / 2, S / 3}}) {
                const int b = bi.first / H, hh = bi.first % H, row = bi.second;
                const __half* base = qkv + (size_t)b * S * 3 * d + (size_t)hh * D;
                e = std::max(e, attn_row_check_strided(base + (size_t)row * 3 * d, base + d, base + 2 * d,
                                                       ao + ((size_t)b * S + row) * d + (size_t)hh * D, row + 1, D, 3 * d));
            }
            return e;
        };
        s.out = ao; s.out_n = Td;
        st.push_back(s);
    }
    st.push_back(gemm("o_gemm", go));
    st.push_back(rowop("add_ln2", OP_ADD_LN, x, y, xn2, h, W.g2, W.b2, d));
    st.push_back(ltgemm("up_gemm_gelu", gu));
    st.push_back(ltgemm("down_gemm_residual", gd));
    *final_out = out;
    *final_n = Td;
    return st;
}

static std::vector<Step> build_decode(const Args& a, const Weights& W, std::vector<std::unique_ptr<Gemm>>& gemms,
                                      size_t pad, int nSM, const __half** final_out, size_t* final_n) {
    const int B = a.dB, L = a.L, d = a.d, H = a.H, D = d / H, F = a.F, T = B;
    const size_t Td = (size_t)T * d;
    const DecShape ds{B, H, H, L, D};
    __half* x = dalloc(Td, std::sqrt(3.f));
    load_x(x, T, d);
    __half* xn = dalloc(Td);
    __half* qkv = dalloc(3 * Td);
    __half* Q = dalloc(Td);
    __half* Kc = dalloc((size_t)B * H * L * D, std::sqrt(3.f));
    __half* Vc = dalloc((size_t)B * H * L * D, std::sqrt(3.f));
    __half *O = dalloc(Td), *y = dalloc(Td), *h = dalloc(Td), *xn2 = dalloc(Td);
    __half *u = dalloc((size_t)T * F), *ug = dalloc((size_t)T * F), *z = dalloc(Td), *out = dalloc(Td);
    void* ws = nullptr;
    const int dvar = a.dvar;
    if (dvar < DV_D3_SPLIT || dvar >= DV_COUNT) { fprintf(stderr, "--dvar must be 3 to 7\n"); exit(1); }
    const size_t wsb = dec_workspace_bytes(dvar, ds, nSM);
    if (wsb) CUDA_CHECK(cudaMalloc(&ws, wsb));
    const bool f8 = dec_fp8(dvar);  // D5 / D7: the attention reads an fp8 copy of the cache, kept up to date by kv_append
    unsigned char *K8 = nullptr, *V8 = nullptr;
    if (f8) {
        const size_t nkv = (size_t)B * H * L * D;
        CUDA_CHECK(cudaMalloc(&K8, nkv));
        CUDA_CHECK(cudaMalloc(&V8, nkv));
        k_to_f8<<<1024, 256>>>(Kc, K8, nkv);
        k_to_f8<<<1024, 256>>>(Vc, V8, nkv);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    auto G = [&](int M, int N, int Kd, const __half* A, const std::vector<__half*>& w, __half* C) {
        gemms.emplace_back(new Gemm{M, N, Kd, A, w, C});
        return gemms.back().get();
    };
    Gemm* gq = G(T, 3 * d, d, xn, W.qkv, qkv);
    Gemm* go = G(T, d, d, O, W.o, y);
    Gemm* gu = G(T, F, d, xn2, W.up, u);
    Gemm* gd = G(T, d, F, ug, W.down, z);
    std::vector<Step> st;
    auto rowop = [&](const char* name, int op, const __half* in, const __half* res, __half* outp, __half* hout,
                     const __half* g, const __half* b, int N) {
        Step s;
        s.name = name; s.kind = "rowop"; s.padable = true;
        s.bytes = op_bytes_per_elem(op) * T * N;
        s.run = [=](cudaStream_t q, cublasHandle_t, int k) { launch_op(op, in, outp, g, b, T, N, k, pad, q, res, hout); };
        s.check = [=]() { return rowop_check(op, in, res, g, b, outp, hout, T, N); };
        s.out = outp; s.out_n = (size_t)T * N;
        return s;
    };
    auto gemm = [&](const char* name, Gemm* g) {
        Step s;
        s.name = name; s.kind = "gemm";
        s.flops = 2.0 * g->M * g->N * g->K;
        s.bytes = 2.0 * ((double)g->M * g->K + (double)g->K * g->N + (double)g->M * g->N);
        s.run = [=](cudaStream_t, cublasHandle_t hb, int) { g->run(hb); };
        s.check = [=]() { return g->check(); };
        s.out = g->C; s.out_n = (size_t)g->M * g->N;
        return s;
    };
    st.push_back(rowop("ln1", OP_LAYERNORM, x, nullptr, xn, nullptr, W.g1, W.b1, d));
    st.push_back(gemm("qkv_gemm", gq));
    {
        Step s;
        s.name = "kv_append"; s.kind = "permute"; s.padable = true;
        s.bytes = 4.0 * perm_elems(PERM_APPEND, B, 1, H, D) + (f8 ? 6.0 * B * H * D : 0);
        s.run = [=](cudaStream_t q, cublasHandle_t, int k) {
            launch_perm(PERM_APPEND, qkv, Q, Kc, Vc, B, 1, H, D, L, L - 1, k, pad, q);
            if (f8) k_append_f8<<<(B * H * D + 255) / 256, 256, 0, q>>>(Kc, Vc, K8, V8, B * H, L, D, L - 1);
        };
        s.check = [=]() { return perm_check(PERM_APPEND, qkv, Q, Kc, Vc, B, 1, H, D, L, L - 1); };
        s.out = Q; s.out_n = Td;
        st.push_back(s);
    }
    {
        Step s;
        s.name = dvar == DV_D4_GQA ? "attention_D4" : std::string("attention_") + dec_name(dvar); s.kind = "attention"; s.padable = true;
        s.flops = 4.0 * B * H * (double)L * D;
        s.bytes = 2.0 * B * H * (double)L * D * (f8 ? 1 : 2);
        s.run = [=](cudaStream_t q, cublasHandle_t, int k) {
            if (!dec_launch(dvar, Q, Kc, Vc, O, ws, ds, nSM, k, pad, q, K8, V8)) { fprintf(stderr, "decode attention launch failed\n"); exit(1); }
        };
        s.check = [=]() {
            double e = 0;
            for (int bh : {0, B * H - 1, B * H / 2 + 5}) {
                const size_t kv = (size_t)bh * L * D;
                e = std::max(e, f8 ? attn_row_check_f8(Q + (size_t)bh * D, K8 + kv, V8 + kv, O + (size_t)bh * D, L, D)
                                   : attn_row_check(Q + (size_t)bh * D, Kc + kv, Vc + kv, O + (size_t)bh * D, L, D));
            }
            return e;
        };
        s.out = O; s.out_n = Td;
        st.push_back(s);
    }
    st.push_back(gemm("o_gemm", go));
    st.push_back(rowop("add_ln2", OP_ADD_LN, x, y, xn2, h, W.g2, W.b2, d));
    st.push_back(gemm("up_gemm", gu));
    st.push_back(rowop("gelu", OP_GELU, u, nullptr, ug, nullptr, W.g2, W.b2, F));
    st.push_back(gemm("down_gemm", gd));
    st.push_back(rowop("add_out", OP_ADD, h, z, out, nullptr, W.g2, W.b2, d));
    *final_out = out;
    *final_n = Td;
    return st;
}

// ------------------------------------------------------------------ measurement
// ------------------------------------------------------------------ the other co-location pair (--pair 1)
// "prefill" side: causal attention alone, B*H heads x S x D (the layer's attention), rung --fattn
static std::vector<Step> build_pair_attn(const Args& a, const __half** final_out, size_t* final_n) {
    const int B = a.B, S = a.S, H = a.H, D = a.d / a.H, BH = B * H, fv = a.fattn;
    const size_t n = (size_t)BH * S * D;
    if (!variant_supported(fv, BH, S, D, 128) || (fv != V_A9_EXP2_SYNC && fv < V_A10A_ASYNC_HALF)) {
        fprintf(stderr, "--fattn %d not usable for this shape\n", fv); exit(1);
    }
    __half *Q = dalloc(n, 1.f), *K = dalloc(n, 1.f), *V = dalloc(n, 1.f), *O = dalloc(n);
    const AttnLayout Lc{(long long)H * S * D, (long long)S * D, D, H};
    Step s;
    s.name = std::string("attention_") + variant_name(fv); s.kind = "attention";
    s.flops = 4.0 * BH * (double)S * S * D / 2;
    s.bytes = 4.0 * n * 2;
    s.run = [=](cudaStream_t q, cublasHandle_t, int) {
        if (!launch_attention_strided(fv, Q, K, V, O, BH, S, D, 1, Lc, Lc, q)) { fprintf(stderr, "attention launch failed\n"); exit(1); }
    };
    s.check = [=]() {
        double e = 0;
        for (auto bi : {std::pair<int, int>{0, 0}, {BH - 1, S - 1}, {BH / 2, S / 3}}) {
            const size_t base = (size_t)bi.first * S * D;
            e = std::max(e, attn_row_check_strided(Q + base + (size_t)bi.second * D, K + base, V + base,
                                                   O + base + (size_t)bi.second * D, bi.second + 1, D, D));
        }
        return e;
    };
    s.out = O; s.out_n = n;
    *final_out = O;
    *final_n = n;
    return {s};
}
// "decode" side: softmax over pm rows of pn (fp16 in/out, the S8 algorithm), memory-bound
static std::vector<Step> build_pair_softmax(const Args& a, size_t pad, const __half* g, const __half* b,
                                            const __half** final_out, size_t* final_n) {
    const int M = a.pm, N = a.pn;
    __half *x = dalloc((size_t)M * N, 4.f), *y = dalloc((size_t)M * N);
    Step s;
    s.name = "softmax"; s.kind = "rowop"; s.padable = true;
    s.bytes = op_bytes_per_elem(OP_SOFTMAX) * M * N;
    s.run = [=](cudaStream_t q, cublasHandle_t, int k) { launch_op(OP_SOFTMAX, x, y, g, b, M, N, k, pad, q, nullptr, nullptr); };
    s.check = [=]() { return rowop_check(OP_SOFTMAX, x, nullptr, g, b, y, nullptr, M, N); };
    s.out = y; s.out_n = (size_t)M * N;
    *final_out = y;
    *final_n = (size_t)M * N;
    return {s};
}

struct Stat {
    std::vector<double> t_us, e_mJ, mhz;
    unsigned long long thr = 0;
};

// one energy window: launch(reps times), then sync; clocks sampled from a side thread meanwhile
template <class Lf, class Sf>
static void window(Lf launch, Sf sync, int reps, EnergyMeter& em, bool have_em, Stat& s) {
    std::atomic<bool> on{true};
    std::vector<double> mh;
    unsigned long long thr = 0;
    std::thread smp([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        while (on) {
            if (have_em) { mh.push_back(em.sm_mhz()); thr |= em.throttle_mask(); }
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }
    });
    if (have_em) em.begin();
    const double t0 = now_s();
    for (int r = 0; r < reps; r++) launch();
    sync();
    const double t1 = now_s();
    const double e = have_em ? em.end_mJ() : NAN;
    on = false;
    smp.join();
    s.t_us.push_back((t1 - t0) * 1e6 / reps);
    s.e_mJ.push_back(e / reps);
    s.mhz.push_back(mh.empty() ? NAN : mean(mh));
    s.thr |= thr;
}

struct KCfg {
    int step, mech, k;
    Exec* ex;
    Stat st;
    double t1_us = 0, err = 0;
    bool pass = true;
};

struct BCfg {
    std::string name, plan;
    std::vector<Exec*> ex;
    std::vector<int> padk;
    Stat st;
    double t1_us = 0, err = 0;
    bool pass = true;
};

static double cmp_out(const std::vector<__half>& ref, const __half* dev) {
    auto got = d2h(dev, ref.size());
    double e = 0;
    for (size_t i = 0; i < ref.size(); i++) e = std::max(e, relerr(hf(got[i]), hf(ref[i]), 5e-2));
    return e;
}

static bool file_has_data(const std::string& p) {
    FILE* t = fopen(p.c_str(), "r");
    bool r = false;
    if (t) { fseek(t, 0, SEEK_END); r = ftell(t) > 0; fclose(t); }
    return r;
}

// weights shared by both phases (each GEMM weight copied so the rotating set is >= 256 MB); --weights: real ones
static void make_weights(const Args& a, Weights& W) {
    const int d = a.d, F = a.F;
    W.qkv = weight_copies(d, 3 * d, 101);
    W.o = weight_copies(d, d, 102);
    W.up = weight_copies(d, F, 103);
    W.down = weight_copies(F, d, 104);
    W.g1 = dalloc(d, 0.1f, 1.f); W.b1 = dalloc(d, 0.1f);
    W.g2 = dalloc(d > F ? d : F, 0.1f, 1.f); W.b2 = dalloc(d > F ? d : F, 0.1f);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!a.weights.empty()) {  // real Llama-2-7B layer 0 (see tools/get_llama_layer.py)
        bool bf16 = false;
        if (FILE* m = fopen((a.weights + "/meta.txt").c_str(), "r")) {
            char buf[256] = {0};
            while (fgets(buf, sizeof buf, m)) if (!strncmp(buf, "dtype BF16", 10)) bf16 = true;
            fclose(m);
        }
        // raw checkpoint tensors are [out][in]; ours are W[in][out] (C = A W). nparts files fill one W side by side.
        auto put = [&](std::vector<const char*> files, int K, int N, const std::vector<__half*>& dst) {
            const int NT = N * (int)files.size();
            std::vector<__half> w((size_t)K * NT), t;
            for (size_t p = 0; p < files.size(); p++) {
                if (!read_f16(a.weights + "/" + files[p], (size_t)N * K, t)) exit(1);
                for (int o = 0; o < N; o++)
                    for (int i = 0; i < K; i++) w[(size_t)i * NT + p * N + o] = to_h(t[(size_t)o * K + i], bf16);
            }
            for (auto* q : dst) CUDA_CHECK(cudaMemcpy(q, w.data(), w.size() * 2, cudaMemcpyHostToDevice));
        };
        put({"q.bin", "k.bin", "v.bin"}, d, d, W.qkv);
        put({"o.bin"}, d, d, W.o);
        put({"up.bin"}, d, F, W.up);
        put({"down.bin"}, F, d, W.down);
        put({"ln1.bin"}, 1, d, {W.g1});
        put({"ln2.bin"}, 1, d, {W.g2});
        CUDA_CHECK(cudaMemset(W.b1, 0, d * 2));
        CUDA_CHECK(cudaMemset(W.b2, 0, (size_t)(d > F ? d : F) * 2));
        std::vector<__half> e;
        if (!read_f16(a.weights + "/emb.bin", 0, e) || e.size() % d) { fprintf(stderr, "bad emb.bin\n"); exit(1); }
        const size_t R = e.size() / d;
        std::vector<size_t> ord(R);
        for (size_t i = 0; i < R; i++) ord[i] = i;
        std::shuffle(ord.begin(), ord.end(), std::mt19937(7));  // token order: fixed random permutation
        g_x.resize(e.size());
        double ss = 0;
        for (size_t r = 0; r < R; r++)
            for (int j = 0; j < d; j++) { g_x[r * d + j] = to_h(e[ord[r] * d + j], bf16); ss += hf(g_x[r * d + j]) * hf(g_x[r * d + j]); }
        printf("weights: real Llama-2-7B layer 0 from %s (%s), %zu real token embeddings as input (rms %.4f)\n",
               a.weights.c_str(), bf16 ? "bf16 -> fp16" : "fp16", R, std::sqrt(ss / g_x.size()));
    }

}

int main(int argc, char** argv) {
    Args a = parse(argc, argv);
    setvbuf(stdout, nullptr, _IOLBF, 0);  // line by line even into a pipe (tee), so a crash doesn't eat the log
    CUDA_CHECK(cudaSetDevice(a.device));
    CUDA_CHECK(cudaFree(0));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, a.device));
    const int nSM = prop.multiProcessorCount;
    char bus[64];
    CUDA_CHECK(cudaDeviceGetPCIBusId(bus, sizeof(bus), a.device));
    int drv = 0;
    cudaDriverGetVersion(&drv);
    printf("GPU: %s (sm_%d%d), %d SMs, driver CUDA %d.%d, lock tag %d MHz\n", prop.name, prop.major, prop.minor, nSM,
           drv / 1000, (drv % 1000) / 10, a.lock);

    // ---- executors
    g_drv.load();
    Exec prim;
    make_primary(prim, nSM);
    unsigned* dmask;
    CUDA_CHECK(cudaMalloc(&dmask, 32 * sizeof(unsigned)));
    const int prim_used = count_sms_used(prim, dmask);
    printf("native: probe kernel used %d of %d SMs\n", prim_used, nSM);
    const auto mechs = split(a.mechs);
    const bool want_gctx = std::find(mechs.begin(), mechs.end(), "gctx") != mechs.end();
    const bool want_pad = std::find(mechs.begin(), mechs.end(), "pad") != mechs.end();
    std::vector<int> ks;
    for (auto& s : split(a.ks)) { int k = atoi(s.c_str()); if (k > 0 && k < nSM) ks.push_back(k); }
    std::map<int, std::unique_ptr<Exec>> green;
    bool gctx_ok = want_gctx && g_drv.green;
    if (want_gctx && !g_drv.green) printf("green contexts: driver API not available -> gctx settings skipped\n");
    for (int k : ks) {
        if (!gctx_ok) break;
        std::unique_ptr<Exec> e(new Exec);
        if (!make_green(*e, a.device, k, prim)) { gctx_ok = false; break; }
        const int used = count_sms_used(*e, dmask);
        printf("green context k=%d: driver gave %d SMs, probe kernel used %d\n", k, e->k_actual, used);
        if (used > e->k_actual || used < e->k_actual / 2) {
            printf("  -> the green context does not confine work to its SMs; gctx settings skipped\n");
            gctx_ok = false;
            break;
        }
        green[k] = std::move(e);
    }
    use(prim);

    // pad that allows one 1024-thread block per SM (rowops, permutes) and one 512-thread D4 block per SM
    const size_t pad = std::min((size_t)prop.sharedMemPerBlockOptin, prop.sharedMemPerMultiprocessor / 2 + 2048);
    auto optin = [&](auto k) { CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)pad)); };
    optin(k_row<OP_LAYERNORM>); optin(k_row<OP_ADD>); optin(k_row<OP_ADD_LN>); optin(k_row<OP_GELU>);
    optin(k_perm<PERM_SPLIT>); optin(k_perm<PERM_MERGE>); optin(k_perm<PERM_APPEND>);

    // ---- weights shared by both phases (each GEMM weight copied so the rotating set is >= 256 MB)
    const int d = a.d, F = a.F;
    if (d % a.H || (d / a.H != 64 && d / a.H != 128) || d % 8 || F % 2) { fprintf(stderr, "bad model dims\n"); return 1; }
    Weights W;
    make_weights(a, W);

    EnergyMeter em;
    double idle_W = NAN;
    const bool have_em = !a.profile && em.init(bus);  // ncu replays kernels: no energy in profile mode
    if (!have_em) {
        if (!a.profile) fprintf(stderr, "WARNING: NVML unavailable -> time only\n");
    } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        em.begin();
        std::this_thread::sleep_for(std::chrono::milliseconds((int)(a.idle * 1000)));
        idle_W = em.end_mJ() / (a.idle * 1000.0);
        printf("energy: %s, idle %.1f W\n", em.method.c_str(), idle_W);
    }
    const bool new_k = !file_has_data(a.out), new_b = !file_has_data(a.bout);
    FILE* man = nullptr;
    if (a.profile) {
        man = fopen(a.manifest.c_str(), "w");
        if (!man) { fprintf(stderr, "cannot open %s\n", a.manifest.c_str()); return 1; }
        fputs("phase,idx,step,kind,flops,bytes\n", man);
    }
    FILE* kcsv = a.profile ? nullptr : fopen(a.out.c_str(), "a");
    FILE* bcsv = a.profile ? nullptr : fopen(a.bout.c_str(), "a");
    if (!a.profile && (!kcsv || !bcsv)) { fprintf(stderr, "cannot open output files\n"); return 1; }
    if (new_k && kcsv)
        fputs("gpu,sms_total,phase,idx,step,kind,mech,k,k_actual,lock_mhz,trials,time_us,time_us_std,energy_mJ,energy_mJ_std,"
              "energy_net_mJ,power_W,idle_W,sm_mhz,throttle_mask,flops,bytes,time_vs_native,energy_vs_native,max_rel_err,pass\n", kcsv);
    if (new_b && bcsv)
        fputs("gpu,sms_total,phase,config,lock_mhz,trials,time_us,time_us_std,energy_mJ,energy_mJ_std,energy_net_mJ,power_W,"
              "idle_W,sm_mhz,throttle_mask,time_vs_native,energy_vs_native,max_rel_err,pass,plan\n", bcsv);

    std::mt19937 shuf(99);
    std::vector<double> tols;
    for (auto& s : split(a.tols)) tols.push_back(atof(s.c_str()));

    for (const auto& phase : split(a.phases)) {
        std::vector<std::unique_ptr<Gemm>> gemms;
        const __half* fout = nullptr;
        size_t fn = 0;
        std::vector<Step> steps;
        g_seed = 1000;  // prefill and prefill_fused start from identical inputs (weights are shared)
        if (phase == "prefill") steps = build_prefill(a, W, gemms, pad, &fout, &fn);
        else if (phase == "prefill_fused") steps = build_prefill_fused(a, W, gemms, pad, &fout, &fn);
        else if (phase == "decode") steps = build_decode(a, W, gemms, pad, nSM, &fout, &fn);
        else { fprintf(stderr, "bad phase %s\n", phase.c_str()); return 1; }
        CUDA_CHECK(cudaDeviceSynchronize());
        const int n = (int)steps.size();
        printf("\n===== %s: %d kernels =====\n", phase.c_str(), n);

        // ---- native chain + CPU checks, and each step's native output kept for comparisons
        std::vector<std::vector<__half>> ref(n);
        bool chain_ok = true;
        for (int i = 0; i < n; i++) {
            steps[i].run(prim.st, prim.blas, 0);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(prim.st));
            const double e = a.check ? steps[i].check() : 0;
            const double tol = steps[i].kind == "attention" ? 3e-2 : 1e-2;
            printf("  check %-14s max_rel=%.2e %s\n", steps[i].name.c_str(), e, e < tol ? "PASS" : "FAIL");
            chain_ok &= e < tol;
            ref[i] = d2h(steps[i].out, std::min<size_t>(steps[i].out_n, 1 << 20));
        }
        const auto ref_final = d2h(fout, std::min<size_t>(fn, 1 << 20));
        static std::vector<__half> prefill_final;
        if (phase == "prefill") prefill_final = ref_final;
        if (phase == "prefill_fused" && !prefill_final.empty()) {
            double e = 0;
            for (size_t i = 0; i < ref_final.size(); i++) e = std::max(e, relerr(hf(ref_final[i]), hf(prefill_final[i]), 5e-2));
            printf("  fused layer output vs unfused layer output: max_rel=%.2e %s\n", e, e < 5e-2 ? "PASS" : "FAIL");
        }
        if (!chain_ok) printf("  WARNING: a native check failed; results are still recorded with pass=0\n");

        // ---- profile mode: every step once more, native, after the chain above warmed it up, inside one
        // profiler range and each behind a marker kernel. one manifest row per step
        if (a.profile) {
            CUDA_CHECK(cudaProfilerStart());
            for (int i = 0; i < n; i++) {
                layer_marker<<<1, 32, 0, prim.st>>>();
                steps[i].run(prim.st, prim.blas, 0);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaStreamSynchronize(prim.st));
                fprintf(man, "%s,%d,%s,%s,%.6g,%.6g\n", phase.c_str(), i, steps[i].name.c_str(),
                        steps[i].kind.c_str(), steps[i].flops, steps[i].bytes);
            }
            CUDA_CHECK(cudaProfilerStop());
            fflush(man);
            continue;
        }

        // ---- part 1: per-kernel settings
        std::vector<KCfg> cf;
        for (int i = 0; i < n; i++) {
            cf.push_back(KCfg{i, M_NATIVE, 0, &prim});
            if (gctx_ok) for (int k : ks) cf.push_back(KCfg{i, M_GCTX, k, green[k].get()});
            if (want_pad && steps[i].padable) for (int k : ks) cf.push_back(KCfg{i, M_PAD, k, &prim});
        }
        auto krun = [&](KCfg& c) {
            use(*c.ex);
            steps[c.step].run(c.ex->st, c.ex->blas, c.mech == M_PAD ? c.k : 0);
        };
        auto ksync = [&](KCfg& c) { CUDA_CHECK(cudaStreamSynchronize(c.ex->st)); };
        for (auto& c : cf) {
            krun(c);
            CUDA_CHECK(cudaGetLastError());
            ksync(c);
            use(prim);
            c.err = cmp_out(ref[c.step], steps[c.step].out);
            c.pass = c.err < 2e-2;
            for (int w = 0; w < 3; w++) krun(c);
            ksync(c);
            const double t0 = now_s();
            for (int w = 0; w < 10; w++) krun(c);
            ksync(c);
            c.t1_us = (now_s() - t0) * 1e5;
            use(prim);
        }
        double tw0 = now_s();
        while (now_s() - tw0 < a.warmup) for (auto& c : cf) { krun(c); ksync(c); }
        use(prim);
        std::vector<int> order(cf.size());
        for (size_t i = 0; i < order.size(); i++) order[i] = (int)i;
        for (int t = 0; t < a.trials; t++) {
            std::shuffle(order.begin(), order.end(), shuf);
            for (int idx : order) {
                KCfg& c = cf[idx];
                const int reps = std::max(3, (int)(a.window * 1e6 / c.t1_us));
                std::this_thread::sleep_for(std::chrono::milliseconds((int)(a.cooldown * 1000)));
                window([&] { krun(c); }, [&] { ksync(c); }, reps, em, have_em, c.st);
            }
            use(prim);
            printf("  per-kernel trial %d/%d done\n", t + 1, a.trials);
        }
        auto knative = [&](int step) -> KCfg& { for (auto& c : cf) if (c.step == step && c.mech == M_NATIVE) return c; return cf[0]; };
        printf("\n  %-14s %-6s %4s %10s %10s %8s %6s %8s %8s\n", "kernel", "mech", "k", "time_us", "mJ", "W", "MHz", "t/nat", "E/nat");
        for (auto& c : cf) {
            const Step& s = steps[c.step];
            KCfg& nat = knative(c.step);
            const double tu = mean(c.st.t_us), e = mean(c.st.e_mJ), net = e - idle_W * tu * 1e-3;
            const double tr = tu / mean(nat.st.t_us), er = e / mean(nat.st.e_mJ);
            const int kact = c.mech == M_NATIVE ? nSM : (c.mech == M_GCTX ? c.ex->k_actual : c.k);
            printf("  %-14s %-6s %4d %10.1f %10.3f %8.1f %6.0f %8.3f %8.3f%s\n", s.name.c_str(), mech_name(c.mech), kact, tu, e,
                   e / tu * 1e3, mean(c.st.mhz), tr, er, c.pass ? "" : "  MISMATCH");
            fprintf(kcsv, "\"%s\",%d,%s,%d,%s,%s,%s,%d,%d,%d,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.0f,%llu,%.6g,%.6g,%.6g,%.6g,%.3g,%d\n",
                    prop.name, nSM, phase.c_str(), c.step, s.name.c_str(), s.kind.c_str(), mech_name(c.mech),
                    c.mech == M_NATIVE ? 0 : c.k, kact, a.lock, a.trials, tu, stdev(c.st.t_us), e, stdev(c.st.e_mJ), net,
                    e / tu * 1e3, idle_W, mean(c.st.mhz), c.st.thr, s.flops, s.bytes, tr, er, c.err, (int)c.pass);
        }
        fflush(kcsv);
        if (!a.block_sweep) continue;

        // ---- part 2: whole layer
        std::vector<BCfg> bc;
        auto plan_str = [&](const BCfg& b) {
            std::string p;
            for (int i = 0; i < n; i++) {
                std::string m = b.padk[i] ? "pad" + std::to_string(b.padk[i]) : (b.ex[i]->green ? b.ex[i]->name : "native");
                p += (i ? " " : "") + steps[i].name + "=" + m;
            }
            return p;
        };
        {
            BCfg b; b.name = "native";
            for (int i = 0; i < n; i++) { b.ex.push_back(&prim); b.padk.push_back(0); }
            bc.push_back(b);
        }
        if (gctx_ok)
            for (int k : ks) {
                BCfg b; b.name = "uniform_" + std::to_string(green[k]->k_actual);
                for (int i = 0; i < n; i++) { b.ex.push_back(green[k].get()); b.padk.push_back(0); }
                bc.push_back(b);
            }
        for (double tol : tols) {
            BCfg b;
            char nm[32];
            snprintf(nm, sizeof(nm), "best_tol%.2f", tol);
            b.name = nm;
            for (int i = 0; i < n; i++) {
                KCfg* best = &knative(i);
                const double tn = mean(best->st.t_us);
                for (auto& c : cf)
                    if (c.step == i && c.pass && mean(c.st.t_us) <= tol * tn && mean(c.st.e_mJ) < mean(best->st.e_mJ)) best = &c;
                b.ex.push_back(best->ex);
                b.padk.push_back(best->mech == M_PAD ? best->k : 0);
            }
            bc.push_back(b);
        }
        for (auto& b : bc) b.plan = plan_str(b);

        auto brun = [&](BCfg& b, Exec*& last) {
            for (int i = 0; i < n; i++) {
                Exec* e = b.ex[i];
                use(*e);
                if (last && last != e) CUDA_CHECK(cudaStreamWaitEvent(e->st, last->ev, 0));
                steps[i].run(e->st, e->blas, b.padk[i]);
                if (b.ex[(i + 1) % n] != e) CUDA_CHECK(cudaEventRecord(e->ev, e->st));
                last = e;
            }
        };
        auto bsync = [&](Exec*& last) {
            if (last) { use(*last); CUDA_CHECK(cudaStreamSynchronize(last->st)); }
            for (auto& g : green) { use(*g.second); CUDA_CHECK(cudaStreamSynchronize(g.second->st)); }
            use(prim);
            CUDA_CHECK(cudaStreamSynchronize(prim.st));
            last = nullptr;
        };
        for (auto& b : bc) {
            Exec* last = nullptr;
            CUDA_CHECK(cudaMemset((void*)fout, 0, fn * 2));
            brun(b, last);
            bsync(last);
            CUDA_CHECK(cudaGetLastError());
            b.err = cmp_out(ref_final, fout);
            b.pass = b.err < 2e-2;
            for (int w = 0; w < 2; w++) brun(b, last);
            bsync(last);
            const double t0 = now_s();
            for (int w = 0; w < 5; w++) brun(b, last);
            bsync(last);
            b.t1_us = (now_s() - t0) * 1e6 / 5;
        }
        tw0 = now_s();
        while (now_s() - tw0 < a.warmup) for (auto& b : bc) { Exec* last = nullptr; brun(b, last); bsync(last); }
        std::vector<int> bo(bc.size());
        for (size_t i = 0; i < bo.size(); i++) bo[i] = (int)i;
        for (int t = 0; t < a.trials; t++) {
            std::shuffle(bo.begin(), bo.end(), shuf);
            for (int idx : bo) {
                BCfg& b = bc[idx];
                Exec* last = nullptr;
                const int reps = std::max(3, (int)(a.bwindow * 1e6 / b.t1_us));
                std::this_thread::sleep_for(std::chrono::milliseconds((int)(a.cooldown * 1000)));
                window([&] { brun(b, last); }, [&] { bsync(last); }, reps, em, have_em, b.st);
            }
            printf("  layer trial %d/%d done\n", t + 1, a.trials);
        }
        const double tn = mean(bc[0].st.t_us), en = mean(bc[0].st.e_mJ);
        printf("\n  %-16s %10s %10s %8s %6s %8s %8s\n", "layer config", "time_us", "mJ", "W", "MHz", "t/nat", "E/nat");
        for (auto& b : bc) {
            const double tu = mean(b.st.t_us), e = mean(b.st.e_mJ), net = e - idle_W * tu * 1e-3;
            printf("  %-16s %10.1f %10.3f %8.1f %6.0f %8.3f %8.3f%s\n", b.name.c_str(), tu, e, e / tu * 1e3,
                   mean(b.st.mhz), tu / tn, e / en, b.pass ? "" : "  MISMATCH");
            if (b.name.rfind("best", 0) == 0) printf("      plan: %s\n", b.plan.c_str());
            fprintf(bcsv, "\"%s\",%d,%s,%s,%d,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.0f,%llu,%.6g,%.6g,%.3g,%d,\"%s\"\n",
                    prop.name, nSM, phase.c_str(), b.name.c_str(), a.lock, a.trials, tu, stdev(b.st.t_us), e,
                    stdev(b.st.e_mJ), net, e / tu * 1e3, idle_W, mean(b.st.mhz), b.st.thr, tu / tn, e / en, b.err,
                    (int)b.pass, b.plan.c_str());
        }
        fflush(bcsv);
    }

    // ---- part 3: prefill and decode running AT THE SAME TIME (co-location), each on its own SMs
    // Time-based: for cwindow seconds a prefill thread runs prefill layers back to back on its executor
    // while a decode thread runs decode layers (dbatch per sync) on its own; count the layers each
    // finished. Compared with doing the same work one phase after the other on all SMs ("serial",
    // from the prefill_alone / decode_alone rows of the same clock).
    if (a.coloc) {
        std::vector<std::unique_ptr<Gemm>> gp, gdc;
        const __half *fo_p = nullptr, *fo_d = nullptr;
        size_t fn_p = 0, fn_d = 0;
        auto P = a.pair ? build_pair_attn(a, &fo_p, &fn_p) : build_prefill(a, W, gp, pad, &fo_p, &fn_p);
        auto Dd = a.pair ? build_pair_softmax(a, pad, W.g2, W.b2, &fo_d, &fn_d) : build_decode(a, W, gdc, pad, nSM, &fo_d, &fn_d);
        if (a.pair) {  // CPU checks of the two sides once (the layer phases are checked in part 1)
            for (auto& st : P) { st.run(prim.st, prim.blas, 0); }
            for (auto& st : Dd) { st.run(prim.st, prim.blas, 0); }
            CUDA_CHECK(cudaStreamSynchronize(prim.st));
            printf("pair: %s max rel err %.2e, %s max rel err %.2e\n", P[0].name.c_str(), P[0].check(), Dd[0].name.c_str(), Dd[0].check());
        }
        // output labels: in pair mode the two sides are attention and softmax
        auto lab = [&](std::string n) {
            if (!a.pair) return n;
            for (auto r : {std::make_pair(std::string("prefill"), std::string("attn")), std::make_pair(std::string("decode"), std::string("softmax"))})
                for (size_t q = n.find(r.first); q != std::string::npos; q = n.find(r.first)) n.replace(q, r.first.size(), r.second);
            return n;
        };
        CUDA_CHECK(cudaDeviceSynchronize());
        auto layer = [](std::vector<Step>& st, Exec* e) { for (auto& s : st) s.run(e->st, e->blas, 0); };
        layer(P, &prim);
        layer(Dd, &prim);
        CUDA_CHECK(cudaStreamSynchronize(prim.st));
        const auto ref_p = d2h(fo_p, std::min<size_t>(fn_p, 1 << 20)), ref_d = d2h(fo_d, std::min<size_t>(fn_d, 1 << 20));
        Exec prim2;
        make_primary(prim2, nSM);
        struct Part { std::unique_ptr<Exec> dex, pex; };
        std::vector<Part> parts;
        for (auto& sk : split(a.splits)) {
            const int kd = atoi(sk.c_str());
            if (kd <= 0 || kd >= nSM) continue;
            Part p;
            p.dex.reset(new Exec);
            p.pex.reset(new Exec);
            if (!make_green_pair(*p.dex, *p.pex, a.device, kd, prim)) { printf("split %d: green context pair failed\n", kd); use(prim); continue; }
            unsigned md[32], mp[32];
            const int ud = count_sms_used(*p.dex, dmask, md), up = count_sms_used(*p.pex, dmask, mp);
            use(prim);
            int overlap = 0;
            for (int i = 0; i < 32; i++) overlap += __builtin_popcount(md[i] & mp[i]);
            printf("split: decode on %d SMs (probe used %d), prefill on %d SMs (probe used %d), shared SMs %d\n",
                   p.dex->k_actual, ud, p.pex->k_actual, up, overlap);
            if (ud > p.dex->k_actual || up > p.pex->k_actual || overlap) { printf("  not confined/disjoint -> skipped\n"); continue; }
            parts.push_back(std::move(p));
        }
        struct CCfg {
            std::string name;
            Exec *pe, *de;
            int kp, kd;
            std::vector<double> T, E, mhz, np, nd;
            unsigned long long thr = 0;
            double err = 0;
        };
        std::vector<CCfg> cc;
        cc.push_back(CCfg{"prefill_alone", &prim, nullptr, nSM, 0});
        cc.push_back(CCfg{"decode_alone", nullptr, &prim, 0, nSM});
        if (a.coloc == 1) cc.push_back(CCfg{"both_shared", &prim, &prim2, nSM, nSM});
        if (a.coloc == 1) for (auto& p : parts) {
            const int kp = p.pex->k_actual, kd = p.dex->k_actual;
            cc.push_back(CCfg{"split_d" + std::to_string(kd), p.pex.get(), p.dex.get(), kp, kd});
            cc.push_back(CCfg{"prefill_on" + std::to_string(kp), p.pex.get(), nullptr, kp, 0});
            cc.push_back(CCfg{"decode_on" + std::to_string(kd), nullptr, p.dex.get(), 0, kd});
        }
        auto run_cfg = [&](CCfg& c, double win, bool record) {
            std::atomic<bool> on{true};
            std::vector<double> mh;
            unsigned long long thr = 0;
            std::thread smp([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                while (on) {
                    if (have_em) { mh.push_back(em.sm_mhz()); thr |= em.throttle_mask(); }
                    std::this_thread::sleep_for(std::chrono::milliseconds(40));
                }
            });
            long long np = 0, nd = 0;
            if (have_em) em.begin();
            const double t0 = now_s(), stop = t0 + win;
            std::thread thp, thd;
            if (c.pe) thp = std::thread([&] {
                use(*c.pe);
                do { layer(P, c.pe); CUDA_CHECK(cudaStreamSynchronize(c.pe->st)); np++; } while (now_s() < stop);
            });
            if (c.de) thd = std::thread([&] {
                use(*c.de);
                do {
                    for (int i = 0; i < a.dbatch; i++) layer(Dd, c.de);
                    CUDA_CHECK(cudaStreamSynchronize(c.de->st));
                    nd += a.dbatch;
                } while (now_s() < stop);
            });
            if (thp.joinable()) thp.join();
            if (thd.joinable()) thd.join();
            const double t1 = now_s(), e = have_em ? em.end_mJ() : NAN;
            on = false;
            smp.join();
            if (!record) return;
            c.T.push_back(t1 - t0);
            c.E.push_back(e * 1e-3);
            c.mhz.push_back(mh.empty() ? NAN : mean(mh));
            c.np.push_back((double)np);
            c.nd.push_back((double)nd);
            c.thr |= thr;
            double er = 0;
            if (c.pe) er = std::max(er, cmp_out(ref_p, fo_p));
            if (c.de) er = std::max(er, cmp_out(ref_d, fo_d));
            c.err = std::max(c.err, er);
        };
        printf("\n===== co-location: %zu settings, %.1f s windows =====\n", cc.size(), a.cwindow);
        for (auto& c : cc) run_cfg(c, 0.4, false);  // warm every executor
        std::vector<int> co(cc.size());
        for (size_t i = 0; i < co.size(); i++) co[i] = (int)i;
        for (int t = 0; t < a.trials; t++) {
            std::shuffle(co.begin(), co.end(), shuf);
            for (int idx : co) {
                std::this_thread::sleep_for(std::chrono::milliseconds((int)(a.cooldown * 1000)));
                run_cfg(cc[idx], a.cwindow, true);
            }
            printf("  co-location trial %d/%d done\n", t + 1, a.trials);
        }
        // per-layer cost of each phase alone on all SMs -> serial cost of any (np, nd) mix
        auto per = [](const CCfg& c, bool pre) {
            const double n = mean(pre ? c.np : c.nd);
            return std::make_pair(mean(c.E) / n, mean(c.T) / n);
        };
        const auto Pp = per(cc[0], true), Pd = per(cc[1], false);
        printf("  alone on all SMs: prefill %.1f mJ / %.2f ms per layer, decode %.2f mJ / %.3f ms per layer\n",
               Pp.first * 1e3, Pp.second * 1e3, Pd.first * 1e3, Pd.second * 1e3);
        const bool new_c = !file_has_data(a.cout);
        FILE* ccsv = fopen(a.cout.c_str(), "a");
        if (!ccsv) { fprintf(stderr, "cannot open %s\n", a.cout.c_str()); return 1; }
        if (new_c)
            fputs("gpu,sms_total,config,lock_mhz,kp,kd,trials,time_s,energy_J,energy_J_std,power_W,idle_W,sm_mhz,throttle_mask,"
                  "prefill_layers,decode_layers,prefill_per_s,decode_per_s,E_serial_J,T_serial_s,energy_vs_serial,"
                  "time_vs_serial,max_rel_err,pass\n", ccsv);
        printf("\n  %-16s %4s %4s %7s %8s %7s %6s %9s %9s %8s %8s\n", "setting", "kp", "kd", "time_s", "J", "W", "MHz",
               "prefill/s", "decode/s", "E/ser", "t/ser");
        for (auto& c : cc) {
            const double T = mean(c.T), E = mean(c.E), np = mean(c.np), nd = mean(c.nd);
            const double Es = np * Pp.first + nd * Pd.first, Ts = np * Pp.second + nd * Pd.second;
            const bool pass = c.err < 2e-2;
            printf("  %-16s %4d %4d %7.2f %8.2f %7.1f %6.0f %9.1f %9.1f %8.3f %8.3f%s\n", lab(c.name).c_str(), c.kp, c.kd, T, E,
                   E / T, mean(c.mhz), np / T, nd / T, E / Es, T / Ts, pass ? "" : "  MISMATCH");
            fprintf(ccsv, "\"%s\",%d,%s,%d,%d,%d,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.0f,%llu,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.3g,%d\n",
                    prop.name, nSM, lab(c.name).c_str(), a.lock, c.kp, c.kd, a.trials, T, E, stdev(c.E), E / T, idle_W,
                    mean(c.mhz), c.thr, np, nd, np / T, nd / T, Es, Ts, E / Es, T / Ts, c.err, (int)pass);
        }
        fclose(ccsv);

        // ---- part 4 (--coloc 2): FIXED work mixes. For each prefill share f of the serial time, a fixed
        // number of prefill layers np and decode layers nd (np*tp = f*mwork, nd*td = (1-f)*mwork from the
        // alone rows above). Every setting does exactly that work; measured until both phases are done.
        //   serial       one thread: np prefill layers, then nd decode layers, all SMs (taking turns)
        //   both_shared  two threads, both on all SMs
        //   split_dK     decode on K SMs, prefill on the rest (when one phase finishes, its SMs sit idle)
        if (a.coloc >= 2) {
            struct MCfg {
                double f;
                std::string name;
                Exec *pe, *de;
                int kp, kd;
                long long np, nd;
                std::vector<double> T, E, mhz, tp, td;
                double err = 0;
                int switched = 0;  // tail settings: windows in which the clock switch really happened
            };
            std::vector<MCfg> mc;
            for (auto& sf : split(a.mixes)) {
                const double f = atof(sf.c_str());
                if (f <= 0 || f >= 1) continue;
                const double tpr = a.tp_ref > 0 ? a.tp_ref : Pp.second, tdr = a.td_ref > 0 ? a.td_ref : Pd.second;
                const long long np = std::max(1LL, std::llround(f * a.mwork / tpr));
                const long long nd = std::max<long long>(a.dbatch, std::llround((1 - f) * a.mwork / tdr / a.dbatch) * a.dbatch);
                mc.push_back(MCfg{f, "serial", &prim, &prim, nSM, nSM, np, nd});
                mc.push_back(MCfg{f, "both_shared", &prim, &prim2, nSM, nSM, np, nd});
                for (auto& p : parts) {
                    mc.push_back(MCfg{f, "split_d" + std::to_string(p.dex->k_actual), p.pex.get(), p.dex.get(),
                                      p.pex->k_actual, p.dex->k_actual, np, nd});
                    if (a.tail_mhz > 0)
                        mc.push_back(MCfg{f, "split_d" + std::to_string(p.dex->k_actual) + "_tail" + std::to_string(a.tail_mhz),
                                          p.pex.get(), p.dex.get(), p.pex->k_actual, p.dex->k_actual, np, nd});
                }
            }
            // the work of one mix setting (np prefill + nd decode layers); tp / td = when each phase finished
            auto work = [&](MCfg& m, double t0, double& tp, double& td) {
                auto dec = [&](Exec* e) {
                    for (long long i = 0; i < m.nd; i += a.dbatch) {
                        for (int j = 0; j < a.dbatch && i + j < m.nd; j++) layer(Dd, e);
                        CUDA_CHECK(cudaStreamSynchronize(e->st));
                    }
                };
                if (m.name == "serial") {
                    use(prim);
                    for (long long i = 0; i < m.np; i++) { layer(P, &prim); CUDA_CHECK(cudaStreamSynchronize(prim.st)); }
                    tp = now_s() - t0;
                    dec(&prim);
                    td = now_s() - t0;
                } else {
                    const bool tail = m.name.find("_tail") != std::string::npos;
                    std::atomic<bool> ddone{false};
                    std::thread thp([&] {
                        use(*m.pe);
                        for (long long i = 0; i < m.np; i++) { layer(P, m.pe); CUDA_CHECK(cudaStreamSynchronize(m.pe->st)); }
                        tp = now_s() - t0;
                        // prefill done first: the rest is decode only (memory-bound) -> lower clock for the tail
                        if (tail && !ddone && have_em) { if (em.lock_clock(a.tail_mhz)) m.switched++; }
                    });
                    std::thread thd([&] { use(*m.de); dec(m.de); td = now_s() - t0; ddone = true; });
                    thp.join();
                    thd.join();
                    if (tail && have_em) { if (a.lock > 0) em.lock_clock(a.lock); else em.reset_clock(); }
                }
                use(prim);
            };
            auto run_fixed = [&](MCfg& m) {
                std::atomic<bool> on{true};
                std::vector<double> mh;
                std::thread smp([&] {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    while (on) {
                        if (have_em) mh.push_back(em.sm_mhz());
                        std::this_thread::sleep_for(std::chrono::milliseconds(40));
                    }
                });
                if (have_em) em.begin();
                const double t0 = now_s();
                double tp = 0, td = 0;
                work(m, t0, tp, td);
                const double t1 = now_s(), e = have_em ? em.end_mJ() : NAN;
                on = false;
                smp.join();
                use(prim);
                m.T.push_back(t1 - t0);
                m.E.push_back(e * 1e-3);
                m.mhz.push_back(mh.empty() ? NAN : mean(mh));
                m.tp.push_back(tp);
                m.td.push_back(td);
                m.err = std::max(m.err, std::max(cmp_out(ref_p, fo_p), cmp_out(ref_d, fo_d)));
            };
            for (auto& p : parts) {  // warm every executor (lazy module load, cuBLAS setup)
                use(*p.pex); layer(P, p.pex.get()); CUDA_CHECK(cudaStreamSynchronize(p.pex->st));
                use(*p.dex); layer(Dd, p.dex.get()); CUDA_CHECK(cudaStreamSynchronize(p.dex->st));
            }
            use(prim2); layer(P, &prim2); layer(Dd, &prim2); CUDA_CHECK(cudaStreamSynchronize(prim2.st));
            use(prim);
            printf("\n===== fixed work mixes: %zu settings, ~%.1f s of serial work each =====\n", mc.size(), a.mwork);
            std::vector<int> mo(mc.size());
            for (size_t i = 0; i < mo.size(); i++) mo[i] = (int)i;
            for (int t = 0; t < a.trials; t++) {
                std::shuffle(mo.begin(), mo.end(), shuf);
                for (int idx : mo) {
                    std::this_thread::sleep_for(std::chrono::milliseconds((int)(a.cooldown * 1000)));
                    run_fixed(mc[idx]);
                }
                printf("  mix trial %d/%d done\n", t + 1, a.trials);
            }
            const bool new_m = !file_has_data(a.mout);
            FILE* mcsv = fopen(a.mout.c_str(), "a");
            if (!mcsv) { fprintf(stderr, "cannot open %s\n", a.mout.c_str()); return 1; }
            if (new_m)
                fputs("gpu,sms_total,lock_mhz,prefill_share,config,kp,kd,prefill_layers,decode_layers,trials,time_s,time_s_std,"
                      "energy_J,energy_J_std,power_W,idle_W,sm_mhz,prefill_done_s,decode_done_s,energy_vs_serial,time_vs_serial,"
                      "max_rel_err,pass,tail_switches\n", mcsv);
            printf("\n  %5s %-12s %4s %4s %6s %6s %7s %8s %7s %6s %7s %7s %8s %8s\n", "f", "setting", "kp", "kd", "np", "nd",
                   "time_s", "J", "W", "MHz", "p_done", "d_done", "E/ser", "t/ser");
            for (auto& m : mc) {
                double Es = NAN, Ts = NAN;
                for (auto& s2 : mc) if (s2.f == m.f && s2.name == "serial") { Es = mean(s2.E); Ts = mean(s2.T); }
                const double T = mean(m.T), E = mean(m.E);
                const bool pass = m.err < 2e-2;
                printf("  %5.2f %-12s %4d %4d %6lld %6lld %7.3f %8.2f %7.1f %6.0f %7.3f %7.3f %8.3f %8.3f%s\n", m.f, lab(m.name).c_str(),
                       m.kp, m.kd, m.np, m.nd, T, E, E / T, mean(m.mhz), mean(m.tp), mean(m.td), E / Es, T / Ts,
                       pass ? "" : "  MISMATCH");
                fprintf(mcsv, "\"%s\",%d,%d,%.3g,%s,%d,%d,%lld,%lld,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.0f,%.6g,%.6g,%.6g,%.6g,%.3g,%d,%d\n",
                        prop.name, nSM, a.lock, m.f, lab(m.name).c_str(), m.kp, m.kd, m.np, m.nd, a.trials, T, stdev(m.T), E,
                        stdev(m.E), E / T, idle_W, mean(m.mhz), mean(m.tp), mean(m.td), E / Es, T / Ts, m.err, (int)pass, m.switched);
            }
            fclose(mcsv);

            // ---- part 5 (--coloc 3): a TRACE of changing mixes, one energy window for the whole trace.
            // Policies: serial, both_shared, each static split, and dynamic = for each segment the setting
            // that had the lowest energy for that mix in the calibration above (switching between green
            // contexts costs nothing: they all exist already). Segments run one after the other.
            if (a.coloc == 3) {
                std::vector<double> fs;
                for (auto& m : mc) if (std::find(fs.begin(), fs.end(), m.f) == fs.end()) fs.push_back(m.f);
                std::vector<double> seg;  // trace segments, each snapped to the nearest calibrated mix
                for (auto& st : split(a.trace)) {
                    const double f = atof(st.c_str());
                    double best = NAN;
                    for (double g : fs) if (std::isnan(best) || std::fabs(g - f) < std::fabs(best - f)) best = g;
                    if (!std::isnan(best)) seg.push_back(best);
                }
                struct Pol { std::string name; std::vector<int> idx; std::vector<double> T, E; std::string plan; };
                std::vector<Pol> pols;
                std::vector<std::string> names;
                for (auto& m : mc) if (m.name.find("_tail") == std::string::npos &&
                                       std::find(names.begin(), names.end(), m.name) == names.end()) names.push_back(m.name);
                auto find_cfg = [&](double f, const std::string& n) {
                    for (size_t i = 0; i < mc.size(); i++) if (mc[i].f == f && mc[i].name == n) return (int)i;
                    return -1;
                };
                for (auto& n : names) {
                    Pol p{n};
                    for (double f : seg) p.idx.push_back(find_cfg(f, n));
                    if (std::find(p.idx.begin(), p.idx.end(), -1) == p.idx.end()) pols.push_back(p);
                }
                {
                    Pol p{"dynamic"};
                    for (double f : seg) {
                        int bi = -1;
                        for (size_t i = 0; i < mc.size(); i++)
                            if (mc[i].f == f && mc[i].name.find("_tail") == std::string::npos && (bi < 0 || mean(mc[i].E) < mean(mc[bi].E)))
                                bi = (int)i;
                        p.idx.push_back(bi);
                        char b[64];
                        snprintf(b, sizeof b, "%s%.2f:%s", p.plan.empty() ? "" : " ", f, lab(mc[bi].name).c_str());
                        p.plan += b;
                    }
                    pols.push_back(p);
                }
                printf("\n===== trace of %zu segments, %zu policies =====\n  dynamic plan: %s\n", seg.size(), pols.size(),
                       pols.back().plan.c_str());
                auto run_trace = [&](Pol& p) {
                    if (have_em) em.begin();
                    const double t0 = now_s();
                    for (int i : p.idx) { double tp = 0, td = 0; work(mc[i], now_s(), tp, td); }
                    const double t1 = now_s(), e = have_em ? em.end_mJ() : NAN;
                    p.T.push_back(t1 - t0);
                    p.E.push_back(e * 1e-3);
                };
                std::vector<int> po(pols.size());
                for (size_t i = 0; i < po.size(); i++) po[i] = (int)i;
                for (int t = 0; t < a.trials; t++) {
                    std::shuffle(po.begin(), po.end(), shuf);
                    for (int idx : po) {
                        std::this_thread::sleep_for(std::chrono::milliseconds((int)(a.cooldown * 1000)));
                        run_trace(pols[idx]);
                    }
                    printf("  trace trial %d/%d done\n", t + 1, a.trials);
                }
                const double err = std::max(cmp_out(ref_p, fo_p), cmp_out(ref_d, fo_d));
                double Es = NAN, Ts = NAN;
                for (auto& p : pols) if (p.name == "serial") { Es = mean(p.E); Ts = mean(p.T); }
                std::string tr;
                for (double f : seg) { char b[16]; snprintf(b, sizeof b, "%s%.2f", tr.empty() ? "" : " ", f); tr += b; }
                const bool new_t = !file_has_data(a.tout);
                FILE* tcsv = fopen(a.tout.c_str(), "a");
                if (!tcsv) { fprintf(stderr, "cannot open %s\n", a.tout.c_str()); return 1; }
                if (new_t)
                    fputs("gpu,sms_total,lock_mhz,policy,segments,trace,trials,time_s,time_s_std,energy_J,energy_J_std,power_W,"
                          "idle_W,energy_vs_serial,time_vs_serial,plan,max_rel_err,pass\n", tcsv);
                printf("\n  %-14s %8s %8s %7s %8s %8s\n", "policy", "time_s", "J", "W", "E/ser", "t/ser");
                for (auto& p : pols) {
                    const double T = mean(p.T), E = mean(p.E);
                    printf("  %-14s %8.3f %8.2f %7.1f %8.3f %8.3f\n", lab(p.name).c_str(), T, E, E / T, E / Es, T / Ts);
                    fprintf(tcsv, "\"%s\",%d,%d,%s,%zu,\"%s\",%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,\"%s\",%.3g,%d\n", prop.name, nSM,
                            a.lock, lab(p.name).c_str(), seg.size(), tr.c_str(), a.trials, T, stdev(p.T), E, stdev(p.E), E / T, idle_W,
                            E / Es, T / Ts, p.plan.c_str(), err, (int)(err < 2e-2));
                }
                fclose(tcsv);
            }
        }
    }
    if (kcsv) fclose(kcsv);
    if (bcsv) fclose(bcsv);
    if (man) { fclose(man); printf("\nDone. %s\n", a.manifest.c_str()); }
    printf("\nDone -> %s, %s\n", a.out.c_str(), a.bout.c_str());
    return 0;
}
