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
#include "common.cuh"
#include "energy.cuh"
#include "rowops.cuh"
#include "permute.cuh"
#include "decode.cuh"
#include "gctx.cuh"
#include "attn/kernels.cuh"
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
#include <string>
#include <thread>
#include <vector>

struct Args {
    std::string phases = "prefill,decode", ks = "96,64,48,32", mechs = "gctx,pad", tols = "1.02,1.10";
    std::string out = "results_block_kernels.csv", bout = "results_block.csv", cout = "results_coloc.csv";
    std::string splits = "16,24,32,48,64,96", mixes = "0.1,0.25,0.5,0.75,0.9", mout = "results_mix.csv";
    double mwork = 3.0, tp_ref = 0, td_ref = 0;  // per-layer times that set the work (0: this clock's alone rows)
    int coloc = 0, dbatch = 8;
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

static std::vector<Step> build_decode(const Args& a, const Weights& W, std::vector<std::unique_ptr<Gemm>>& gemms,
                                      size_t pad, int nSM, const __half** final_out, size_t* final_n) {
    const int B = a.dB, L = a.L, d = a.d, H = a.H, D = d / H, F = a.F, T = B;
    const size_t Td = (size_t)T * d;
    const DecShape ds{B, H, H, L, D};
    __half* x = dalloc(Td, std::sqrt(3.f));
    __half* xn = dalloc(Td);
    __half* qkv = dalloc(3 * Td);
    __half* Q = dalloc(Td);
    __half* Kc = dalloc((size_t)B * H * L * D, std::sqrt(3.f));
    __half* Vc = dalloc((size_t)B * H * L * D, std::sqrt(3.f));
    __half *O = dalloc(Td), *y = dalloc(Td), *h = dalloc(Td), *xn2 = dalloc(Td);
    __half *u = dalloc((size_t)T * F), *ug = dalloc((size_t)T * F), *z = dalloc(Td), *out = dalloc(Td);
    void* ws = nullptr;
    const size_t wsb = dec_workspace_bytes(DV_D4_GQA, ds, nSM);
    if (wsb) CUDA_CHECK(cudaMalloc(&ws, wsb));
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
        s.bytes = 4.0 * perm_elems(PERM_APPEND, B, 1, H, D);
        s.run = [=](cudaStream_t q, cublasHandle_t, int k) { launch_perm(PERM_APPEND, qkv, Q, Kc, Vc, B, 1, H, D, L, L - 1, k, pad, q); };
        s.check = [=]() { return perm_check(PERM_APPEND, qkv, Q, Kc, Vc, B, 1, H, D, L, L - 1); };
        s.out = Q; s.out_n = Td;
        st.push_back(s);
    }
    {
        Step s;
        s.name = "attention_D4"; s.kind = "attention"; s.padable = true;
        s.flops = 4.0 * B * H * (double)L * D;
        s.bytes = 2.0 * B * H * (double)L * D * 2;
        s.run = [=](cudaStream_t q, cublasHandle_t, int k) {
            if (!dec_launch(DV_D4_GQA, Q, Kc, Vc, O, ws, ds, nSM, k, pad, q)) { fprintf(stderr, "D4 launch failed\n"); exit(1); }
        };
        s.check = [=]() {
            double e = 0;
            for (int bh : {0, B * H - 1, B * H / 2 + 5}) {
                const size_t kv = (size_t)bh * L * D;
                e = std::max(e, attn_row_check(Q + (size_t)bh * D, Kc + kv, Vc + kv, O + (size_t)bh * D, L, D));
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
    W.qkv = weight_copies(d, 3 * d, 101);
    W.o = weight_copies(d, d, 102);
    W.up = weight_copies(d, F, 103);
    W.down = weight_copies(F, d, 104);
    W.g1 = dalloc(d, 0.1f, 1.f); W.b1 = dalloc(d, 0.1f);
    W.g2 = dalloc(d > F ? d : F, 0.1f, 1.f); W.b2 = dalloc(d > F ? d : F, 0.1f);
    CUDA_CHECK(cudaDeviceSynchronize());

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
        if (phase == "prefill") steps = build_prefill(a, W, gemms, pad, &fout, &fn);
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
        auto P = build_prefill(a, W, gp, pad, &fo_p, &fn_p);
        auto Dd = build_decode(a, W, gdc, pad, nSM, &fo_d, &fn_d);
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
            printf("  %-16s %4d %4d %7.2f %8.2f %7.1f %6.0f %9.1f %9.1f %8.3f %8.3f%s\n", c.name.c_str(), c.kp, c.kd, T, E,
                   E / T, mean(c.mhz), np / T, nd / T, E / Es, T / Ts, pass ? "" : "  MISMATCH");
            fprintf(ccsv, "\"%s\",%d,%s,%d,%d,%d,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.0f,%llu,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.3g,%d\n",
                    prop.name, nSM, c.name.c_str(), a.lock, c.kp, c.kd, a.trials, T, E, stdev(c.E), E / T, idle_W,
                    mean(c.mhz), c.thr, np, nd, np / T, nd / T, Es, Ts, E / Es, T / Ts, c.err, (int)pass);
        }
        fclose(ccsv);

        // ---- part 4 (--coloc 2): FIXED work mixes. For each prefill share f of the serial time, a fixed
        // number of prefill layers np and decode layers nd (np*tp = f*mwork, nd*td = (1-f)*mwork from the
        // alone rows above). Every setting does exactly that work; measured until both phases are done.
        //   serial       one thread: np prefill layers, then nd decode layers, all SMs (taking turns)
        //   both_shared  two threads, both on all SMs
        //   split_dK     decode on K SMs, prefill on the rest (when one phase finishes, its SMs sit idle)
        if (a.coloc == 2) {
            struct MCfg {
                double f;
                std::string name;
                Exec *pe, *de;
                int kp, kd;
                long long np, nd;
                std::vector<double> T, E, mhz, tp, td;
                double err = 0;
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
                for (auto& p : parts)
                    mc.push_back(MCfg{f, "split_d" + std::to_string(p.dex->k_actual), p.pex.get(), p.dex.get(),
                                      p.pex->k_actual, p.dex->k_actual, np, nd});
            }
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
                    std::thread thp([&] {
                        use(*m.pe);
                        for (long long i = 0; i < m.np; i++) { layer(P, m.pe); CUDA_CHECK(cudaStreamSynchronize(m.pe->st)); }
                        tp = now_s() - t0;
                    });
                    std::thread thd([&] { use(*m.de); dec(m.de); td = now_s() - t0; });
                    thp.join();
                    thd.join();
                }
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
                      "max_rel_err,pass\n", mcsv);
            printf("\n  %5s %-12s %4s %4s %6s %6s %7s %8s %7s %6s %7s %7s %8s %8s\n", "f", "setting", "kp", "kd", "np", "nd",
                   "time_s", "J", "W", "MHz", "p_done", "d_done", "E/ser", "t/ser");
            for (auto& m : mc) {
                double Es = NAN, Ts = NAN;
                for (auto& s2 : mc) if (s2.f == m.f && s2.name == "serial") { Es = mean(s2.E); Ts = mean(s2.T); }
                const double T = mean(m.T), E = mean(m.E);
                const bool pass = m.err < 2e-2;
                printf("  %5.2f %-12s %4d %4d %6lld %6lld %7.3f %8.2f %7.1f %6.0f %7.3f %7.3f %8.3f %8.3f%s\n", m.f, m.name.c_str(),
                       m.kp, m.kd, m.np, m.nd, T, E, E / T, mean(m.mhz), mean(m.tp), mean(m.td), E / Es, T / Ts,
                       pass ? "" : "  MISMATCH");
                fprintf(mcsv, "\"%s\",%d,%d,%.3g,%s,%d,%d,%lld,%lld,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.0f,%.6g,%.6g,%.6g,%.6g,%.3g,%d\n",
                        prop.name, nSM, a.lock, m.f, m.name.c_str(), m.kp, m.kd, m.np, m.nd, a.trials, T, stdev(m.T), E,
                        stdev(m.E), E / T, idle_W, mean(m.mhz), mean(m.tp), mean(m.td), E / Es, T / Ts, m.err, (int)pass);
            }
            fclose(mcsv);
        }
    }
    if (kcsv) fclose(kcsv);
    if (bcsv) fclose(bcsv);
    if (man) { fclose(man); printf("\nDone. %s\n", a.manifest.c_str()); }
    printf("\nDone -> %s, %s\n", a.out.c_str(), a.bout.c_str());
    return 0;
}
