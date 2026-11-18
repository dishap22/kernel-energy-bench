// Convolution energy/performance benchmark harness (same protocol as the attention and softmax harnesses).
//   * correctness of every (variant, block) vs an FP64 reference on the first and last image
//   * energy + time per call via NVML (counter or sampled power), many calls per window,
//     CUDA-graph batched launches, randomised variant order across trials
//   * --phases 1: multi-kernel variants (im2col + GEMM, Winograd) also measured one kernel at a time
//   * CSV output (one row per variant/phase/block/shape), plus a profile mode for Nsight Compute
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <memory>
#include <algorithm>
#include <random>
#include <chrono>
#include <thread>

#include "common.cuh"
#include "kernels.cuh"
#include "energy.cuh"

// ------------------------------------------------------------------------------ args
struct Args {
    std::string dist = "normal";   // normal | relu (half the inputs exactly 0) | zeros (x = 0: minimal bit toggling)
    std::string out = "results.csv";
    std::string manifest = "profile_manifest.csv";
    std::string variants = "all";
    std::string blocks = "256";    // only used by the tunable variant (C0)
    // ResNet-50 3x3 layers (stride 1, pad 1): CxHW with K = C, or CxHxWxK
    std::string shapes = "64x56,128x28,256x14,512x7";
    int N = 32;
    double ws_max_gb = 20.0;       // skip variants whose workspace exceeds this
    int phases = 0;                // 1 = also measure each kernel of multi-kernel variants alone
    double window = 2.0;
    double idle = 3.0;
    double idle_W = NAN;           // >= 0: use this idle power instead of measuring it (same value for every run)
    int idle_only = 0;             // 1 = measure idle power, print IDLE_W=<W>, exit
    double settle = 0.5;           // seconds to wait before the idle measurement
    double cooldown = 0.5;
    double warmup = 2.0;
    int trials = 5;
    int device = 0;
    int graph = 1;
    int G = 20;                    // max launches per graph batch (fewer for slow variants)
    int check = 1;
    int check_only = 0;
    int profile = 0;
    int seed = 1234;
};

static std::vector<std::string> split(const std::string& s, char sep = ',') {
    std::vector<std::string> r;
    std::string cur;
    for (char c : s) {
        if (c == sep) { if (!cur.empty()) r.push_back(cur); cur.clear(); }
        else cur.push_back(c);
    }
    if (!cur.empty()) r.push_back(cur);
    return r;
}

static void usage() {
    printf(
        "conv_bench options (all optional):\n"
        "  --shapes 64x56,128x28,...  layers: CxHW (K = C) or CxHxWxK; 3x3, stride 1, pad 1\n"
        "  --N 32                    batch\n"
        "  --variants all|0,3,4|C3_implicit_gemm,...   (see --list)\n"
        "  --blocks 128,256          threads per block for C0 (others use a fixed block)\n"
        "  --phases 0|1              also measure each kernel of C2 / C4 alone (rows with phase != all)\n"
        "  --dist normal|relu|zeros  input data (relu = max(0, N(0,1)); zeros = x all 0)\n"
        "  --ws_max_gb 20            skip variants whose workspace is larger\n"
        "  --window 2.0  --trials 5  --idle 3.0  --cooldown 0.5  --warmup 2.0\n"
        "  --idle_W 80.5             use this idle power (W) instead of measuring it (one value for a whole sweep)\n"
        "  --idle_only 1 --settle 10 measure idle power after settling, print IDLE_W=<W>, exit\n"
        "  --graph 1|0  --G 20       CUDA-graph batches of up to G calls\n"
        "  --check 1|0               FP64 check on the first and last image\n"
        "  --check_only 1            correctness only (no timing/energy)\n"
        "  --profile 1               ncu mode: no timing/energy, writes --manifest\n"
        "  --device 0  --out results.csv  --seed 1234  --list\n");
}

static void list_variants() {
    for (int v = 0; v < V_COUNT; v++) {
        printf("%2d  %-28s %-5s ", v, variant_name(v), variant_plan_step(v));
        if (!variant_available(v)) { printf("(not built: make CUDNN=1)\n"); continue; }
        if (variant_kernels(v)) printf("%d kernel(s)", variant_kernels(v));
        else printf("cuDNN kernels");
        for (int p = 0; variant_kernels(v) > 1 && p < variant_kernels(v); p++)
            printf("%s%s", p ? ", " : "  [", variant_phase_name(v, p));
        printf("%s  %s\n", variant_kernels(v) > 1 ? "]" : "",
               variant_block_tunable(v) ? "block from --blocks" : variant_fixed_block(v) ? "fixed block" : "");
    }
}

static Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        std::string k = argv[i];
        if (k == "--help" || k == "-h") { usage(); exit(0); }
        if (k == "--list") { list_variants(); exit(0); }
        if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", k.c_str()); exit(1); }
        std::string v = argv[++i];
        if (k == "--dist") a.dist = v;
        else if (k == "--out") a.out = v;
        else if (k == "--manifest") a.manifest = v;
        else if (k == "--variants") a.variants = v;
        else if (k == "--blocks") a.blocks = v;
        else if (k == "--shapes") a.shapes = v;
        else if (k == "--N") a.N = atoi(v.c_str());
        else if (k == "--phases") a.phases = atoi(v.c_str());
        else if (k == "--ws_max_gb") a.ws_max_gb = atof(v.c_str());
        else if (k == "--window") a.window = atof(v.c_str());
        else if (k == "--idle") a.idle = atof(v.c_str());
        else if (k == "--idle_W") a.idle_W = atof(v.c_str());
        else if (k == "--idle_only") a.idle_only = atoi(v.c_str());
        else if (k == "--settle") a.settle = atof(v.c_str());
        else if (k == "--cooldown") a.cooldown = atof(v.c_str());
        else if (k == "--warmup") a.warmup = atof(v.c_str());
        else if (k == "--trials") a.trials = atoi(v.c_str());
        else if (k == "--device") a.device = atoi(v.c_str());
        else if (k == "--graph") a.graph = atoi(v.c_str());
        else if (k == "--G") a.G = atoi(v.c_str());
        else if (k == "--check") a.check = atoi(v.c_str());
        else if (k == "--check_only") a.check_only = atoi(v.c_str());
        else if (k == "--profile") a.profile = atoi(v.c_str());
        else if (k == "--seed") a.seed = atoi(v.c_str());
        else { fprintf(stderr, "unknown option %s\n", k.c_str()); usage(); exit(1); }
    }
    if (a.dist != "normal" && a.dist != "relu" && a.dist != "zeros") {
        fprintf(stderr, "bad --dist '%s'\n", a.dist.c_str());
        exit(1);
    }
    return a;
}

static std::vector<int> parse_variants(const std::string& s) {
    std::vector<int> r;
    if (s == "all") { for (int v = 0; v < V_COUNT; v++) if (variant_available(v)) r.push_back(v); return r; }
    if (s == "own") { for (int v = 0; v < V_OWN_COUNT; v++) r.push_back(v); return r; }
    for (auto& t : split(s)) {
        int id = -1;
        if (isdigit((unsigned char)t[0])) id = atoi(t.c_str());
        else for (int v = 0; v < V_COUNT; v++) if (t == variant_name(v)) id = v;
        if (id < 0 || id >= V_COUNT) { fprintf(stderr, "bad variant '%s'\n", t.c_str()); exit(1); }
        if (!variant_available(id)) { fprintf(stderr, "variant '%s' not built (make CUDNN=1)\n", t.c_str()); exit(1); }
        r.push_back(id);
    }
    return r;
}

static std::vector<ConvShape> parse_shapes(const std::string& s, int N) {
    std::vector<ConvShape> r;
    for (auto& t : split(s)) {
        auto f = split(t, 'x');
        ConvShape c{N, 0, 0, 0, 0};
        if (f.size() == 2) { c.C = c.K = atoi(f[0].c_str()); c.H = c.W = atoi(f[1].c_str()); }
        else if (f.size() == 4) { c.C = atoi(f[0].c_str()); c.H = atoi(f[1].c_str()); c.W = atoi(f[2].c_str()); c.K = atoi(f[3].c_str()); }
        else { fprintf(stderr, "bad shape '%s' (CxHW or CxHxWxK)\n", t.c_str()); exit(1); }
        r.push_back(c);
    }
    return r;
}

// pass tolerance (|got - ref| <= tol + tol*|ref|). FP32 direct/GEMM: 1e-4. Winograd and FFT: 1e-3, because
// the transforms add and subtract inputs before the products and so amplify rounding (Eval plan: "give
// K5 a looser tolerance and state it").
static double variant_tol(int v) {
    return (v == V_C4_WINOGRAD || v == V_CUDNN_WINOGRAD || v == V_CUDNN_WINOGRAD_NONFUSED || v == V_CUDNN_FFT ||
            v == V_CUDNN_FFT_TILING) ? 1e-3 : 1e-4;
}

// ------------------------------------------------------------------------ correctness
// Reference = FP64 convolution of the fp32 inputs for images 0 and N-1, every output channel and pixel
// (so the zero-padded borders and the partial tiles of odd sizes are all checked).
struct Err { double max_abs = 0, mean_abs = 0, max_rel = 0; bool nan_found = false, pass = true; };

struct RefImgs {
    std::vector<int> imgs;
    std::vector<double> y;   // [img][K][H][W]
};

static RefImgs make_reference(const std::vector<float>& x, const std::vector<float>& w, const ConvShape& s) {
    RefImgs R;
    R.imgs.push_back(0);
    if (s.N > 1) R.imgs.push_back(s.N - 1);
    const size_t HW = (size_t)s.H * s.W;
    R.y.assign(R.imgs.size() * s.K * HW, 0.0);
    for (size_t i = 0; i < R.imgs.size(); i++) {
        const float* xn = &x[(size_t)R.imgs[i] * s.C * HW];
        for (int k = 0; k < s.K; k++) {
            double* yk = &R.y[(i * s.K + k) * HW];
            for (int c = 0; c < s.C; c++) {
                const float* xc = xn + c * HW;
                for (int r = 0; r < 3; r++)
                    for (int ss = 0; ss < 3; ss++) {
                        const double wv = w[(((size_t)k * s.C + c) * 3 + r) * 3 + ss];
                        for (int p = 0; p < s.H; p++) {
                            const int ih = p + r - 1;
                            if (ih < 0 || ih >= s.H) continue;
                            for (int q = 0; q < s.W; q++) {
                                const int iw = q + ss - 1;
                                if (iw >= 0 && iw < s.W) yk[p * s.W + q] += wv * xc[ih * s.W + iw];
                            }
                        }
                    }
            }
        }
    }
    return R;
}

static Err compare(const RefImgs& R, const float* got, const ConvShape& s, double tol) {
    Err e;
    const size_t img = (size_t)s.K * s.H * s.W;
    double sum_abs = 0, max_ref = 0;
    for (size_t i = 0; i < R.imgs.size(); i++) {
        const float* g = got + (size_t)R.imgs[i] * img;
        for (size_t j = 0; j < img; j++) {
            const double ref = R.y[i * img + j], gv = g[j];
            max_ref = std::max(max_ref, fabs(ref));
            if (!std::isfinite(gv)) { e.nan_found = true; e.pass = false; continue; }
            const double a = fabs(gv - ref);
            e.max_abs = std::max(e.max_abs, a);
            sum_abs += a;
            if (a > tol + tol * fabs(ref)) e.pass = false;
        }
    }
    e.mean_abs = sum_abs / ((double)R.imgs.size() * img);
    e.max_rel = max_ref > 0 ? e.max_abs / max_ref : NAN;
    return e;
}

// ----------------------------------------------------------------------------- runner
struct Bufs { const float *x, *w; float* y; void* ws; };

struct Runner {
    int v, block, phase, G;
    ConvShape sh;
    Bufs b;
    cudaStream_t s;
    cudaGraphExec_t exec = nullptr;
    bool graphed = false;

    void launch_all() { for (int i = 0; i < G; i++) launch_conv(v, b.x, b.w, b.y, b.ws, sh, block, phase, s); }

    void build(bool want_graph) {
        if (want_graph) {
            cudaGraph_t g = nullptr;
            cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
            if (e == cudaSuccess) {
                launch_all();
                e = cudaStreamEndCapture(s, &g);
                if (e == cudaSuccess && g) {
#if CUDART_VERSION >= 12000
                    e = cudaGraphInstantiate(&exec, g, 0);
#else
                    e = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
#endif
                    cudaGraphDestroy(g);
                    if (e == cudaSuccess) { graphed = true; return; }
                }
            }
            cudaGetLastError();  // clear; fall back to plain launches
            exec = nullptr;
        }
        graphed = false;
    }
    void run() {
        if (graphed) CUDA_CHECK(cudaGraphLaunch(exec, s));
        else launch_all();
    }
    ~Runner() { if (exec) cudaGraphExecDestroy(exec); }
};

struct Meas { double t_us, e_mJ, p_W; unsigned mhz, mem, temp; unsigned long long thr; };

static void warmup(Runner& r, double seconds, int min_batches) {
    const double t = now_s();
    int n = 0;
    while (n < min_batches || now_s() - t < seconds) {
        r.run();
        CUDA_CHECK(cudaStreamSynchronize(r.s));
        n++;
    }
}

static Meas measure(Runner& r, EnergyMeter& em, bool use_em, int n_batches, double warm_s, cudaEvent_t ea, cudaEvent_t eb) {
    warmup(r, warm_s, 2);
    const double w0 = now_s();
    if (use_em) em.begin();
    CUDA_CHECK(cudaEventRecord(ea, r.s));
    for (int i = 0; i < n_batches; i++) r.run();
    CUDA_CHECK(cudaEventRecord(eb, r.s));
    CUDA_CHECK(cudaEventSynchronize(eb));
    const double e_mJ = use_em ? em.end_mJ() : NAN;
    const double w1 = now_s();
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ea, eb));
    const double launches = (double)n_batches * r.G;
    Meas m;
    m.t_us = ms * 1000.0 / launches;
    m.e_mJ = e_mJ / launches;
    m.p_W = e_mJ / (1000.0 * (w1 - w0));
    m.mhz = use_em ? em.sm_mhz() : 0;
    m.mem = use_em ? em.mem_mhz() : 0;
    m.temp = use_em ? em.temp_c() : 0;
    m.thr = use_em ? em.throttle_mask() : 0;
    return m;
}

static void mean_std(const std::vector<double>& v, double& mean, double& sd) {
    mean = 0; sd = 0;
    if (v.empty()) { mean = sd = NAN; return; }
    for (double x : v) mean += x;
    mean /= v.size();
    if (v.size() > 1) {
        for (double x : v) sd += (x - mean) * (x - mean);
        sd = sqrt(sd / (v.size() - 1));
    }
}

static int calib_batches(Runner& r, double window, cudaEvent_t ea, cudaEvent_t eb) {
    r.run(); CUDA_CHECK(cudaStreamSynchronize(r.s));
    CUDA_CHECK(cudaEventRecord(ea, r.s));
    for (int k = 0; k < 3; k++) r.run();
    CUDA_CHECK(cudaEventRecord(eb, r.s));
    CUDA_CHECK(cudaEventSynchronize(eb));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ea, eb));
    double per_batch_ms = std::max(1e-4, (double)ms / 3.0);
    return (int)std::max(3.0, ceil(window * 1000.0 / per_batch_ms));
}

// time of one call (after one warm call), to size the graph batch: slow variants get G = 1
static double single_call_ms(int v, const Bufs& b, const ConvShape& sh, int block, int phase, cudaStream_t s,
                             cudaEvent_t ea, cudaEvent_t eb) {
    launch_conv(v, b.x, b.w, b.y, b.ws, sh, block, phase, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaEventRecord(ea, s));
    launch_conv(v, b.x, b.w, b.y, b.ws, sh, block, phase, s);
    CUDA_CHECK(cudaEventRecord(eb, s));
    CUDA_CHECK(cudaEventSynchronize(eb));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ea, eb));
    return ms;
}

struct Cand {
    int v, block, phase;   // phase -1 = the whole call
    Err err;
    bool checked = false;
    int G = 1;
    bool graphed = false;
    std::vector<double> t_us, e_mJ, p_W, mhz, mem, temp;
    unsigned long long thr_or = 0;
};

static const char* CSV_HEADER =
    "gpu,sm,l2_kb,energy_method,dist,variant_id,variant,phase,block,N,C,H,W,K,elem_bytes,flops,alg_flops,bytes_min,"
    "bytes_ws,kernels,trials,launches_per_window,graph,time_us,time_us_std,energy_mJ,energy_mJ_std,energy_net_mJ,"
    "power_W,idle_W,sm_mhz,temp_c,tflops,alg_tflops,gflop_per_J,pJ_per_flop_net,pJ_per_alg_flop_net,max_abs_err,"
    "mean_abs_err,max_rel_err,tol,pass,nan_found,mem_mhz,throttle_mask,plan_step\n";

// ------------------------------------------------------------------------------ main
int main(int argc, char** argv) {
    Args args = parse(argc, argv);
    const std::vector<int> variants = parse_variants(args.variants);
    std::vector<int> blocks;
    for (auto& b : split(args.blocks)) blocks.push_back(atoi(b.c_str()));
    const std::vector<ConvShape> shapes = parse_shapes(args.shapes, args.N);

    CUDA_CHECK(cudaSetDevice(args.device));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, args.device));
    char bus[64];
    CUDA_CHECK(cudaDeviceGetPCIBusId(bus, sizeof(bus), args.device));
    printf("GPU: %s (sm_%d%d), L2 = %d KB, SMs = %d\n", prop.name, prop.major, prop.minor,
           prop.l2CacheSize / 1024, prop.multiProcessorCount);

    const bool want_energy = args.idle_only || !(args.check_only || args.profile);
    EnergyMeter em;
    double idle_W = NAN;
    if (want_energy) {
        if (!em.init(bus)) {
            fprintf(stderr, "WARNING: NVML unavailable -> time-only run (energy columns = nan)\n");
        } else if (args.idle_W >= 0 && !args.idle_only) {
            printf("Energy method: %s\n", em.method.c_str());
            idle_W = args.idle_W;
            printf("Idle power: %.2f W (given with --idle_W)\n", idle_W);
        } else {
            printf("Energy method: %s\n", em.method.c_str());
            printf("Measuring idle power for %.1f s (after %.1f s settle) ...\n", args.idle, args.settle);
            std::this_thread::sleep_for(std::chrono::milliseconds((int)(args.settle * 1000)));
            em.begin();
            std::this_thread::sleep_for(std::chrono::milliseconds((int)(args.idle * 1000)));
            double e = em.end_mJ();
            idle_W = e / (args.idle * 1000.0);
            printf("Idle power: %.2f W\n", idle_W);
        }
    }
    if (args.idle_only) {
        if (!em.ok) return 1;
        printf("IDLE_W=%.4f\n", idle_W);
        return 0;
    }
    const bool use_em = want_energy && em.ok;

    FILE* csv = nullptr;
    FILE* man = nullptr;
    if (args.profile) {
        man = fopen(args.manifest.c_str(), "w");
        fprintf(man, "call_idx,variant_id,variant,block,N,C,H,W,K,measured\n");
    } else {
        FILE* t = fopen(args.out.c_str(), "r");
        bool exists = false;
        if (t) { fseek(t, 0, SEEK_END); exists = ftell(t) > 0; fclose(t); }
        csv = fopen(args.out.c_str(), "a");
        if (!csv) { fprintf(stderr, "cannot open %s\n", args.out.c_str()); return 1; }
        if (!exists) fputs(CSV_HEADER, csv);
    }

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t ea, eb;
    CUDA_CHECK(cudaEventCreate(&ea));
    CUDA_CHECK(cudaEventCreate(&eb));
    std::mt19937 shuffler(args.seed);
    int call_idx = 0;

    for (const ConvShape& sh : shapes) {
        const size_t x_el = (size_t)sh.N * sh.C * sh.H * sh.W, y_el = (size_t)sh.N * sh.K * sh.H * sh.W;
        const size_t w_el = (size_t)sh.K * sh.C * 9;
        const double flops = conv_flops(sh);
        printf("\n=== dist=%s  N=%d C=%d H=%d W=%d K=%d  (x %.1f MB, w %.2f MB, y %.1f MB in fp32, %.2f GFLOP) ===\n",
               args.dist.c_str(), sh.N, sh.C, sh.H, sh.W, sh.K, x_el * 4e-6, w_el * 4e-6, y_el * 4e-6, flops / 1e9);

        // ---- candidates (whole calls first; with --phases 1, one more per kernel of multi-kernel variants)
        std::vector<std::unique_ptr<Cand>> cands;
        size_t ws_bytes = 0;
        for (int v : variants) {
            std::vector<int> bl = variant_block_tunable(v) ? blocks : std::vector<int>{variant_fixed_block(v)};
            for (int b : bl) {
                if (!variant_supported(v, sh, b)) {
                    printf("  skip %-28s block=%-4d (unsupported for this shape)\n", variant_name(v), b);
                    continue;
                }
                const size_t ws = variant_workspace_bytes(v, sh);
                if (ws > args.ws_max_gb * 1e9) {
                    printf("  skip %-28s block=%-4d (workspace %.1f GB > --ws_max_gb)\n", variant_name(v), b, ws / 1e9);
                    continue;
                }
                ws_bytes = std::max(ws_bytes, ws);
                const int np = (args.phases && !args.profile && variant_kernels(v) > 1) ? variant_kernels(v) : 0;
                for (int p = -1; p < np; p++) {
                    std::unique_ptr<Cand> c(new Cand());
                    c->v = v; c->block = b; c->phase = p;
                    cands.push_back(std::move(c));
                }
            }
        }
        if (cands.empty()) continue;

        // ---- data: x ~ N(0,1) (relu: max(0, .), zeros: 0), w ~ N(0,1) / sqrt(9C) so y ~ N(0, 1)
        std::vector<float> hx(x_el), hw(w_el);
        {
            std::mt19937 rng(args.seed + sh.C * 131 + sh.H);
            std::normal_distribution<float> nd(0.f, 1.f);
            for (size_t i = 0; i < x_el; i++) {
                const float v = nd(rng);
                hx[i] = args.dist == "zeros" ? 0.f : args.dist == "relu" ? std::max(0.f, v) : v;
            }
            const float ws = 1.f / sqrtf(9.f * sh.C);
            for (size_t i = 0; i < w_el; i++) hw[i] = nd(rng) * ws;
        }
        RefImgs ref;
        if (args.check && !args.profile) ref = make_reference(hx, hw, sh);

        float *dx = nullptr, *dw = nullptr, *dy = nullptr;
        void* d_ws = nullptr;
        CUDA_CHECK(cudaMalloc(&dx, x_el * 4)); CUDA_CHECK(cudaMalloc(&dw, w_el * 4)); CUDA_CHECK(cudaMalloc(&dy, y_el * 4));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), x_el * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw, hw.data(), w_el * 4, cudaMemcpyHostToDevice));
        if (ws_bytes) CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
        const Bufs bufs{dx, dw, dy, d_ws};
        auto free_all = [&] { cudaFree(dx); cudaFree(dw); cudaFree(dy); cudaFree(d_ws); };

        // ---- profile mode: each config twice (second = measured/warm), a conv_marker kernel before each call
        if (args.profile) {
            for (auto& c : cands)
                for (int rep = 0; rep < 2; rep++) {
                    fprintf(man, "%d,%d,%s,%d,%d,%d,%d,%d,%d,%d\n", call_idx++, c->v, variant_name(c->v), c->block,
                            sh.N, sh.C, sh.H, sh.W, sh.K, rep);
                    launch_marker(0);
                    launch_conv(c->v, bufs.x, bufs.w, bufs.y, bufs.ws, sh, c->block, -1, 0);
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaDeviceSynchronize());
                }
            fflush(man);
            free_all();
            continue;
        }

        // ---- correctness (whole calls only)
        if (args.check) {
            std::vector<float> got(y_el);
            for (auto& c : cands) {
                if (c->phase >= 0) continue;
                CUDA_CHECK(cudaMemset(dy, 0xFF, y_el * 4));  // NaN pattern
                if (!launch_conv(c->v, bufs.x, bufs.w, bufs.y, bufs.ws, sh, c->block, -1, stream))
                    printf("  launch of %s failed\n", variant_name(c->v));
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(got.data(), dy, y_el * 4, cudaMemcpyDeviceToHost));
                c->err = compare(ref, got.data(), sh, variant_tol(c->v));
                c->checked = true;
                printf("  check %-28s block=%-4d max_abs=%.3e mean_abs=%.3e max_rel=%.3e tol=%.0e  %s%s\n",
                       variant_name(c->v), c->block, c->err.max_abs, c->err.mean_abs, c->err.max_rel, variant_tol(c->v),
                       c->err.pass ? "PASS" : "FAIL", c->err.nan_found ? "  NaN/Inf FOUND" : "");
            }
        }

        // ---- timing / energy
        std::vector<int> n_batches(cands.size(), 0);
        std::vector<std::unique_ptr<Runner>> runners;
        if (!args.check_only) {
            // one whole call of every variant first, so a phase measured alone finds its inputs in the workspace
            // (all variants share the workspace, so the whole call goes right before each phase's runner is built)
            for (size_t i = 0; i < cands.size(); i++) {
                Cand& c = *cands[i];
                if (c.phase >= 0) launch_conv(c.v, bufs.x, bufs.w, bufs.y, bufs.ws, sh, c.block, -1, stream);
                const double ms = single_call_ms(c.v, bufs, sh, c.block, c.phase, stream, ea, eb);
                c.G = (int)std::max(1.0, std::min((double)args.G, floor(20.0 / std::max(ms, 1e-3))));  // ~20 ms batches
                std::unique_ptr<Runner> r(new Runner());
                r->v = c.v; r->block = c.block; r->phase = c.phase; r->G = c.G; r->sh = sh;
                r->b = bufs; r->s = stream;
                r->build(args.graph != 0);
                c.graphed = r->graphed;
                n_batches[i] = calib_batches(*r, args.window, ea, eb);
                runners.push_back(std::move(r));
            }
            std::vector<size_t> order(cands.size());
            for (size_t i = 0; i < order.size(); i++) order[i] = i;
            for (int t = 0; t < args.trials; t++) {
                std::shuffle(order.begin(), order.end(), shuffler);
                for (size_t idx : order) {
                    Cand& c = *cands[idx];
                    // phases read buffers that other variants may have overwritten (shared workspace)
                    if (c.phase >= 0) {
                        launch_conv(c.v, bufs.x, bufs.w, bufs.y, bufs.ws, sh, c.block, -1, stream);
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds((int)(args.cooldown * 1000)));
                    Meas m = measure(*runners[idx], em, use_em, n_batches[idx], args.warmup, ea, eb);
                    c.t_us.push_back(m.t_us); c.e_mJ.push_back(m.e_mJ); c.p_W.push_back(m.p_W);
                    c.mhz.push_back(m.mhz); c.mem.push_back(m.mem); c.temp.push_back(m.temp); c.thr_or |= m.thr;
                }
                printf("  trial %d/%d done\n", t + 1, args.trials);
            }
        }

        // ---- report + CSV
        printf("\n  %-28s %-10s %5s %11s %11s %11s %8s %8s %9s\n", "variant", "phase", "block", "time_us", "energy_mJ",
               "net_mJ", "power_W", "TFLOP/s", "pJ/flop");
        for (size_t ci = 0; ci < cands.size(); ci++) {
            Cand* c = cands[ci].get();
            const int eb_ = 4;
            const double bytes_min = (double)(x_el + w_el + y_el) * eb_;   // x, w read and y written once
            const double alg = variant_alg_flops(c->v, sh, c->phase);
            double t, ts, e, es, p, ps, mh, mhs, tp, tps, mm, mms;
            mean_std(c->t_us, t, ts); mean_std(c->e_mJ, e, es); mean_std(c->p_W, p, ps);
            mean_std(c->mhz, mh, mhs); mean_std(c->temp, tp, tps); mean_std(c->mem, mm, mms);
            const double net = e - idle_W * t * 1e-3;
            // phase rows: FLOPs are the whole call's but time is one kernel's -> rates would be meaningless
            const bool ph_row = c->phase >= 0;
            const double tflops = ph_row ? NAN : flops / (t * 1e-6) / 1e12;
            const double gfj = ph_row ? NAN : flops / (e * 1e-3) / 1e9;
            // phase rows keep the whole-call useful FLOPs, so their pJ/flop add up to the call's
            const double pjf = net * 1e9 / flops;
            const double pja = alg > 0 ? net * 1e9 / alg : NAN;
            const long long launches = args.check_only ? 0 : (long long)n_batches[ci] * c->G;
            const char* phase = variant_phase_name(c->v, c->phase);
            printf("  %-28s %-10s %5d %11.1f %11.4f %11.4f %8.1f %8.2f %9.3f\n", variant_name(c->v), phase, c->block, t,
                   e, net, p, tflops, pjf);
            fprintf(csv, "\"%s\",%d%d,%d,%s,%s,%d,%s,%s,%d,%d,%d,%d,%d,%d,%d,%.0f,%.0f,%.0f,%zu,%d,", prop.name,
                    prop.major, prop.minor, prop.l2CacheSize / 1024, use_em ? em.method.c_str() : "none",
                    args.dist.c_str(), c->v, variant_name(c->v), phase, c->block, sh.N, sh.C, sh.H, sh.W, sh.K, eb_,
                    flops, alg, bytes_min, variant_workspace_bytes(c->v, sh),
                    c->phase >= 0 ? 1 : variant_kernels(c->v));
            fprintf(csv, "%d,%lld,%d,", args.trials, launches, (int)c->graphed);
            fprintf(csv, "%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.0f,%.0f,%.6g,%.6g,%.6g,%.6g,%.6g,", t, ts, e, es, net, p,
                    idle_W, mh, tp, tflops, ph_row ? NAN : alg / (t * 1e-6) / 1e12, gfj, pjf, pja);
            fprintf(csv, "%.6g,%.6g,%.6g,%.0e,%d,%d,%.0f,%llu,%s\n", c->checked ? c->err.max_abs : NAN,
                    c->checked ? c->err.mean_abs : NAN, c->checked ? c->err.max_rel : NAN, variant_tol(c->v),
                    c->checked ? (int)c->err.pass : -1, (int)c->err.nan_found, mm, c->thr_or, variant_plan_step(c->v));
        }
        if (csv) fflush(csv);
        free_all();
    }

    if (csv) fclose(csv);
    if (man) fclose(man);
    printf("\nDone. %s\n", args.profile ? args.manifest.c_str() : args.out.c_str());
    return 0;
}
