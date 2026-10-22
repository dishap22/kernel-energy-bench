// LayerNorm energy/performance benchmark harness (same structure and CSV as csrc/softmax/main.cu).
//   * correctness vs FP64 reference for every (variant, block)
//   * energy + time per launch via NVML (counter or sampled power), many launches per window,
//     CUDA-graph batched launches, randomised variant order across trials
//   * CSV output (one row per variant/block/config), plus a profile mode for Nsight Compute
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <memory>
#include <algorithm>
#include <random>
#include <functional>
#include <chrono>
#include <thread>
#include <cuda_fp16.h>

#include "../softmax/common.cuh"
#include "kernels.cuh"
#include "../softmax/energy.cuh"

// ------------------------------------------------------------------------------ args
struct Args {
    std::string regime = "dram";   // dram | l2 | custom
    std::string dist = "normal";   // normal | wide | offset | zeros | const (see usage)
    std::string out = "results.csv";
    std::string manifest = "profile_manifest.csv";
    std::string variants = "all";
    std::string blocks = "256";
    std::string Ns = "768,1024,4096,16384,32768";
    int M = 0;                     // rows for --regime custom
    double target_mb = 128.0;      // dram regime: input size in MB
    double l2_frac = 0.25;         // l2 regime: input bytes = l2_frac * L2 (in+out = 2x that)
    double window = 2.0;           // seconds per energy measurement
    double idle = 3.0;             // seconds of idle power measurement
    double cooldown = 0.5;         // seconds between measurements
    double warmup = 2.0;           // seconds of warm-up before each window (lets NVML power settle)
    int trials = 5;
    int device = 0;
    int graph = 1;                 // batch launches in a CUDA graph
    int G = 20;                    // launches per batch
    int check = 1;                 // FP64 correctness check
    int check_only = 0;            // skip timing/energy
    int profile = 0;               // profile mode (for ncu): launch each config twice, write manifest
    int seed = 1234;
    int validate = 0;              // sensor validation: counter vs sampled, window-length invariance
    std::string windows = "0.25,0.5,1,2,4";
    std::string val_out = "validate.csv";
};

static std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> r;
    std::string cur;
    for (char c : s) {
        if (c == ',') { if (!cur.empty()) r.push_back(cur); cur.clear(); }
        else cur.push_back(c);
    }
    if (!cur.empty()) r.push_back(cur);
    return r;
}

static void usage() {
    printf(
        "layernorm_bench options (all optional):\n"
        "  --regime dram|l2|custom   workload sizing (default dram)\n"
        "  --Ns 768,1024,...         row lengths to sweep\n"
        "  --variants all|0,2,3|L2_block_shfl,...   (see --list)\n"
        "  --blocks 128,256,512      threads per block (powers of two, 32..1024)\n"
        "  --dist normal|wide|offset|zeros|const   input data pattern (wide = N(0,1)*30,\n"
        "                            offset = 100 + N(0,1), stresses var = E[x^2] - mean^2)\n"
        "  --target_mb 128           dram regime: input size (MB)\n"
        "  --l2_frac 0.25            l2 regime: input bytes as fraction of L2\n"
        "  --M rows                  custom regime: number of rows\n"
        "  --window 2.0              seconds per energy window\n"
        "  --trials 5                repeated windows per variant (random order)\n"
        "  --idle 3.0                seconds for idle-power measurement\n"
        "  --cooldown 0.5           seconds between measurements\n"
        "  --warmup 2.0              seconds of warm-up before each window (NVML power lags ~1-2 s)\n"
        "  --graph 1|0               CUDA-graph batched launches\n"
        "  --check 1|0               FP64 correctness check\n"
        "  --check_only 1            correctness only (no timing/energy)\n"
        "  --profile 1               ncu mode: no timing/energy, writes --manifest\n"
        "  --validate 1              sensor validation (counter vs sampled; window sweep --windows 0.25,0.5,1,2,4)\n"
        "  --device 0  --out results.csv  --seed 1234  --list\n");
}

static void list_variants() {
    for (int v = 0; v < LN_COUNT; v++) printf("%d  %s\n", v, ln_variant_name(v));
}

static Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        std::string k = argv[i];
        if (k == "--help" || k == "-h") { usage(); exit(0); }
        if (k == "--list") { list_variants(); exit(0); }
        if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", k.c_str()); exit(1); }
        std::string v = argv[++i];
        if (k == "--regime") a.regime = v;
        else if (k == "--dist") a.dist = v;
        else if (k == "--out") a.out = v;
        else if (k == "--manifest") a.manifest = v;
        else if (k == "--variants") a.variants = v;
        else if (k == "--blocks") a.blocks = v;
        else if (k == "--Ns") a.Ns = v;
        else if (k == "--M") a.M = atoi(v.c_str());
        else if (k == "--target_mb") a.target_mb = atof(v.c_str());
        else if (k == "--l2_frac") a.l2_frac = atof(v.c_str());
        else if (k == "--window") a.window = atof(v.c_str());
        else if (k == "--idle") a.idle = atof(v.c_str());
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
        else if (k == "--validate") a.validate = atoi(v.c_str());
        else if (k == "--windows") a.windows = v;
        else if (k == "--val_out") a.val_out = v;
        else { fprintf(stderr, "unknown option %s\n", k.c_str()); usage(); exit(1); }
    }
    return a;
}

static std::vector<int> parse_variants(const std::string& s) {
    std::vector<int> r;
    if (s == "all") { for (int v = 0; v < LN_COUNT; v++) r.push_back(v); return r; }
    for (auto& t : split(s)) {
        int id = -1;
        if (isdigit((unsigned char)t[0])) id = atoi(t.c_str());
        else for (int v = 0; v < LN_COUNT; v++) if (t == ln_variant_name(v)) id = v;
        if (id < 0 || id >= LN_COUNT) { fprintf(stderr, "bad variant '%s'\n", t.c_str()); exit(1); }
        r.push_back(id);
    }
    return r;
}

// ------------------------------------------------------------------------ correctness
struct Err { double max_abs = 0, mean_abs = 0, max_rel = 0, max_mean_dev = 0; bool nan_found = false; };
struct RowStat { double mean, inv_std; };

static void gen_input(std::vector<float>& x, const std::string& dist, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    if (dist == "zeros") { std::fill(x.begin(), x.end(), 0.f); return; }
    if (dist == "const") { std::fill(x.begin(), x.end(), 1.f); return; }
    const float scale = (dist == "wide") ? 30.f : 1.f;
    // offset: a large mean next to unit variance makes E[x^2] - mean^2 cancel in fp32,
    // which is where the single-pass (sum, sum of squares) variants lose accuracy.
    const float shift = (dist == "offset") ? 100.f : 0.f;
    for (size_t i = 0; i < x.size(); i++) x[i] = shift + nd(rng) * scale;
}

// Two-pass mean and variance in FP64.
static std::vector<RowStat> row_stats(const std::vector<float>& x, int M, int N) {
    std::vector<RowStat> rs(M);
    for (int r = 0; r < M; r++) {
        const float* p = &x[(size_t)r * N];
        double mean = 0;
        for (int c = 0; c < N; c++) mean += p[c];
        mean /= N;
        double var = 0;
        for (int c = 0; c < N; c++) var += (p[c] - mean) * (p[c] - mean);
        var /= N;
        rs[r].mean = mean; rs[r].inv_std = 1.0 / sqrt(var + (double)LN_EPS);
    }
    return rs;
}

// Reference = FP64 LayerNorm of the ORIGINAL fp32 input (so fp16 input quantisation counts as error).
// Outputs are ~N(0,1), so max_rel only counts elements with |ref| >= 1e-2 (relative error
// near zero crossings is meaningless). max_mean_dev = worst |mean of an output row| (ideal 0).
static Err compare(const std::vector<float>& x, const std::vector<RowStat>& rs, const float* got, int M, int N) {
    Err e;
    double sum_abs = 0;
    const double rel_thr = 1e-2;
    for (int r = 0; r < M; r++) {
        const float* p = &x[(size_t)r * N];
        const float* g = got + (size_t)r * N;
        double row_sum = 0;
        for (int c = 0; c < N; c++) {
            double ref = (p[c] - rs[r].mean) * rs[r].inv_std;
            double gv = g[c];
            if (!std::isfinite(gv)) { e.nan_found = true; continue; }
            double a = fabs(gv - ref);
            e.max_abs = std::max(e.max_abs, a);
            sum_abs += a;
            if (fabs(ref) >= rel_thr) e.max_rel = std::max(e.max_rel, a / fabs(ref));
            row_sum += gv;
        }
        e.max_mean_dev = std::max(e.max_mean_dev, fabs(row_sum / N));
    }
    e.mean_abs = sum_abs / ((double)M * N);
    return e;
}

// ----------------------------------------------------------------------------- runner
struct Runner {
    int v, block, M, N, G;
    const void* in; void* out;
    cudaStream_t s;
    cudaGraphExec_t exec = nullptr;
    bool graphed = false;

    void launch_all() { for (int i = 0; i < G; i++) launch_layernorm(v, in, out, M, N, block, s); }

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

// Time-based warm-up: keeps the GPU at the target power for 'seconds' so the (lagging) NVML
// power sensor and the clocks/thermals settle before the measured window starts.
static void warmup(Runner& r, double seconds, int min_batches) {
    const double t = now_s();
    int n = 0;
    while (n < min_batches || now_s() - t < seconds) {
        r.run(); r.run();
        CUDA_CHECK(cudaStreamSynchronize(r.s));
        n += 2;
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

// How many batches (of r.G launches) fill 'window' seconds?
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

struct Cand {
    int v, block;
    Err err;
    bool checked = false;
    std::vector<double> t_us, e_mJ, p_W, mhz, mem, temp;
    unsigned long long thr_or = 0;
};

static const char* CSV_HEADER =
    "gpu,sm,l2_kb,energy_method,regime,dist,variant_id,variant,block,M,N,elem_bytes,bytes_floor,"
    "trials,launches_per_window,graph,time_us,time_us_std,energy_mJ,energy_mJ_std,energy_net_mJ,"
    "power_W,idle_W,sm_mhz,temp_c,eff_bw_GBps,nJ_per_byte,max_abs_err,mean_abs_err,max_rel_err,"
    "max_mean_dev,nan_found,mem_mhz,throttle_mask\n";

// ------------------------------------------------------------------------------ main
int main(int argc, char** argv) {
    Args args = parse(argc, argv);
    const std::vector<int> variants = parse_variants(args.variants);
    std::vector<int> blocks, Ns;
    for (auto& b : split(args.blocks)) blocks.push_back(atoi(b.c_str()));
    for (auto& n : split(args.Ns)) Ns.push_back(atoi(n.c_str()));

    CUDA_CHECK(cudaSetDevice(args.device));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, args.device));
    char bus[64];
    CUDA_CHECK(cudaDeviceGetPCIBusId(bus, sizeof(bus), args.device));
    printf("GPU: %s (sm_%d%d), L2 = %d KB, SMs = %d\n", prop.name, prop.major, prop.minor,
           prop.l2CacheSize / 1024, prop.multiProcessorCount);

    const bool want_energy = !(args.check_only || args.profile);  // validate mode also needs it
    EnergyMeter em;
    double idle_W = NAN;
    if (want_energy) {
        if (!em.init(bus)) {
            fprintf(stderr, "WARNING: NVML unavailable -> time-only run (energy columns = nan)\n");
        } else {
            printf("Energy method: %s\n", em.method.c_str());
            if (!em.has_counter)
                printf("  (no hardware energy counter on this GPU: integrating NVML power samples; "
                       "keep --window >= 2)\n");
            printf("Measuring idle power for %.1f s ...\n", args.idle);
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            em.begin();
            std::this_thread::sleep_for(std::chrono::milliseconds((int)(args.idle * 1000)));
            double e = em.end_mJ();
            idle_W = e / (args.idle * 1000.0);
            printf("Idle power: %.2f W\n", idle_W);
        }
    }
    const bool use_em = want_energy && em.ok;

    FILE* csv = nullptr;
    FILE* man = nullptr;
    if (args.profile) {
        man = fopen(args.manifest.c_str(), "w");
        fprintf(man, "launch_idx,variant_id,variant,block,M,N,measured\n");
    } else if (!args.validate) {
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
    int launch_idx = 0;

    for (int N : Ns) {
        // ---- workload size
        long long M_ll;
        if (args.regime == "dram")
            M_ll = (long long)ceil(args.target_mb * 1e6 / ((double)N * 4.0));
        else if (args.regime == "l2")
            M_ll = (long long)floor(args.l2_frac * prop.l2CacheSize / ((double)N * 4.0));
        else
            M_ll = args.M;
        if (M_ll < 1) M_ll = 1;
        const int M = (int)M_ll;
        const size_t elems = (size_t)M * N;
        printf("\n=== regime=%s dist=%s  M=%d N=%d  (input %.2f MB) ===\n", args.regime.c_str(),
               args.dist.c_str(), M, N, elems * 4.0 / 1e6);

        // ---- candidates
        std::vector<std::unique_ptr<Cand>> cands;
        bool any_fp16 = false;
        for (int v : variants)
            for (int b : blocks) {
                if (!ln_variant_supported(v, M, N, b)) {
                    printf("  skip %-16s block=%-4d (unsupported for N=%d)\n", ln_variant_name(v), b, N);
                    continue;
                }
                std::unique_ptr<Cand> c(new Cand());
                c->v = v; c->block = b;
                cands.push_back(std::move(c));
                if (ln_variant_is_fp16(v)) any_fp16 = true;
            }
        if (cands.empty()) continue;

        // ---- data
        std::vector<float> h_x(elems);
        gen_input(h_x, args.dist, args.seed + N);
        std::vector<RowStat> rs;
        if (args.check && !args.profile) rs = row_stats(h_x, M, N);

        float *d_in = nullptr, *d_out = nullptr;
        __half *d_in_h = nullptr, *d_out_h = nullptr;
        CUDA_CHECK(cudaMalloc(&d_in, elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, elems * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_in, h_x.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        if (any_fp16) {
            std::vector<__half> h_h(elems);
            for (size_t i = 0; i < elems; i++) h_h[i] = __float2half(h_x[i]);
            CUDA_CHECK(cudaMalloc(&d_in_h, elems * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&d_out_h, elems * sizeof(__half)));
            CUDA_CHECK(cudaMemcpy(d_in_h, h_h.data(), elems * sizeof(__half), cudaMemcpyHostToDevice));
        }
        auto in_ptr = [&](int v) -> const void* { return ln_variant_is_fp16(v) ? (const void*)d_in_h : (const void*)d_in; };
        auto out_ptr = [&](int v) -> void* { return ln_variant_is_fp16(v) ? (void*)d_out_h : (void*)d_out; };

        // ---- profile mode: launch each config twice (second one is the measured/warm one)
        if (args.profile) {
            for (auto& c : cands)
                for (int rep = 0; rep < 2; rep++) {
                    fprintf(man, "%d,%d,%s,%d,%d,%d,%d\n", launch_idx++, c->v, ln_variant_name(c->v), c->block,
                            M, N, rep);
                    launch_layernorm(c->v, in_ptr(c->v), out_ptr(c->v), M, N, c->block, 0);
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaDeviceSynchronize());
                }
            fflush(man);
            cudaFree(d_in); cudaFree(d_out);
            if (d_in_h) { cudaFree(d_in_h); cudaFree(d_out_h); }
            continue;
        }

        // ---- sensor validation mode: counter vs sampled power, across window lengths
        if (args.validate) {
            if (!em.ok) { fprintf(stderr, "validate needs NVML\n"); return 1; }
            std::vector<double> wins;
            for (auto& w : split(args.windows)) wins.push_back(atof(w.c_str()));
            FILE* t = fopen(args.val_out.c_str(), "r");
            bool vexists = false;
            if (t) { fseek(t, 0, SEEK_END); vexists = ftell(t) > 0; fclose(t); }
            FILE* vf = fopen(args.val_out.c_str(), "a");
            if (!vexists)
                fputs("gpu,has_counter,regime,dist,variant,block,M,N,window_s,trial,launches,time_us,"
                      "e_counter_mJ,e_sampled_mJ,ratio_sampled_over_counter,sm_mhz,mem_mhz,temp_c,throttle_mask\n", vf);
            for (auto& c : cands) {
                Runner r;
                r.v = c->v; r.block = c->block; r.M = M; r.N = N; r.G = args.G;
                r.in = in_ptr(c->v); r.out = out_ptr(c->v); r.s = stream;
                r.build(args.graph != 0);
                // calibrate against a fixed 1 s window to get the per-batch time
                const double per_batch_s = args.window / (double)calib_batches(r, args.window, ea, eb);
                for (double w : wins) {
                    const int nb = (int)std::max(3.0, ceil(w / per_batch_s));
                    for (int tr = 0; tr < args.trials; tr++) {
                        std::this_thread::sleep_for(std::chrono::milliseconds((int)(args.cooldown * 1000)));
                        warmup(r, args.warmup, 2);
                        em.begin();
                        if (em.has_counter) em.begin_sampled();
                        CUDA_CHECK(cudaEventRecord(ea, stream));
                        for (int i = 0; i < nb; i++) r.run();
                        CUDA_CHECK(cudaEventRecord(eb, stream));
                        CUDA_CHECK(cudaEventSynchronize(eb));
                        double e_c = em.has_counter ? em.end_mJ() : NAN;
                        double e_s = em.has_counter ? em.end_sampled_mJ() : em.end_mJ();
                        float ms = 0;
                        CUDA_CHECK(cudaEventElapsedTime(&ms, ea, eb));
                        const double launches = (double)nb * args.G;
                        fprintf(vf, "\"%s\",%d,%s,%s,%s,%d,%d,%d,%.3f,%d,%.0f,%.6g,%.6g,%.6g,%.6g,%u,%u,%u,%llu\n", prop.name,
                                (int)em.has_counter, args.regime.c_str(), args.dist.c_str(), ln_variant_name(c->v),
                                c->block, M, N, w, tr, launches, ms * 1000.0 / launches, e_c / launches,
                                e_s / launches, e_s / e_c, em.sm_mhz(), em.mem_mhz(), em.temp_c(),
                                em.throttle_mask());
                        fflush(vf);
                        printf("  validate %-14s w=%.2fs trial %d: counter=%.5g sampled=%.5g mJ/launch (ratio %.3f)\n",
                               ln_variant_name(c->v), w, tr, e_c / launches, e_s / launches, e_s / e_c);
                    }
                }
            }
            fclose(vf);
            cudaFree(d_in); cudaFree(d_out);
            if (d_in_h) { cudaFree(d_in_h); cudaFree(d_out_h); }
            continue;
        }

        // ---- correctness
        if (args.check) {
            std::vector<float> got(elems);
            std::vector<__half> got_h;
            if (any_fp16) got_h.resize(elems);
            for (auto& c : cands) {
                if (ln_variant_is_fp16(c->v)) CUDA_CHECK(cudaMemset(d_out_h, 0xFF, elems * sizeof(__half)));
                else CUDA_CHECK(cudaMemset(d_out, 0xFF, elems * sizeof(float)));  // NaN pattern
                launch_layernorm(c->v, in_ptr(c->v), out_ptr(c->v), M, N, c->block, stream);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaStreamSynchronize(stream));
                if (ln_variant_is_fp16(c->v)) {
                    CUDA_CHECK(cudaMemcpy(got_h.data(), d_out_h, elems * sizeof(__half), cudaMemcpyDeviceToHost));
                    for (size_t i = 0; i < elems; i++) got[i] = __half2float(got_h[i]);
                } else {
                    CUDA_CHECK(cudaMemcpy(got.data(), d_out, elems * sizeof(float), cudaMemcpyDeviceToHost));
                }
                c->err = compare(h_x, rs, got.data(), M, N);
                c->checked = true;
                printf("  check %-16s block=%-4d max_abs=%.3e mean_abs=%.3e max_rel=%.3e mean_dev=%.3e%s\n",
                       ln_variant_name(c->v), c->block, c->err.max_abs, c->err.mean_abs, c->err.max_rel,
                       c->err.max_mean_dev, c->err.nan_found ? "  NaN/Inf FOUND" : "");
            }
        }

        // ---- timing / energy
        std::vector<int> n_batches(cands.size(), 0);
        std::vector<std::unique_ptr<Runner>> runners;
        bool graphed_all = true;
        if (!args.check_only) {
            for (size_t i = 0; i < cands.size(); i++) {
                std::unique_ptr<Runner> r(new Runner());
                r->v = cands[i]->v; r->block = cands[i]->block; r->M = M; r->N = N; r->G = args.G;
                r->in = in_ptr(r->v); r->out = out_ptr(r->v); r->s = stream;
                r->build(args.graph != 0);
                graphed_all = graphed_all && r->graphed;
                n_batches[i] = calib_batches(*r, args.window, ea, eb);
                runners.push_back(std::move(r));
            }
            std::vector<size_t> order(cands.size());
            for (size_t i = 0; i < order.size(); i++) order[i] = i;
            for (int t = 0; t < args.trials; t++) {
                std::shuffle(order.begin(), order.end(), shuffler);
                for (size_t idx : order) {
                    std::this_thread::sleep_for(std::chrono::milliseconds((int)(args.cooldown * 1000)));
                    Meas m = measure(*runners[idx], em, use_em, n_batches[idx], args.warmup, ea, eb);
                    Cand& c = *cands[idx];
                    c.t_us.push_back(m.t_us); c.e_mJ.push_back(m.e_mJ); c.p_W.push_back(m.p_W);
                    c.mhz.push_back(m.mhz); c.mem.push_back(m.mem); c.temp.push_back(m.temp); c.thr_or |= m.thr;
                }
                printf("  trial %d/%d done\n", t + 1, args.trials);
            }
        }

        // ---- report + CSV
        printf("\n  %-16s %5s %10s %12s %12s %9s %8s %9s\n", "variant", "block", "time_us", "energy_mJ",
               "net_mJ", "power_W", "BW_GB/s", "nJ/byte");
        for (size_t ci = 0; ci < cands.size(); ci++) {
            Cand* c = cands[ci].get();
            const int eb_ = ln_variant_is_fp16(c->v) ? 2 : 4;
            const double bytes_floor = 2.0 * (double)elems * eb_;
            double t, ts, e, es, p, ps, mh, mhs, tp, tps, mm, mms;
            mean_std(c->t_us, t, ts); mean_std(c->e_mJ, e, es); mean_std(c->p_W, p, ps);
            mean_std(c->mhz, mh, mhs); mean_std(c->temp, tp, tps); mean_std(c->mem, mm, mms);
            const double net = e - idle_W * t * 1e-3;       // W * us = uJ -> *1e-3 = mJ
            const double bw = bytes_floor / (t * 1e-6) / 1e9;
            const double njb = net * 1e6 / bytes_floor;
            const long long launches = args.check_only ? 0 : (long long)n_batches[ci] * args.G;
            printf("  %-16s %5d %10.2f %12.4f %12.4f %9.1f %8.1f %9.4f\n", ln_variant_name(c->v), c->block, t, e,
                   net, p, bw, njb);
            fprintf(csv, "\"%s\",%d%d,%d,%s,%s,%s,%d,%s,%d,%d,%d,%d,%.0f,", prop.name, prop.major, prop.minor,
                    prop.l2CacheSize / 1024, use_em ? em.method.c_str() : "none", args.regime.c_str(),
                    args.dist.c_str(), c->v, ln_variant_name(c->v), c->block, M, N, eb_, bytes_floor);
            fprintf(csv, "%d,%lld,%d,", args.trials, launches, (int)graphed_all);
            fprintf(csv, "%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.0f,%.0f,%.6g,%.6g,", t, ts, e, es, net, p, idle_W,
                    mh, tp, bw, njb);
            fprintf(csv, "%.6g,%.6g,%.6g,%.6g,%d,%.0f,%llu\n", c->checked ? c->err.max_abs : NAN,
                    c->checked ? c->err.mean_abs : NAN, c->checked ? c->err.max_rel : NAN,
                    c->checked ? c->err.max_mean_dev : NAN, (int)c->err.nan_found, mm, c->thr_or);

        }
        if (csv) fflush(csv);

        cudaFree(d_in); cudaFree(d_out);
        if (d_in_h) { cudaFree(d_in_h); cudaFree(d_out_h); }
    }

    if (csv) fclose(csv);
    if (man) fclose(man);
    printf("\nDone. %s\n", args.profile ? args.manifest.c_str() : args.out.c_str());
    return 0;
}
