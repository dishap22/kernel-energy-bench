// Attention energy/performance benchmark harness (same protocol as the softmax harness).
//   * correctness of every (variant, block) vs an FP64 reference on sampled query rows
//   * energy + time per call via NVML (counter or sampled power), many calls per window,
//     CUDA-graph batched launches, randomised variant order across trials
//   * CSV output (one row per variant/block/shape), plus a profile mode for Nsight Compute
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
#include <cuda_fp16.h>

#include "common.cuh"
#include "kernels.cuh"
#include "energy.cuh"

// ------------------------------------------------------------------------------ args
struct Args {
    std::string dist = "normal";   // normal | peaked (Q x 4: sharper softmax, more online rescales)
    std::string out = "results.csv";
    std::string manifest = "profile_manifest.csv";
    std::string variants = "all";
    std::string blocks = "128";    // only used by the tunable variants (A3, A4)
    std::string Ns = "512,1024,2048,4096,8192";
    int D = 64;
    int H = 32;
    int B = 4;                     // 0 = derive from --tokens instead
    long long tokens = 16384;      // with --B 0: B = tokens / N  (fixed total tokens per call)
    int causal = 0;                // 1 = causal mask, work above the diagonal skipped (plan step K5)
    double ws_max_gb = 20.0;       // skip unfused variants whose N x N fp16 score matrix exceeds this
    double window = 2.0;
    double idle = 3.0;
    double cooldown = 0.5;
    double warmup = 2.0;
    int trials = 5;
    int device = 0;
    int graph = 1;
    int G = 20;                    // max launches per graph batch (fewer for slow variants)
    int check = 1;
    int check_rows = 64;           // query rows checked per checked head (first, last + evenly spaced)
    int check_only = 0;
    int profile = 0;
    int seed = 1234;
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
        "attention_bench options (all optional):\n"
        "  --Ns 512,1024,...         sequence lengths to sweep (multiples of 64)\n"
        "  --D 64|128                head dimension\n"
        "  --B 4  --H 32             batch and heads\n"
        "  --B 0 --tokens 16384      derive the batch from a fixed token count: B = tokens / N\n"
        "  --causal 0|1              causal mask (tiles above the diagonal skipped)\n"
        "  --variants all|0,3,7|A7_mma_regs,...   (see --list)\n"
        "  --blocks 64,128           threads per block for A3/A4 (others use a fixed block)\n"
        "  --dist normal|peaked      input data (peaked = Q x 4)\n"
        "  --ws_max_gb 20            skip unfused variants whose score matrix is larger\n"
        "  --window 2.0  --trials 5  --idle 3.0  --cooldown 0.5  --warmup 2.0\n"
        "  --graph 1|0  --G 20       CUDA-graph batches of up to G calls\n"
        "  --check 1|0  --check_rows 64   FP64 check on sampled rows\n"
        "  --check_only 1            correctness only (no timing/energy)\n"
        "  --profile 1               ncu mode: no timing/energy, writes --manifest\n"
        "  --device 0  --out results.csv  --seed 1234  --list\n");
}

static void list_variants() {
    for (int v = 0; v < V_COUNT; v++)
        printf("%d  %-18s %-3s %d kernel(s)  %s\n", v, variant_name(v), variant_plan_step(v), variant_kernels(v),
               variant_block_tunable(v) ? "block from --blocks" : "fixed block");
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
        else if (k == "--Ns") a.Ns = v;
        else if (k == "--D") a.D = atoi(v.c_str());
        else if (k == "--H") a.H = atoi(v.c_str());
        else if (k == "--B") a.B = atoi(v.c_str());
        else if (k == "--tokens") a.tokens = atoll(v.c_str());
        else if (k == "--causal") a.causal = atoi(v.c_str());
        else if (k == "--ws_max_gb") a.ws_max_gb = atof(v.c_str());
        else if (k == "--window") a.window = atof(v.c_str());
        else if (k == "--idle") a.idle = atof(v.c_str());
        else if (k == "--cooldown") a.cooldown = atof(v.c_str());
        else if (k == "--warmup") a.warmup = atof(v.c_str());
        else if (k == "--trials") a.trials = atoi(v.c_str());
        else if (k == "--device") a.device = atoi(v.c_str());
        else if (k == "--graph") a.graph = atoi(v.c_str());
        else if (k == "--G") a.G = atoi(v.c_str());
        else if (k == "--check") a.check = atoi(v.c_str());
        else if (k == "--check_rows") a.check_rows = atoi(v.c_str());
        else if (k == "--check_only") a.check_only = atoi(v.c_str());
        else if (k == "--profile") a.profile = atoi(v.c_str());
        else if (k == "--seed") a.seed = atoi(v.c_str());
        else { fprintf(stderr, "unknown option %s\n", k.c_str()); usage(); exit(1); }
    }
    return a;
}

static std::vector<int> parse_variants(const std::string& s) {
    std::vector<int> r;
    if (s == "all") { for (int v = 0; v < V_COUNT; v++) r.push_back(v); return r; }
    for (auto& t : split(s)) {
        int id = -1;
        if (isdigit((unsigned char)t[0])) id = atoi(t.c_str());
        else for (int v = 0; v < V_COUNT; v++) if (t == variant_name(v)) id = v;
        if (id < 0 || id >= V_COUNT) { fprintf(stderr, "bad variant '%s'\n", t.c_str()); exit(1); }
        r.push_back(id);
    }
    return r;
}

// ------------------------------------------------------------------------ correctness
// Reference = FP64 attention of the ORIGINAL fp32 values before fp16 rounding (so the fp16 input
// quantisation counts as error, as in the softmax S8 check),
// on a sample of query rows of the first and last head.
struct Err { double max_abs = 0, mean_abs = 0, max_rel = 0; bool nan_found = false, pass = true; };

struct RefRows {
    std::vector<int> heads, rows;   // checked (bh, i) pairs
    std::vector<double> o;          // [pair][D]
};

static RefRows make_reference(const std::vector<float>& Q, const std::vector<float>& K, const std::vector<float>& V,
                              int BH, int N, int D, int n_rows, int causal) {
    RefRows R;
    std::vector<int> hs = {0};
    if (BH > 1) hs.push_back(BH - 1);
    const int nr = std::min(N, std::max(2, n_rows));
    for (int h : hs)
        for (int k = 0; k < nr; k++) {
            R.heads.push_back(h);
            R.rows.push_back((int)((long long)k * (N - 1) / (nr - 1)));
        }
    R.o.resize(R.heads.size() * D);
    const double scale = 1.0 / sqrt((double)D);
    std::vector<double> s(N);
    for (size_t p = 0; p < R.heads.size(); p++) {
        const size_t bh = R.heads[p];
        const float* q = &Q[(bh * N + R.rows[p]) * D];
        const int len = causal ? R.rows[p] + 1 : N;
        double mx = -INFINITY;
        for (int j = 0; j < len; j++) {
            const float* k = &K[(bh * N + j) * D];
            double acc = 0;
            for (int d = 0; d < D; d++) acc += (double)q[d] * k[d];
            s[j] = acc * scale;
            mx = std::max(mx, s[j]);
        }
        double sum = 0;
        for (int j = 0; j < len; j++) { s[j] = exp(s[j] - mx); sum += s[j]; }
        for (int d = 0; d < D; d++) {
            double acc = 0;
            for (int j = 0; j < len; j++) acc += s[j] * V[(bh * N + j) * D + d];
            R.o[p * D + d] = acc / sum;
        }
    }
    return R;
}

// pass = every checked element within 1e-2 + 1e-2*|ref| (the fp16 tolerance of the reference
// FlashAttention-from-scratch repo). max_rel = max_abs / max|ref|.
static Err compare(const RefRows& R, const float* got, int N, int D) {
    Err e;
    const double tol = 1e-2;
    double sum_abs = 0, max_ref = 0;
    for (size_t p = 0; p < R.heads.size(); p++) {
        const float* g = got + ((size_t)R.heads[p] * N + R.rows[p]) * D;
        for (int d = 0; d < D; d++) {
            const double ref = R.o[p * D + d], gv = g[d];
            max_ref = std::max(max_ref, fabs(ref));
            if (!std::isfinite(gv)) { e.nan_found = true; e.pass = false; continue; }
            const double a = fabs(gv - ref);
            e.max_abs = std::max(e.max_abs, a);
            sum_abs += a;
            if (a > tol + tol * fabs(ref)) e.pass = false;
        }
    }
    e.mean_abs = sum_abs / ((double)R.heads.size() * D);
    e.max_rel = max_ref > 0 ? e.max_abs / max_ref : NAN;
    return e;
}

// ----------------------------------------------------------------------------- runner
struct Bufs { const void *q, *k, *v; void *o, *ws; };

struct Runner {
    int v, block, BH, N, D, G, causal;
    Bufs b;
    cudaStream_t s;
    cudaGraphExec_t exec = nullptr;
    bool graphed = false;

    void launch_all() { for (int i = 0; i < G; i++) launch_attention(v, b.q, b.k, b.v, b.o, b.ws, BH, N, D, block, causal, s); }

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
static double single_call_ms(int v, const Bufs& b, int BH, int N, int D, int block, int causal, cudaStream_t s,
                             cudaEvent_t ea, cudaEvent_t eb) {
    launch_attention(v, b.q, b.k, b.v, b.o, b.ws, BH, N, D, block, causal, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaEventRecord(ea, s));
    launch_attention(v, b.q, b.k, b.v, b.o, b.ws, BH, N, D, block, causal, s);
    CUDA_CHECK(cudaEventRecord(eb, s));
    CUDA_CHECK(cudaEventSynchronize(eb));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ea, eb));
    return ms;
}

struct Cand {
    int v, block;
    Err err;
    bool checked = false;
    int G = 1;
    std::vector<double> t_us, e_mJ, p_W, mhz, mem, temp;
    unsigned long long thr_or = 0;
};

static const char* CSV_HEADER =
    "gpu,sm,l2_kb,energy_method,dist,variant_id,variant,block,B,H,N,D,elem_bytes,flops,bytes_min,bytes_S,"
    "kernels,trials,launches_per_window,graph,time_us,time_us_std,energy_mJ,energy_mJ_std,energy_net_mJ,"
    "power_W,idle_W,sm_mhz,temp_c,tflops,gflop_per_J,pJ_per_flop_net,max_abs_err,mean_abs_err,max_rel_err,"
    "pass,nan_found,mem_mhz,throttle_mask,causal,plan_step\n";

// ------------------------------------------------------------------------------ main
int main(int argc, char** argv) {
    Args args = parse(argc, argv);
    const std::vector<int> variants = parse_variants(args.variants);
    std::vector<int> blocks, Ns;
    for (auto& b : split(args.blocks)) blocks.push_back(atoi(b.c_str()));
    for (auto& n : split(args.Ns)) Ns.push_back(atoi(n.c_str()));
    const int D = args.D;

    CUDA_CHECK(cudaSetDevice(args.device));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, args.device));
    char bus[64];
    CUDA_CHECK(cudaDeviceGetPCIBusId(bus, sizeof(bus), args.device));
    printf("GPU: %s (sm_%d%d), L2 = %d KB, SMs = %d\n", prop.name, prop.major, prop.minor,
           prop.l2CacheSize / 1024, prop.multiProcessorCount);

    const bool want_energy = !(args.check_only || args.profile);
    EnergyMeter em;
    double idle_W = NAN;
    if (want_energy) {
        if (!em.init(bus)) {
            fprintf(stderr, "WARNING: NVML unavailable -> time-only run (energy columns = nan)\n");
        } else {
            printf("Energy method: %s\n", em.method.c_str());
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
        fprintf(man, "call_idx,first_kernel_idx,n_kernels,variant_id,variant,block,B,H,N,D,causal,measured\n");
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
    int call_idx = 0, kernel_idx = 0;

    for (int N : Ns) {
        const int B = args.B > 0 ? args.B : (int)std::max(1LL, args.tokens / N);
        const int H = args.H, BH = B * H;
        const int causal = args.causal;
        const size_t elems = (size_t)BH * N * D;
        // useful FLOPs (QK^T + PV, 2 per multiply-add); causal only counts keys j <= i
        const double flops = causal ? 2.0 * BH * (double)N * (N + 1) * D : 4.0 * BH * (double)N * N * D;
        printf("\n=== dist=%s %s  B=%d H=%d N=%d D=%d  (Q/K/V/O %.1f MB each in fp16, %.2f GFLOP) ===\n",
               args.dist.c_str(), causal ? "causal" : "full", B, H, N, D, elems * 2.0 / 1e6, flops / 1e9);

        // ---- candidates
        std::vector<std::unique_ptr<Cand>> cands;
        size_t ws_bytes = 0;
        for (int v : variants) {
            std::vector<int> bl = variant_block_tunable(v) ? blocks : std::vector<int>{variant_fixed_block(v)};
            for (int b : bl) {
                const size_t ws = variant_workspace_bytes(v, BH, N, D);
                if (ws > args.ws_max_gb * 1e9) {
                    printf("  skip %-18s block=%-4d (score matrix %.1f GB > --ws_max_gb)\n", variant_name(v), b, ws / 1e9);
                    continue;
                }
                if (!variant_supported(v, BH, N, D, b)) {
                    printf("  skip %-18s block=%-4d (unsupported for N=%d D=%d on this GPU)\n", variant_name(v), b, N, D);
                    continue;
                }
                std::unique_ptr<Cand> c(new Cand());
                c->v = v; c->block = b;
                cands.push_back(std::move(c));
                ws_bytes = std::max(ws_bytes, ws);
            }
        }
        if (cands.empty()) continue;

        // ---- data: Q, K, V ~ N(0,1) (Q x 4 for 'peaked')
        std::vector<float> hq(elems), hk(elems), hv(elems);
        {
            std::mt19937 rng(args.seed + N);
            std::normal_distribution<float> nd(0.f, 1.f);
            const float qs = args.dist == "peaked" ? 4.f : 1.f;
            for (size_t i = 0; i < elems; i++) hq[i] = nd(rng) * qs;
            for (size_t i = 0; i < elems; i++) hk[i] = nd(rng);
            for (size_t i = 0; i < elems; i++) hv[i] = nd(rng);
        }
        RefRows ref;
        if (args.check && !args.profile) ref = make_reference(hq, hk, hv, BH, N, D, args.check_rows, causal);

        __half *hq_d = nullptr, *hk_d = nullptr, *hv_d = nullptr, *hout = nullptr;
        void* d_ws = nullptr;
        {
            std::vector<__half> t(elems);
            CUDA_CHECK(cudaMalloc(&hq_d, elems * 2)); CUDA_CHECK(cudaMalloc(&hk_d, elems * 2));
            CUDA_CHECK(cudaMalloc(&hv_d, elems * 2)); CUDA_CHECK(cudaMalloc(&hout, elems * 2));
            for (size_t i = 0; i < elems; i++) t[i] = __float2half(hq[i]);
            CUDA_CHECK(cudaMemcpy(hq_d, t.data(), elems * 2, cudaMemcpyHostToDevice));
            for (size_t i = 0; i < elems; i++) t[i] = __float2half(hk[i]);
            CUDA_CHECK(cudaMemcpy(hk_d, t.data(), elems * 2, cudaMemcpyHostToDevice));
            for (size_t i = 0; i < elems; i++) t[i] = __float2half(hv[i]);
            CUDA_CHECK(cudaMemcpy(hv_d, t.data(), elems * 2, cudaMemcpyHostToDevice));
        }
        if (ws_bytes) CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
        auto bufs = [&](int) -> Bufs {
            Bufs b;
            b.q = hq_d; b.k = hk_d; b.v = hv_d; b.o = hout;
            b.ws = d_ws;
            return b;
        };
        auto free_all = [&] {
            cudaFree(hq_d); cudaFree(hk_d); cudaFree(hv_d); cudaFree(hout);
            cudaFree(d_ws);
        };

        // ---- profile mode: each config twice (second = measured/warm); one manifest row per call
        if (args.profile) {
            for (auto& c : cands)
                for (int rep = 0; rep < 2; rep++) {
                    fprintf(man, "%d,%d,%d,%d,%s,%d,%d,%d,%d,%d,%d,%d\n", call_idx++, kernel_idx, variant_kernels(c->v),
                            c->v, variant_name(c->v), c->block, B, H, N, D, causal, rep);
                    kernel_idx += variant_kernels(c->v);
                    Bufs b = bufs(c->v);
                    launch_attention(c->v, b.q, b.k, b.v, b.o, b.ws, BH, N, D, c->block, causal, 0);
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaDeviceSynchronize());
                }
            fflush(man);
            free_all();
            continue;
        }

        // ---- correctness
        if (args.check) {
            std::vector<float> got(elems);
            std::vector<__half> got_h(elems);
            for (auto& c : cands) {
                Bufs b = bufs(c->v);
                CUDA_CHECK(cudaMemset(b.o, 0xFF, elems * 2));  // NaN pattern
                launch_attention(c->v, b.q, b.k, b.v, b.o, b.ws, BH, N, D, c->block, causal, stream);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(got_h.data(), b.o, elems * 2, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < elems; i++) got[i] = __half2float(got_h[i]);
                c->err = compare(ref, got.data(), N, D);
                c->checked = true;
                printf("  check %-18s block=%-4d max_abs=%.3e mean_abs=%.3e max_rel=%.3e  %s%s\n", variant_name(c->v),
                       c->block, c->err.max_abs, c->err.mean_abs, c->err.max_rel, c->err.pass ? "PASS" : "FAIL",
                       c->err.nan_found ? "  NaN/Inf FOUND" : "");
            }
        }

        // ---- timing / energy
        std::vector<int> n_batches(cands.size(), 0);
        std::vector<std::unique_ptr<Runner>> runners;
        bool graphed_all = true;
        if (!args.check_only) {
            for (size_t i = 0; i < cands.size(); i++) {
                Cand& c = *cands[i];
                const double ms = single_call_ms(c.v, bufs(c.v), BH, N, D, c.block, causal, stream, ea, eb);
                c.G = (int)std::max(1.0, std::min((double)args.G, floor(20.0 / std::max(ms, 1e-3))));  // ~20 ms batches
                std::unique_ptr<Runner> r(new Runner());
                r->v = c.v; r->block = c.block; r->BH = BH; r->N = N; r->D = D; r->G = c.G; r->causal = causal;
                r->b = bufs(c.v); r->s = stream;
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
        printf("\n  %-18s %5s %12s %12s %12s %8s %8s %9s\n", "variant", "block", "time_us", "energy_mJ", "net_mJ",
               "power_W", "TFLOP/s", "pJ/flop");
        for (size_t ci = 0; ci < cands.size(); ci++) {
            Cand* c = cands[ci].get();
            const int eb_ = 2;
            const double bytes_min = 4.0 * (double)elems * eb_;
            // ideal score-matrix traffic of the unfused rungs: S written, read + P written, read (fp16);
            // causal touches about half
            const double bytes_S =
                variant_workspace_bytes(c->v, BH, N, D) ? 4.0 * BH * (double)N * N * eb_ * (causal ? 0.5 : 1.0) : 0;
            double t, ts, e, es, p, ps, mh, mhs, tp, tps, mm, mms;
            mean_std(c->t_us, t, ts); mean_std(c->e_mJ, e, es); mean_std(c->p_W, p, ps);
            mean_std(c->mhz, mh, mhs); mean_std(c->temp, tp, tps); mean_std(c->mem, mm, mms);
            const double net = e - idle_W * t * 1e-3;
            const double tflops = flops / (t * 1e-6) / 1e12;
            const double gfj = flops / (e * 1e-3) / 1e9;
            const double pjf = net * 1e9 / flops;
            const long long launches = args.check_only ? 0 : (long long)n_batches[ci] * c->G;
            printf("  %-18s %5d %12.1f %12.4f %12.4f %8.1f %8.2f %9.3f\n", variant_name(c->v), c->block, t, e, net, p,
                   tflops, pjf);
            fprintf(csv, "\"%s\",%d%d,%d,%s,%s,%d,%s,%d,%d,%d,%d,%d,%d,%.0f,%.0f,%.0f,%d,", prop.name, prop.major,
                    prop.minor, prop.l2CacheSize / 1024, use_em ? em.method.c_str() : "none", args.dist.c_str(), c->v,
                    variant_name(c->v), c->block, B, H, N, D, eb_, flops, bytes_min, bytes_S, variant_kernels(c->v));
            fprintf(csv, "%d,%lld,%d,", args.trials, launches, (int)graphed_all);
            fprintf(csv, "%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.0f,%.0f,%.6g,%.6g,%.6g,", t, ts, e, es, net, p, idle_W,
                    mh, tp, tflops, gfj, pjf);
            fprintf(csv, "%.6g,%.6g,%.6g,%d,%d,%.0f,%llu,%d,%s\n", c->checked ? c->err.max_abs : NAN,
                    c->checked ? c->err.mean_abs : NAN, c->checked ? c->err.max_rel : NAN,
                    c->checked ? (int)c->err.pass : -1, (int)c->err.nan_found, mm, c->thr_or, causal,
                    variant_plan_step(c->v));
        }
        if (csv) fflush(csv);
        free_all();
    }

    if (csv) fclose(csv);
    if (man) fclose(man);
    printf("\nDone. %s\n", args.profile ? args.manifest.c_str() : args.out.c_str());
    return 0;
}
