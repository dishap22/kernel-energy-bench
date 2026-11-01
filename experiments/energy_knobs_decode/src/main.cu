// SM-count sweep for memory-bound row ops: time and NVML energy when the same work runs on k SMs.
//   build/smthrottle                                   # copy, softmax, layernorm at 16384 x 4096 fp16
//   build/smthrottle --ops softmax --sms 16,32,64,all --trials 3
// Same energy protocol as the softmax/attention harnesses: idle power first, a warmup, then
// ~1.5 s windows per config, configs shuffled inside each trial, net = energy - idle_W * time.
#include "common.cuh"
#include "energy.cuh"
#include "kernels.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

struct Args {
    std::string ops = "copy,softmax,layernorm,add,add_layernorm", sms = "8,16,24,32,48,64,80,96,112,128,all", out = "results_sm.csv";
    int M = 16384, N = 4096, trials = 5, device = 0, native = 1, lock = 0, check = 1;
    double window = 1.5, warmup = 2.0, idle = 3.0, cooldown = 0.2;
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
        if (k == "--ops") a.ops = v;
        else if (k == "--sms") a.sms = v;
        else if (k == "--out") a.out = v;
        else if (k == "--M") a.M = atoi(v.c_str());
        else if (k == "--N") a.N = atoi(v.c_str());
        else if (k == "--trials") a.trials = atoi(v.c_str());
        else if (k == "--device") a.device = atoi(v.c_str());
        else if (k == "--native") a.native = atoi(v.c_str());
        else if (k == "--lock") a.lock = atoi(v.c_str());
        else if (k == "--check") a.check = atoi(v.c_str());
        else if (k == "--window") a.window = atof(v.c_str());
        else if (k == "--warmup") a.warmup = atof(v.c_str());
        else if (k == "--idle") a.idle = atof(v.c_str());
        else if (k == "--cooldown") a.cooldown = atof(v.c_str());
        else { fprintf(stderr, "unknown arg %s\n", k.c_str()); exit(1); }
    }
    return a;
}

// h = x + r rounded to fp16, the way the add kernels store it
static std::vector<__half> add_row(const std::vector<__half>& x, const std::vector<__half>& rs, int row, int N) {
    std::vector<__half> h(N);
    for (int i = 0; i < N; i++)
        h[i] = __float2half(__half2float(x[(size_t)row * N + i]) + __half2float(rs[(size_t)row * N + i]));
    return h;
}

static double ref(int op, const std::vector<__half>& x, const std::vector<__half>& rs, const std::vector<__half>& g,
                  const std::vector<__half>& b, int row, int N, int j) {
    std::vector<__half> tmp;
    const __half* r = &x[(size_t)row * N];
    if (op == OP_ADD || op == OP_ADD_LN) { tmp = add_row(x, rs, row, N); r = tmp.data(); }
    if (op == OP_COPY || op == OP_ADD) return __half2float(r[j]);
    if (op == OP_SOFTMAX) {
        double m = -1e300, s = 0;
        for (int i = 0; i < N; i++) m = std::max(m, (double)__half2float(r[i]));
        for (int i = 0; i < N; i++) s += std::exp(__half2float(r[i]) - m);
        return std::exp(__half2float(r[j]) - m) / s;
    }
    double mean = 0, var = 0;
    for (int i = 0; i < N; i++) mean += __half2float(r[i]);
    mean /= N;
    for (int i = 0; i < N; i++) var += (__half2float(r[i]) - mean) * (__half2float(r[i]) - mean);
    var /= N;
    return (__half2float(r[j]) - mean) / std::sqrt(var + 1e-5) * __half2float(g[j]) + __half2float(b[j]);
}

struct Cfg {
    int op, sms;  // sms = 0 -> native
    double t_single_ms = 0;
    std::vector<double> t_us, e_mJ, p_W, mhz, temp;
    unsigned long long throttle = 0;
    double max_err = NAN;
    bool pass = true;
};

template <class F> static void opt_in(F k, size_t bytes) {
    CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}

static double mean(const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return v.empty() ? NAN : s / v.size(); }
static double stdev(const std::vector<double>& v) {
    if (v.size() < 2) return 0;
    double m = mean(v), s = 0;
    for (double x : v) s += (x - m) * (x - m);
    return std::sqrt(s / (v.size() - 1));
}

int main(int argc, char** argv) {
    Args a = parse(argc, argv);
    CUDA_CHECK(cudaSetDevice(a.device));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, a.device));
    const int nSM = prop.multiProcessorCount;
    char bus[64];
    CUDA_CHECK(cudaDeviceGetPCIBusId(bus, sizeof(bus), a.device));
    if (a.N % 2) { fprintf(stderr, "N must be even\n"); return 1; }

    // a pad bigger than half an SM's shared memory -> at most one 1024-thread block per SM
    const size_t pad = std::min((size_t)prop.sharedMemPerBlockOptin, prop.sharedMemPerMultiprocessor / 2 + 2048);
    opt_in(k_row<OP_COPY>, pad); opt_in(k_row<OP_SOFTMAX>, pad); opt_in(k_row<OP_LAYERNORM>, pad);
    opt_in(k_row<OP_ADD>, pad); opt_in(k_row<OP_ADD_LN>, pad);
    int occ_pad = 0, occ_native = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_pad, k_row<OP_SOFTMAX>, 1024, pad));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_native, k_row<OP_SOFTMAX>, 256, 0));
    printf("GPU: %s (sm_%d%d), SMs = %d, smem/SM = %zu KB, pad = %zu KB -> %d block(s)/SM in sms=k mode; native: %d x 256 threads/SM\n",
           prop.name, prop.major, prop.minor, nSM, prop.sharedMemPerMultiprocessor / 1024, pad / 1024, occ_pad, occ_native);
    if (occ_pad != 1) { fprintf(stderr, "ERROR: pad does not force one block per SM (got %d)\n", occ_pad); return 1; }

    std::vector<int> ops;
    for (auto& s : split(a.ops)) {
        int id = -1;
        for (int o = 0; o < OP_COUNT; o++) if (s == op_name(o)) id = o;
        if (id < 0) { fprintf(stderr, "bad op %s\n", s.c_str()); return 1; }
        ops.push_back(id);
    }
    std::vector<int> smsList;
    for (auto& s : split(a.sms)) {
        int k = (s == "all") ? nSM : atoi(s.c_str());
        if (k >= 1 && k <= nSM && std::find(smsList.begin(), smsList.end(), k) == smsList.end()) smsList.push_back(k);
    }
    std::vector<Cfg> cfgs;
    for (int op : ops) {
        if (a.native) cfgs.push_back(Cfg{op, 0});
        for (int k : smsList) cfgs.push_back(Cfg{op, k});
    }

    // data
    const size_t n = (size_t)a.M * a.N;
    std::vector<__half> hx(n), hr(n), hg(a.N), hb(a.N);
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 2.f);
    for (auto& v : hx) v = __float2half(nd(rng));
    for (auto& v : hr) v = __float2half(0.5f * nd(rng));
    for (int i = 0; i < a.N; i++) { hg[i] = __float2half(1.f + 1e-4f * i); hb[i] = __float2half(0.01f * (i % 13)); }
    __half *dx, *dy, *dg, *db, *dr, *dh;
    CUDA_CHECK(cudaMalloc(&dx, n * 2)); CUDA_CHECK(cudaMalloc(&dy, n * 2));
    CUDA_CHECK(cudaMalloc(&dr, n * 2)); CUDA_CHECK(cudaMalloc(&dh, n * 2));
    CUDA_CHECK(cudaMemcpy(dr, hr.data(), n * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&dg, a.N * 2)); CUDA_CHECK(cudaMalloc(&db, a.N * 2));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), n * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dg, hg.data(), a.N * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, hb.data(), a.N * 2, cudaMemcpyHostToDevice));
    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreate(&st));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    auto run = [&](const Cfg& c) { launch_op(c.op, dx, dy, dg, db, a.M, a.N, c.sms, pad, st, dr, dh); };

    // correctness on sampled rows + single-call time
    const int rows[] = {0, 1, a.M / 2 + 3, a.M - 1};
    std::vector<__half> hy(a.N);
    for (auto& c : cfgs) {
        CUDA_CHECK(cudaMemset(dy, 0xff, n * 2));
        run(c);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(st));
        double maxe = 0;
        if (a.check)
            for (int r : rows) {
                CUDA_CHECK(cudaMemcpy(hy.data(), dy + (size_t)r * a.N, a.N * 2, cudaMemcpyDeviceToHost));
                for (int j = 0; j < a.N; j++) {
                    const double want = ref(c.op, hx, hr, hg, hb, r, a.N, j), got = __half2float(hy[j]);
                    const double e = std::fabs(got - want) / (1e-3 + std::fabs(want));
                    maxe = std::isfinite(got) ? std::max(maxe, e) : 1e30;
                }
            }
        c.max_err = maxe;
        c.pass = !a.check || maxe < 1e-2;
        std::vector<double> ts;
        for (int i = 0; i < 5; i++) {
            CUDA_CHECK(cudaEventRecord(e0, st)); run(c); CUDA_CHECK(cudaEventRecord(e1, st));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1)); ts.push_back(ms);
        }
        std::sort(ts.begin(), ts.end());
        c.t_single_ms = ts[2];
        printf("  check %-10s %-7s max_rel=%.2e %s  (%.1f us)\n", op_name(c.op),
               c.sms ? ("sms=" + std::to_string(c.sms)).c_str() : "native", maxe, c.pass ? "PASS" : "FAIL",
               c.t_single_ms * 1e3);
    }

    EnergyMeter em;
    double idle_W = NAN;
    const bool have_em = em.init(bus);
    if (!have_em) fprintf(stderr, "WARNING: NVML unavailable -> time only\n");
    else {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        em.begin();
        std::this_thread::sleep_for(std::chrono::milliseconds((int)(a.idle * 1000)));
        idle_W = em.end_mJ() / (a.idle * 1000.0);
        printf("Energy method: %s, idle power: %.2f W\n", em.method.c_str(), idle_W);
    }

    // warmup: every config in turn until the GPU is warm
    const double tw0 = now_s();
    while (now_s() - tw0 < a.warmup) for (auto& c : cfgs) run(c);
    CUDA_CHECK(cudaStreamSynchronize(st));

    std::vector<int> order(cfgs.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = (int)i;
    std::mt19937 shuf(99);
    for (int t = 0; t < a.trials; t++) {
        std::shuffle(order.begin(), order.end(), shuf);
        for (int idx : order) {
            Cfg& c = cfgs[idx];
            const int reps = std::max(1, (int)(a.window * 1000.0 / c.t_single_ms));
            std::this_thread::sleep_for(std::chrono::milliseconds((int)(a.cooldown * 1000)));
            if (have_em) em.begin();
            CUDA_CHECK(cudaEventRecord(e0, st));
            for (int r = 0; r < reps; r++) run(c);
            CUDA_CHECK(cudaEventRecord(e1, st));
            // sample clocks while the batch runs
            std::this_thread::sleep_for(std::chrono::milliseconds((int)(std::min(a.window, 2.0) * 500)));
            const double mhz = have_em ? em.sm_mhz() : NAN, temp = have_em ? em.temp_c() : NAN;
            if (have_em) c.throttle |= em.throttle_mask();
            CUDA_CHECK(cudaEventSynchronize(e1));
            const double e = have_em ? em.end_mJ() : NAN;
            float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            c.t_us.push_back(ms * 1e3 / reps);
            c.e_mJ.push_back(e / reps);
            c.p_W.push_back(e / ms);
            c.mhz.push_back(mhz);
            c.temp.push_back(temp);
        }
        printf("  trial %d/%d done\n", t + 1, a.trials);
    }

    FILE* t = fopen(a.out.c_str(), "r");
    bool exists = false;
    if (t) { fseek(t, 0, SEEK_END); exists = ftell(t) > 0; fclose(t); }
    FILE* csv = fopen(a.out.c_str(), "a");
    if (!csv) { fprintf(stderr, "cannot open %s\n", a.out.c_str()); return 1; }
    if (!exists)
        fputs("gpu,sms_total,op,mode,sms,block,M,N,bytes_min,trials,time_us,time_us_std,energy_mJ,energy_mJ_std,"
              "energy_net_mJ,power_W,idle_W,sm_mhz,temp_c,throttle_mask,GBps,pJ_per_byte_net,lock_mhz,max_rel_err,pass\n", csv);
    printf("\n  %-10s %-7s %10s %10s %9s %8s %8s %8s %10s\n", "op", "mode", "time_us", "net_mJ", "power_W", "MHz",
           "GB/s", "pJ/B", "vs native");
    for (auto& c : cfgs) {
        const double bytes = op_bytes_per_elem(c.op) * n;  // minimum DRAM traffic for this op
        const double tu = mean(c.t_us), e = mean(c.e_mJ), net = e - idle_W * tu * 1e-3;
        double native_net = NAN;
        for (auto& o : cfgs) if (o.op == c.op && o.sms == 0) native_net = mean(o.e_mJ) - idle_W * mean(o.t_us) * 1e-3;
        printf("  %-10s %-7s %10.1f %10.3f %9.1f %8.0f %8.0f %8.1f %9.1f%%\n", op_name(c.op),
               c.sms ? ("sms=" + std::to_string(c.sms)).c_str() : "native", tu, net, mean(c.p_W), mean(c.mhz),
               bytes / (tu * 1e3), net * 1e9 / bytes, 100.0 * (net / native_net - 1));
        fprintf(csv, "\"%s\",%d,%s,%s,%d,%d,%d,%d,%.0f,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.0f,%.0f,%llu,%.6g,%.6g,%d,%.3g,%d\n",
                prop.name, nSM, op_name(c.op), c.sms ? "sms" : "native", c.sms ? c.sms : nSM, c.sms ? 1024 : 256, a.M,
                a.N, bytes, a.trials, tu, stdev(c.t_us), e, stdev(c.e_mJ), net, mean(c.p_W), idle_W, mean(c.mhz),
                mean(c.temp), c.throttle, bytes / (tu * 1e3), net * 1e9 / bytes, a.lock, c.max_err, (int)c.pass);
    }
    fclose(csv);
    printf("\nDone -> %s\n", a.out.c_str());
    return 0;
}
