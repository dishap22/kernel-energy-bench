// Decode-attention energy ladder (D0-D7) with optional SM-count limiting. D5/D7 read an fp8 copy of the cache.
//   build/decode_bench                                         # ladder at B=16 Hq=32 Hkv=8 D=128, L=1k..32k
//   build/decode_bench --variants 4 --Ls 8192 --sms 0,8,16,32,64,all   # SM sweep on the best rung (0 = native)
// Energy protocol as in the other harnesses: idle first, warmup, ~1.5 s windows, shuffled trials.
#include "common.cuh"
#include "energy.cuh"
#include "decode.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

static std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> r;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ',')) if (!t.empty()) r.push_back(t);
    return r;
}

struct Args {
    std::string variants = "all", Ls = "1024,4096,16384,32768", sms = "0", out = "results_decode.csv";
    int B = 16, Hq = 32, Hkv = 8, D = 128, trials = 5, device = 0, lock = 0, check = 1;
    double window = 1.5, warmup = 2.0, idle = 3.0, cooldown = 0.2;
};

static Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--variants") a.variants = v;
        else if (k == "--Ls") a.Ls = v;
        else if (k == "--sms") a.sms = v;
        else if (k == "--out") a.out = v;
        else if (k == "--B") a.B = atoi(v.c_str());
        else if (k == "--Hq") a.Hq = atoi(v.c_str());
        else if (k == "--Hkv") a.Hkv = atoi(v.c_str());
        else if (k == "--D") a.D = atoi(v.c_str());
        else if (k == "--trials") a.trials = atoi(v.c_str());
        else if (k == "--device") a.device = atoi(v.c_str());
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

struct Cfg {
    int v, L, sms;
    double t_single_ms = 0, max_err = NAN, qerr = NAN;  // qerr: vs the fp16 cache (fp8 rungs: quantisation error)
    bool pass = true;
    unsigned long long throttle = 0;
    std::vector<double> t_us, e_mJ, p_W, mhz, temp;
};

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
    const size_t pad = std::min((size_t)prop.sharedMemPerBlockOptin, prop.sharedMemPerMultiprocessor / 2 + 2048);
    printf("GPU: %s (sm_%d%d), SMs = %d, pad = %zu KB (one 512-thread block per SM in sms=k mode)\n", prop.name,
           prop.major, prop.minor, nSM, pad / 1024);

    std::vector<int> vars, Ls, smsList;
    if (a.variants == "all") for (int v = 0; v < DV_COUNT; v++) vars.push_back(v);
    else for (auto& t : split(a.variants)) vars.push_back(atoi(t.c_str()));
    for (auto& t : split(a.Ls)) Ls.push_back(atoi(t.c_str()));
    for (auto& t : split(a.sms)) {
        int k = (t == "all") ? nSM : atoi(t.c_str());
        if (k >= 0 && k <= nSM && std::find(smsList.begin(), smsList.end(), k) == smsList.end()) smsList.push_back(k);
    }
    const int Lmax = *std::max_element(Ls.begin(), Ls.end());

    std::vector<Cfg> cfgs;
    for (int L : Ls)
        for (int v : vars)
            for (int k : smsList) {
                DecShape s{a.B, a.Hq, a.Hkv, L, a.D};
                if (v == DV_D0_UNFUSED && k > 0) continue;
                if (v != DV_D0_UNFUSED && !dec_plan(v, s, nSM).ok) { printf("  skip %s (shape)\n", dec_name(v)); continue; }
                cfgs.push_back(Cfg{v, L, k});
            }

    // data (sized for the longest L; shorter L uses a prefix-shaped view with its own strides)
    const size_t nq = (size_t)a.B * a.Hq * a.D, nkv = (size_t)a.B * a.Hkv * Lmax * a.D;
    std::vector<__half> hq(nq), hk(nkv), hv(nkv);
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& x : hq) x = __float2half(2.f * nd(rng));
    for (auto& x : hk) x = __float2half(nd(rng));
    for (auto& x : hv) x = __float2half(nd(rng));
    __half *dq, *dk, *dv, *dout;
    CUDA_CHECK(cudaMalloc(&dq, nq * 2)); CUDA_CHECK(cudaMalloc(&dk, nkv * 2));
    CUDA_CHECK(cudaMalloc(&dv, nkv * 2)); CUDA_CHECK(cudaMalloc(&dout, nq * 2));
    CUDA_CHECK(cudaMemcpy(dq, hq.data(), nq * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk, hk.data(), nkv * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv, hv.data(), nkv * 2, cudaMemcpyHostToDevice));
    // fp8 copy of the cache (only if an fp8 rung is asked for), plus a host copy for the reference
    bool want8 = false;
    for (auto& c : cfgs) want8 |= dec_fp8(c.v);
    unsigned char *dk8 = nullptr, *dv8 = nullptr;
    std::vector<unsigned char> hk8, hv8;
    if (want8) {
        CUDA_CHECK(cudaMalloc(&dk8, nkv)); CUDA_CHECK(cudaMalloc(&dv8, nkv));
        k_to_f8<<<1024, 256>>>(dk, dk8, nkv);
        k_to_f8<<<1024, 256>>>(dv, dv8, nkv);
        CUDA_CHECK(cudaGetLastError());
        hk8.resize(nkv); hv8.resize(nkv);
        CUDA_CHECK(cudaMemcpy(hk8.data(), dk8, nkv, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hv8.data(), dv8, nkv, cudaMemcpyDeviceToHost));
    }
    size_t wsb = 16;
    for (auto& c : cfgs) wsb = std::max(wsb, dec_workspace_bytes(c.v, DecShape{a.B, a.Hq, a.Hkv, c.L, a.D}, nSM));
    void* ws;
    CUDA_CHECK(cudaMalloc(&ws, wsb));

    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreate(&st));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    // K/V for length L are read as [B][Hkv][L][D] from the start of the buffer (a different but valid cache)
    auto run = [&](const Cfg& c) {
        DecShape s{a.B, a.Hq, a.Hkv, c.L, a.D};
        return dec_launch(c.v, dq, dk, dv, dout, ws, s, nSM, c.sms, pad, st, dk8, dv8);
    };

    std::vector<__half> ho(nq);
    for (auto& c : cfgs) {
        DecShape s{a.B, a.Hq, a.Hkv, c.L, a.D};
        CUDA_CHECK(cudaMemset(dout, 0xff, nq * 2));
        if (!run(c)) { fprintf(stderr, "launch failed %s\n", dec_name(c.v)); return 1; }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemcpy(ho.data(), dout, nq * 2, cudaMemcpyDeviceToHost));
        double maxe = 0, qerr = 0;
        const bool f8 = dec_fp8(c.v);
        if (a.check) {
            const int heads[][2] = {{0, 0}, {0, a.Hq - 1}, {a.B - 1, a.Hq / 2}, {a.B / 2, 1 % a.Hq}};
            for (auto& bh : heads) {
                const int b = bh[0], h = bh[1], hkv = h / s.g();
                std::vector<double> sc(c.L);
                double mx = -1e300, sum = 0;
                // pass 0: reference from what the rung reads (fp8 values for D5/D7); pass 1: from the fp16 cache
                for (int pass = 0; pass < (f8 ? 2 : 1); pass++) {
                const bool use8 = f8 && pass == 0;
                auto kval = [&](size_t i) { return use8 ? (double)f8_decode(hk8[i]) : (double)__half2float(hk[i]); };
                auto vval = [&](size_t i) { return use8 ? (double)f8_decode(hv8[i]) : (double)__half2float(hv[i]); };
                mx = -1e300; sum = 0;
                for (int l = 0; l < c.L; l++) {
                    double acc = 0;
                    for (int d = 0; d < a.D; d++)
                        acc += (double)__half2float(hq[((size_t)b * a.Hq + h) * a.D + d]) *
                               kval((((size_t)b * a.Hkv + hkv) * c.L + l) * a.D + d);
                    sc[l] = acc / std::sqrt((double)a.D);
                    mx = std::max(mx, sc[l]);
                }
                for (auto& x : sc) { x = std::exp(x - mx); sum += x; }
                for (int d = 0; d < a.D; d++) {
                    double acc = 0;
                    for (int l = 0; l < c.L; l++) acc += sc[l] * vval((((size_t)b * a.Hkv + hkv) * c.L + l) * a.D + d);
                    const double got = __half2float(ho[((size_t)b * a.Hq + h) * a.D + d]);
                    const double err = std::isfinite(got) ? std::fabs(got - acc / sum) : 1e30;
                    if (pass == 0) maxe = std::max(maxe, err);
                    else qerr = std::max(qerr, err);
                }
                }
            }
        }
        c.max_err = maxe;
        c.qerr = f8 ? qerr : maxe;
        c.pass = !a.check || maxe < 1e-2;
        std::vector<double> ts;
        for (int i = 0; i < 5; i++) {
            CUDA_CHECK(cudaEventRecord(e0, st)); run(c); CUDA_CHECK(cudaEventRecord(e1, st));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1)); ts.push_back(ms);
        }
        std::sort(ts.begin(), ts.end());
        c.t_single_ms = ts[2];
        printf("  check L=%-6d %-14s %-7s nsplit=%-3d max_abs=%.2e (vs fp16 cache %.2e) %s  (%.1f us)\n", c.L, dec_name(c.v),
               c.sms ? ("sms=" + std::to_string(c.sms)).c_str() : "native",
               c.v ? dec_plan(c.v, s, nSM).nsplit : 1, maxe, c.qerr, c.pass ? "PASS" : "FAIL", c.t_single_ms * 1e3);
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
        fputs("gpu,sms_total,variant_id,variant,mode,sms,nsplit,B,Hq,Hkv,L,D,flops,bytes_min,trials,time_us,time_us_std,"
              "energy_mJ,energy_mJ_std,energy_net_mJ,power_W,idle_W,sm_mhz,temp_c,throttle_mask,GBps,pJ_per_byte_net,"
              "lock_mhz,max_abs_err,pass,kv_bytes_per_elem,err_vs_fp16_cache\n", csv);
    printf("\n  %-7s %-14s %-7s %10s %10s %9s %7s %8s %8s\n", "L", "variant", "mode", "time_us", "net_mJ", "power_W",
           "MHz", "GB/s", "pJ/B");
    for (auto& c : cfgs) {
        DecShape s{a.B, a.Hq, a.Hkv, c.L, a.D};
        const double bytes = 2.0 * a.B * a.Hkv * (double)c.L * a.D * dec_kv_bytes(c.v) + 2.0 * nq * 2;
        const double flops = 4.0 * a.B * a.Hq * (double)c.L * a.D;
        const double tu = mean(c.t_us), e = mean(c.e_mJ), net = e - idle_W * tu * 1e-3;
        printf("  %-7d %-14s %-7s %10.1f %10.3f %9.1f %7.0f %8.0f %8.1f\n", c.L, dec_name(c.v),
               c.sms ? ("sms=" + std::to_string(c.sms)).c_str() : "native", tu, net, mean(c.p_W), mean(c.mhz),
               bytes / (tu * 1e3), net * 1e9 / bytes);
        fprintf(csv, "\"%s\",%d,%d,%s,%s,%d,%d,%d,%d,%d,%d,%d,%.0f,%.0f,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.0f,%.0f,%llu,%.6g,%.6g,%d,%.3g,%d,%d,%.3g\n",
                prop.name, nSM, c.v, dec_name(c.v), c.sms ? "sms" : "native", c.sms ? c.sms : nSM,
                c.v ? dec_plan(c.v, s, nSM).nsplit : 1, a.B, a.Hq, a.Hkv, c.L, a.D, flops, bytes, a.trials, tu,
                stdev(c.t_us), e, stdev(c.e_mJ), net, mean(c.p_W), idle_W, mean(c.mhz), mean(c.temp), c.throttle,
                bytes / (tu * 1e3), net * 1e9 / bytes, a.lock, c.max_err, (int)c.pass, dec_kv_bytes(c.v), c.qerr);
    }
    fclose(csv);
    printf("\nDone -> %s\n", a.out.c_str());
    return 0;
}
