// How fast does a locked SM clock change take effect? (needs root: nvmlDeviceSetGpuLockedClocks)
// The GPU is kept busy by a spinning kernel. Thread 0 of block 0 samples (globaltimer, clock64) about
// every microsecond and also reads an "event" number from host-mapped memory. The host writes event k
// and right after that asks NVML for the new clock. Afterwards the SM frequency is computed from the
// samples, and for each event we report how long it took until the measured frequency reached the
// target (within 3 %), plus how long the NVML call itself took on the host.
//   build/clk_switch --hi 2100 --lo 1200 --n 6 --out clk_switch.csv --trace clk_trace.csv
#include <cuda_runtime.h>
#include <nvml.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

// NVML (root), else the command in $ADMIN_SMI ("sudo -n nvidia-smi -i 0"); records which path was used
static int g_path = 0;  // 1 = NVML, 2 = nvidia-smi command
static bool set_clock(nvmlDevice_t h, int mhz) {
    if (nvmlDeviceSetGpuLockedClocks(h, mhz, mhz) == NVML_SUCCESS) { g_path = 1; return true; }
    const char* c = getenv("ADMIN_SMI");
    if (!c || !*c) return false;
    g_path = 2;
    return system((std::string(c) + " -lgc " + std::to_string(mhz) + "," + std::to_string(mhz) + " >/dev/null 2>&1").c_str()) == 0;
}
static void reset_clock(nvmlDevice_t h) {
    if (nvmlDeviceResetGpuLockedClocks(h) == NVML_SUCCESS) return;
    const char* c = getenv("ADMIN_SMI");
    if (c && *c) { int r = system((std::string(c) + " -rgc >/dev/null 2>&1").c_str()); (void)r; }
}

struct Sample { unsigned long long ns, clk; int ev; int pad; };

__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__global__ void k_spin(volatile int* ctl, Sample* buf, int cap, int* nout, float* sink) {
    // ctl[0] = stop flag, ctl[1] = current event number (written by the host)
    __shared__ int stop;
    float a = threadIdx.x * 1e-3f, b = 1.0001f;
    const bool rec = blockIdx.x == 0 && threadIdx.x == 0;
    int n = 0;
    if (threadIdx.x == 0) stop = 0;
    __syncthreads();
    for (long long it = 0;; it++) {
#pragma unroll 16
        for (int i = 0; i < 64; i++) a = fmaf(a, b, 1e-7f);
        if (rec && n < cap) {
            Sample s;
            s.ns = gtimer();
            s.clk = clock64();
            s.ev = ctl[1];
            s.pad = 0;
            buf[n++] = s;
        }
        if ((it & 255) == 255) {  // one poll of the host flag per block
            if (threadIdx.x == 0) stop = ctl[0];
            __syncthreads();
            if (stop) break;
            __syncthreads();
        }
    }
    if (rec) *nout = n;
    if (a == 12345.f) *sink = a;
}

int main(int argc, char** argv) {
    int hi = 2100, lo = 1200, nsw = 6, dev = 0;
    double gap = 0.4;
    std::string out = "clk_switch.csv", trace = "clk_trace.csv";
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--hi") hi = atoi(v.c_str());
        else if (k == "--lo") lo = atoi(v.c_str());
        else if (k == "--n") nsw = atoi(v.c_str());
        else if (k == "--gap") gap = atof(v.c_str());
        else if (k == "--device") dev = atoi(v.c_str());
        else if (k == "--out") out = v;
        else if (k == "--trace") trace = v;
    }
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    char bus[64];
    CK(cudaDeviceGetPCIBusId(bus, sizeof(bus), dev));
    nvmlDevice_t h;
    if (nvmlInit_v2() != NVML_SUCCESS || nvmlDeviceGetHandleByPciBusId_v2(bus, &h) != NVML_SUCCESS) { fprintf(stderr, "NVML init failed\n"); return 1; }
    if (!set_clock(h, hi)) { fprintf(stderr, "cannot lock clocks (needs root or ADMIN_SMI)\n"); return 2; }

    int* ctl;
    CK(cudaHostAlloc(&ctl, 2 * sizeof(int), cudaHostAllocMapped));
    ctl[0] = 0; ctl[1] = 0;
    int* dctl;
    CK(cudaHostGetDevicePointer(&dctl, ctl, 0));
    const int cap = 1 << 23;
    Sample* dbuf;
    int* dn;
    float* sink;
    CK(cudaMalloc(&dbuf, (size_t)cap * sizeof(Sample)));
    CK(cudaMalloc(&dn, sizeof(int)));
    CK(cudaMalloc(&sink, sizeof(float)));
    k_spin<<<prop.multiProcessorCount * 2, 256>>>(dctl, dbuf, cap, dn, sink);
    CK(cudaGetLastError());
    std::this_thread::sleep_for(std::chrono::milliseconds(500));

    struct Ev { int k, from, to; double call_us; };
    std::vector<Ev> evs;
    int cur = hi;
    for (int i = 1; i <= 2 * nsw; i++) {
        const int to = (cur == hi) ? lo : hi;
        __atomic_store_n(&ctl[1], i, __ATOMIC_SEQ_CST);
        const auto t0 = std::chrono::steady_clock::now();
        const bool r = set_clock(h, to);
        const auto t1 = std::chrono::steady_clock::now();
        if (!r) { fprintf(stderr, "lock %d failed\n", to); break; }
        evs.push_back(Ev{i, cur, to, std::chrono::duration<double, std::micro>(t1 - t0).count()});
        cur = to;
        std::this_thread::sleep_for(std::chrono::milliseconds((int)(gap * 1000)));
    }
    __atomic_store_n(&ctl[0], 1, __ATOMIC_SEQ_CST);
    CK(cudaDeviceSynchronize());
    reset_clock(h);
    int n = 0;
    CK(cudaMemcpy(&n, dn, sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<Sample> s(n);
    CK(cudaMemcpy(s.data(), dbuf, (size_t)n * sizeof(Sample), cudaMemcpyDeviceToHost));
    printf("GPU: %s, %d samples over %.2f s, clock set via %s\n", prop.name, n, n ? (s[n - 1].ns - s[0].ns) * 1e-9 : 0.0,
           g_path == 1 ? "NVML" : "nvidia-smi command");

    // frequency over 20 us windows
    std::vector<double> ft, fm;  // window end time (ns since start), MHz
    std::vector<int> fev;
    for (int i = 0, j = 0; i < n; i = j) {
        j = i + 1;
        while (j < n && s[j].ns - s[i].ns < 20000) j++;
        if (j >= n) break;
        const double dt = (double)(s[j].ns - s[i].ns), dc = (double)(s[j].clk - s[i].clk);
        ft.push_back((double)(s[j].ns - s[0].ns));
        fm.push_back(dc / dt * 1e3);
        fev.push_back(s[j].ev);
    }
    FILE* tf = fopen(trace.c_str(), "w");
    if (tf) {
        fputs("t_ms,sm_mhz,event\n", tf);
        for (size_t i = 0; i < ft.size(); i += 5) fprintf(tf, "%.4f,%.1f,%d\n", ft[i] * 1e-6, fm[i], fev[i]);
        fclose(tf);
    }
    FILE* of = fopen(out.c_str(), "w");
    if (!of) return 1;
    fputs("gpu,path,event,from_mhz,to_mhz,call_us,settle_us,mhz_before,mhz_after\n", of);
    printf("  event  from -> to    NVML call   until clock reached   before  after\n");
    for (auto& e : evs) {
        size_t a0 = 0;
        while (a0 < ft.size() && fev[a0] < e.k) a0++;  // first window that saw the event
        if (a0 >= ft.size()) continue;
        const double tev = ft[a0];
        double settle = NAN;
        for (size_t i = a0; i < ft.size() && fev[i] == e.k; i++)
            if (std::fabs(fm[i] - e.to) <= 0.03 * e.to) { settle = (ft[i] - tev) * 1e-3; break; }
        const double before = a0 > 3 ? fm[a0 - 3] : NAN;
        size_t b = a0;
        while (b + 1 < ft.size() && fev[b + 1] == e.k) b++;
        const double after = fm[b > 3 ? b - 3 : b];
        printf("  %5d  %4d -> %4d  %8.0f us  %12.0f us        %6.0f %6.0f\n", e.k, e.from, e.to, e.call_us, settle, before, after);
        fprintf(of, "\"%s\",%s,%d,%d,%d,%.1f,%.1f,%.0f,%.0f\n", prop.name, g_path == 1 ? "nvml" : "nvidia-smi", e.k, e.from,
                e.to, e.call_us, settle, before, after);
    }
    fclose(of);
    return 0;
}
