// What can this GPU tell us and let us change? Read-only: changes nothing.
//   built by run.sh:  g++ -O1 -o build/nvml_probe tools/nvml_probe.cpp -I$CUDA_HOME/include -L$CUDA_HOME/lib64/stubs -lnvidia-ml
#include <nvml.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

#define SHOW(call, fmt, ...)                                                          \
    do {                                                                              \
        nvmlReturn_t r_ = (call);                                                     \
        if (r_ == NVML_SUCCESS) printf(fmt "\n", __VA_ARGS__);                        \
        else printf("%-34s unavailable (%s)\n", #call, nvmlErrorString(r_));          \
    } while (0)

int main(int argc, char** argv) {
    int idx = argc > 1 ? atoi(argv[1]) : 0;
    if (nvmlInit_v2() != NVML_SUCCESS) { printf("NVML init failed\n"); return 1; }
    nvmlDevice_t d;
    if (nvmlDeviceGetHandleByIndex_v2(idx, &d) != NVML_SUCCESS) { printf("no device %d\n", idx); return 1; }
    char name[96] = {0}, drv[96] = {0};
    nvmlDeviceGetName(d, name, sizeof name);
    nvmlSystemGetDriverVersion(drv, sizeof drv);
    printf("device %d: %s, driver %s\n", idx, name, drv);

    unsigned long long e0 = 0, e1 = 0;
    nvmlReturn_t r = nvmlDeviceGetTotalEnergyConsumption(d, &e0);
    if (r == NVML_SUCCESS) {
        sleep(2);
        nvmlDeviceGetTotalEnergyConsumption(d, &e1);
        printf("ENERGY_COUNTER yes: %.1f W average over 2 s idle (counter in mJ)\n", (e1 - e0) / 2000.0);
    } else {
        printf("ENERGY_COUNTER no (%s) -> harness falls back to sampled power\n", nvmlErrorString(r));
    }
    unsigned p = 0, lim = 0, lmin = 0, lmax = 0, ldef = 0;
    SHOW(nvmlDeviceGetPowerUsage(d, &p), "power now          %.1f W", p / 1000.0);
    SHOW(nvmlDeviceGetEnforcedPowerLimit(d, &lim), "power limit        %.0f W (enforced)", lim / 1000.0);
    SHOW(nvmlDeviceGetPowerManagementDefaultLimit(d, &ldef), "power limit        %.0f W (default)", ldef / 1000.0);
    SHOW(nvmlDeviceGetPowerManagementLimitConstraints(d, &lmin, &lmax), "power limit range  %.0f .. %.0f W", lmin / 1000.0, lmax / 1000.0);

    unsigned c = 0, cm = 0, mc = 0, mm = 0, t = 0, ts = 0, tsd = 0;
    SHOW(nvmlDeviceGetClockInfo(d, NVML_CLOCK_SM, &c), "sm clock now       %u MHz", c);
    SHOW(nvmlDeviceGetMaxClockInfo(d, NVML_CLOCK_SM, &cm), "sm clock max       %u MHz", cm);
    SHOW(nvmlDeviceGetClockInfo(d, NVML_CLOCK_MEM, &mc), "mem clock now      %u MHz", mc);
    SHOW(nvmlDeviceGetMaxClockInfo(d, NVML_CLOCK_MEM, &mm), "mem clock max      %u MHz", mm);
    SHOW(nvmlDeviceGetTemperature(d, NVML_TEMPERATURE_GPU, &t), "temperature        %u C", t);
    SHOW(nvmlDeviceGetTemperatureThreshold(d, NVML_TEMPERATURE_THRESHOLD_SLOWDOWN, &ts), "slowdown temp      %u C", ts);
    SHOW(nvmlDeviceGetTemperatureThreshold(d, NVML_TEMPERATURE_THRESHOLD_SHUTDOWN, &tsd), "shutdown temp      %u C", tsd);
    unsigned long long reasons = 0;
    SHOW(nvmlDeviceGetCurrentClocksThrottleReasons(d, &reasons), "throttle reasons   0x%llx (0x1 idle, 0x4 power cap, 0x20/0x40 thermal)", reasons);

    unsigned nm = 32, mems[32];
    if (nvmlDeviceGetSupportedMemoryClocks(d, &nm, mems) == NVML_SUCCESS) {
        printf("supported mem clocks:");
        for (unsigned i = 0; i < nm; i++) printf(" %u", mems[i]);
        printf("\n");
        unsigned ng = 256, g[256];
        if (nvmlDeviceGetSupportedGraphicsClocks(d, mems[0], &ng, g) == NVML_SUCCESS && ng > 0)
            printf("supported sm clocks at mem %u: %u .. %u MHz (%u steps)\n", mems[0], g[ng - 1], g[0], ng);
    }
    unsigned nproc = 16;
    nvmlProcessInfo_t procs[16];
    if (nvmlDeviceGetComputeRunningProcesses(d, &nproc, procs) == NVML_SUCCESS)
        printf("OTHER_PROCESSES %u compute process(es) on this GPU right now%s\n", nproc,
               nproc ? "  <-- energy numbers are invalid while someone else uses the GPU" : "");
    nvmlShutdown();
    return 0;
}
