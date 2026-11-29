#pragma once
// NVML energy meter. Uses the hardware total-energy counter (Volta+, e.g. Turing) when
// available; otherwise (e.g. Pascal GTX 1080 Ti) integrates NVML power samples from a
// background thread. Build with -DNO_NVML to compile without NVML (time-only runs).
#include <string>
#include <vector>
#include <thread>
#include <atomic>
#include <chrono>
#include <utility>
#include <cmath>
#include <cstdlib>
#ifndef NO_NVML
#include <nvml.h>
#endif

inline double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

struct EnergyMeter {
    bool ok = false;
    bool has_counter = false;
    std::string method = "none";

#ifdef NO_NVML
    bool init(const char*) { return false; }
    void begin() {}
    double end_mJ() { return NAN; }
    void begin_sampled() {}
    double end_sampled_mJ() { return NAN; }
    unsigned sm_mhz() { return 0; }
    unsigned mem_mhz() { return 0; }
    unsigned temp_c() { return 0; }
    unsigned long long throttle_mask() { return 0; }
    bool lock_clock(unsigned) { return false; }
    bool reset_clock() { return false; }
#else
    nvmlDevice_t dev;
    unsigned long long e0 = 0;
    double t0 = 0;

    bool init(const char* pci_bus_id) {
        if (nvmlInit_v2() != NVML_SUCCESS) return false;
        if (nvmlDeviceGetHandleByPciBusId_v2(pci_bus_id, &dev) != NVML_SUCCESS) return false;
        unsigned long long e = 0;
        has_counter = (nvmlDeviceGetTotalEnergyConsumption(dev, &e) == NVML_SUCCESS);
        unsigned p = 0;
        bool has_power = (nvmlDeviceGetPowerUsage(dev, &p) == NVML_SUCCESS);
        if (!has_counter && !has_power) return false;
        method = has_counter ? "counter" : "sampled";
        ok = true;
        return true;
    }

    // ---- power-sampling integrator (usable on its own, or alongside the counter for validation)
    std::thread sth;
    std::atomic<bool> srun{false};
    std::vector<std::pair<double, double>> ssamples;  // (time_s, watts)
    double st0 = 0;

    void begin_sampled() {
        ssamples.clear();
        st0 = now_s();
        srun = true;
        sth = std::thread([this] {
            while (srun) {
                unsigned p = 0;
                if (nvmlDeviceGetPowerUsage(dev, &p) == NVML_SUCCESS)
                    ssamples.emplace_back(now_s(), p * 1e-3);
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        });
    }

    // Energy since begin_sampled(), millijoules (trapezoid over samples, edges held constant).
    double end_sampled_mJ() {
        srun = false;
        if (sth.joinable()) sth.join();
        double t1 = now_s();
        if (ssamples.empty()) return NAN;
        double E = ssamples.front().second * (ssamples.front().first - st0);
        for (size_t i = 1; i < ssamples.size(); i++)
            E += 0.5 * (ssamples[i].second + ssamples[i - 1].second) *
                 (ssamples[i].first - ssamples[i - 1].first);
        E += ssamples.back().second * (t1 - ssamples.back().first);
        return E * 1000.0;
    }

    void begin() {
        if (has_counter) {
            nvmlDeviceGetTotalEnergyConsumption(dev, &e0);
            t0 = now_s();
        } else {
            t0 = now_s();
            begin_sampled();
        }
    }

    // Energy since begin(), in millijoules.
    double end_mJ() {
        if (has_counter) {
            unsigned long long e1 = 0;
            nvmlDeviceGetTotalEnergyConsumption(dev, &e1);
            return (double)(e1 - e0);
        }
        return end_sampled_mJ();
    }

    unsigned sm_mhz() {
        unsigned c = 0;
        if (ok) nvmlDeviceGetClockInfo(dev, NVML_CLOCK_SM, &c);
        return c;
    }
    unsigned mem_mhz() {
        unsigned c = 0;
        if (ok) nvmlDeviceGetClockInfo(dev, NVML_CLOCK_MEM, &c);
        return c;
    }
    // Bitmask of active clock-throttle reasons (nvmlClocksThrottleReason*): 0x1 idle, 0x2 app clocks,
    // 0x4 SW power cap, 0x8 HW slowdown, 0x20 SW thermal, 0x40 HW thermal, 0x80 HW power brake.
    unsigned long long throttle_mask() {
        unsigned long long r = 0;
        if (ok) nvmlDeviceGetCurrentClocksThrottleReasons(dev, &r);
        return r;
    }
    unsigned temp_c() {
        unsigned t = 0;
        if (ok) nvmlDeviceGetTemperature(dev, NVML_TEMPERATURE_GPU, &t);
        return t;
    }
    // lock / unlock the SM clock from inside the program: NVML (root), else the command in $ADMIN_SMI
    // (e.g. "sudo -n nvidia-smi -i 0", set by run_final.sh); false if neither works
    static bool admin_smi(const std::string& args) {
        const char* c = getenv("ADMIN_SMI");
        if (!c || !*c) return false;
        return system((std::string(c) + " " + args + " >/dev/null 2>&1").c_str()) == 0;
    }
    bool lock_clock(unsigned mhz) {
        if (ok && nvmlDeviceSetGpuLockedClocks(dev, mhz, mhz) == NVML_SUCCESS) return true;
        return admin_smi("-lgc " + std::to_string(mhz) + "," + std::to_string(mhz));
    }
    bool reset_clock() {
        if (ok && nvmlDeviceResetGpuLockedClocks(dev) == NVML_SUCCESS) return true;
        return admin_smi("-rgc");
    }
#endif
};
