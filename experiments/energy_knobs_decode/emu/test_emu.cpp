// CPU check of the three row ops, for both launch styles, against a double-precision reference.
//   g++ -std=c++20 -O1 -DEMU -pthread -o build/test_emu emu/test_emu.cpp
#include "../src/kernels.cuh"
#include <cstdio>
#include <random>
#include <vector>

static double ref(int op, const std::vector<__half>& x, const std::vector<__half>& rs, const std::vector<__half>& g,
                  const std::vector<__half>& b, int row, int N, int j) {
    std::vector<__half> h(N);
    for (int i = 0; i < N; i++) {
        const float v = __half2float(x[(size_t)row * N + i]);
        h[i] = (op == OP_ADD || op == OP_ADD_LN) ? __float2half(v + __half2float(rs[(size_t)row * N + i])) : x[(size_t)row * N + i];
    }
    const __half* r = h.data();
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

int main() {
    const int M = 40, N = 192;  // M not a multiple of the warps per block, to exercise the grid-stride tail
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 2.f);
    std::vector<__half> x((size_t)M * N), rs(x.size()), h(x.size()), g(N), b(N), y((size_t)M * N);
    for (auto& v : x) v = __float2half(nd(rng));
    for (auto& v : rs) v = __float2half(0.5f * nd(rng));
    for (int i = 0; i < N; i++) { g[i] = __float2half(1.f + 0.01f * i); b[i] = __float2half(0.1f * (i % 7)); }
    int fails = 0, total = 0;
    for (int op = 0; op < OP_COUNT; op++)
        for (int sms : {0, 1, 3}) {  // native, one "SM", three "SMs"
            for (auto& v : y) v = __float2half(-999.f);
            for (auto& v : h) v = __float2half(-999.f);
            launch_op(op, x.data(), y.data(), g.data(), b.data(), M, N, sms, 64, nullptr, rs.data(), h.data());
            double maxe = 0;
            for (int r = 0; r < M; r++)
                for (int j = 0; j < N; j++) {
                    const double want = ref(op, x, rs, g, b, r, N, j);
                    const double e = std::fabs(__half2float(y[(size_t)r * N + j]) - want) / (1e-3 + std::fabs(want));
                    maxe = std::max(maxe, e);
                    if (op == OP_ADD_LN) {  // the fused kernel must also have written h = x + r
                        const double hw = ref(OP_ADD, x, rs, g, b, r, N, j);
                        maxe = std::max(maxe, std::fabs(__half2float(h[(size_t)r * N + j]) - hw) / (1e-3 + std::fabs(hw)));
                    }
                }
            const bool ok = maxe < 1e-2;
            fails += !ok;
            total++;
            printf("%-10s %-7s max_rel=%.2e %s\n", op_name(op), sms ? (sms == 1 ? "sms=1" : "sms=3") : "native", maxe,
                   ok ? "ok" : "FAIL");
        }
    printf("\n%d/%d passed\n", total - fails, total);
    return fails ? 1 : 0;
}
