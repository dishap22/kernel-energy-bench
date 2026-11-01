// CPU check of the new kernels (GELU row op, the three layout changes), native and k-"SM" launches.
//   g++ -std=c++20 -O1 -DEMU -pthread -o build/test_emu emu/test_emu.cpp
#include "../src/rowops.cuh"
#include "../src/permute.cuh"
#include <cstdio>
#include <random>
#include <vector>

int main() {
    int fails = 0, total = 0;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 2.f);
    {  // GELU
        const int M = 40, N = 200;
        std::vector<__half> x((size_t)M * N), y(x.size()), g(N), b(N);
        for (auto& v : x) v = __float2half(nd(rng));
        for (int sms : {0, 1, 3}) {
            for (auto& v : y) v = __float2half(-999.f);
            launch_op(OP_GELU, x.data(), y.data(), g.data(), b.data(), M, N, sms, 64, nullptr);
            double maxe = 0;
            for (size_t i = 0; i < x.size(); i++) {
                const double v = __half2float(x[i]);
                const double want = 0.5 * v * (1 + std::tanh(0.7978845608 * (v + 0.044715 * v * v * v)));
                maxe = std::max(maxe, std::fabs(__half2float(y[i]) - want) / (1e-2 + std::fabs(want)));
            }
            const bool ok = maxe < 1e-2;
            fails += !ok; total++;
            printf("gelu        sms=%d max_rel=%.2e %s\n", sms, maxe, ok ? "ok" : "FAIL");
        }
    }
    {  // permutes: B=2, S=3, H=2, D=16
        const int B = 2, S = 3, H = 2, D = 16, L = 5, pos = 4;
        for (int mode : {PERM_SPLIT, PERM_MERGE, PERM_APPEND})
            for (int sms : {0, 1, 3}) {
                const int Sx = mode == PERM_APPEND ? 1 : S;
                const size_t nin = (size_t)(mode == PERM_MERGE ? 1 : 3) * B * Sx * H * D;
                std::vector<__half> in(nin);
                for (size_t i = 0; i < nin; i++) in[i] = __float2half((float)(i % 2000) * 0.5f);
                const size_t no = mode == PERM_APPEND ? (size_t)B * H * L * D : (size_t)B * S * H * D;
                std::vector<__half> o0(no, __float2half(-1.f)), o1(no, __float2half(-1.f)), o2(no, __float2half(-1.f));
                launch_perm(mode, in.data(), o0.data(), o1.data(), o2.data(), B, Sx, H, D, L, pos, sms, 64, nullptr);
                int bad = 0;
                for (int b = 0; b < B; b++)
                    for (int s = 0; s < Sx; s++)
                        for (int w = 0; w < (mode == PERM_MERGE ? 1 : 3); w++)
                            for (int h = 0; h < H; h++)
                                for (int dd = 0; dd < D; dd++) {
                                    float want, got;
                                    if (mode == PERM_MERGE) {  // in [b][h][s][d] -> out [b*S+s][h*D+d]
                                        want = __half2float(in[(((size_t)b * H + h) * S + s) * D + dd]);
                                        got = __half2float(o0[((size_t)(b * S + s) * H + h) * D + dd]);
                                    } else {
                                        want = __half2float(in[((((size_t)(b * Sx + s)) * 3 + w) * H + h) * D + dd]);
                                        const std::vector<__half>& o = w == 0 ? o0 : (w == 1 ? o1 : o2);
                                        size_t idx;
                                        if (mode == PERM_SPLIT) idx = (((size_t)b * H + h) * S + s) * D + dd;
                                        else idx = w == 0 ? ((size_t)b * H + h) * D + dd : (((size_t)b * H + h) * L + pos) * D + dd;
                                        got = __half2float(o[idx]);
                                    }
                                    bad += want != got;
                                }
                fails += bad != 0; total++;
                printf("perm mode=%d sms=%d mismatches=%d %s\n", mode, sms, bad, bad ? "FAIL" : "ok");
            }
    }
    printf("%d/%d passed\n", total - fails, total);
    return fails != 0;
}
