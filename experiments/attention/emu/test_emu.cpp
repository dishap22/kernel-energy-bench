// Runs every attention variant on the CPU (src/emu.cuh stand-in for CUDA) and compares it with an
// FP64 reference. No GPU needed. Build + run:  make emu   (or: g++ -std=c++20 -O1 -DEMU -pthread ...)
#include "../src/kernels.cu"
#include <cstdio>
#include <random>
#include <vector>
#include <string>

static void reference(const std::vector<float>& Q, const std::vector<float>& K, const std::vector<float>& V,
                      std::vector<double>& O, int BH, int N, int D, int causal) {
    const double scale = 1.0 / std::sqrt((double)D);
    std::vector<double> s(N);
    for (int bh = 0; bh < BH; bh++)
        for (int i = 0; i < N; i++) {
            const float* q = &Q[((size_t)bh * N + i) * D];
            double mx = -INFINITY;
            const int len = causal ? i + 1 : N;
            for (int j = 0; j < len; j++) {
                const float* k = &K[((size_t)bh * N + j) * D];
                double acc = 0;
                for (int d = 0; d < D; d++) acc += (double)q[d] * k[d];
                s[j] = acc * scale;
                mx = std::max(mx, s[j]);
            }
            double sum = 0;
            for (int j = 0; j < len; j++) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
            for (int d = 0; d < D; d++) {
                double acc = 0;
                for (int j = 0; j < len; j++) acc += s[j] * V[((size_t)bh * N + j) * D + d];
                O[((size_t)bh * N + i) * D + d] = acc / sum;
            }
        }
}

int main(int argc, char** argv) {
    int fails = 0, runs = 0;
    const int BH = 2;
    struct Case { int N, D; float qscale; const char* dist; int causal; };
    std::vector<Case> cases = {{128, 64, 1.f, "normal", 0}, {256, 64, 4.f, "peaked", 0}, {128, 128, 1.f, "normal", 0},
                               {256, 128, 4.f, "peaked", 0}, {256, 64, 1.f, "normal", 1}, {256, 128, 4.f, "peaked", 1}};
    std::string only = argc > 1 ? argv[1] : "";
    for (auto& c : cases) {
        const int N = c.N, D = c.D;
        const size_t el = (size_t)BH * N * D;
        std::mt19937 rng(42 + N + D);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> Q(el), K(el), V(el);
        for (auto& x : Q) x = nd(rng) * c.qscale;
        for (auto& x : K) x = nd(rng);
        for (auto& x : V) x = nd(rng);
        std::vector<double> ref(el);
        reference(Q, K, V, ref, BH, N, D, c.causal);
        std::vector<__half> Qh(el), Kh(el), Vh(el), Oh(el);
        for (size_t i = 0; i < el; i++) { Qh[i] = __float2half(Q[i]); Kh[i] = __float2half(K[i]); Vh[i] = __float2half(V[i]); }

        for (int v = 0; v < V_COUNT; v++) {
            if (!only.empty() && only != variant_name(v) && only != std::to_string(v)) continue;
            std::vector<int> blocks = variant_block_tunable(v) ? std::vector<int>{64, 128} : std::vector<int>{0};
            for (int b : blocks) {
                if (!variant_supported(v, BH, N, D, b)) { printf("  skip %s b%d\n", variant_name(v), b); continue; }
                std::vector<float> O(el, NAN);
                std::vector<__half> ws(variant_workspace_bytes(v, BH, N, D) / 2 + 1);
                for (auto& x : Oh) x = __float2half(NAN);
                launch_attention(v, Qh.data(), Kh.data(), Vh.data(), Oh.data(), ws.data(), BH, N, D, b, c.causal, nullptr);
                for (size_t i = 0; i < el; i++) O[i] = __half2float(Oh[i]);
                const double atol = 1e-2, rtol = atol;
                double max_abs = 0;
                size_t bad = 0;
                for (size_t i = 0; i < el; i++) {
                    const double e = std::fabs(O[i] - ref[i]);
                    if (!(e <= atol + rtol * std::fabs(ref[i]))) bad++;  // also catches NaN
                    if (e > max_abs || std::isnan(e)) max_abs = std::isnan(e) ? INFINITY : e;
                }
                runs++;
                if (bad) fails++;
                printf("%-6s %s N=%-4d D=%-3d %-18s b%-4d max_abs=%.3e  %s\n", c.dist, c.causal ? "causal" : "full  ", N, D, variant_name(v), b, max_abs,
                       bad ? "FAIL" : "ok");
                fflush(stdout);
            }
        }
    }
    // strided layouts (the fused layer): Q/K/V read straight from a [S][3][H][D] QKV buffer, O written merged [S][H][D]
    {
        const int H = 2, N = 256;
        for (int D : {64, 128})
            for (int causal : {0, 1}) {
                const size_t el = (size_t)H * N * D;
                std::mt19937 rng(7 + D + causal);
                std::normal_distribution<float> nd(0.f, 1.f);
                std::vector<float> Q(el), K(el), V(el);
                for (auto& x : Q) x = nd(rng);
                for (auto& x : K) x = nd(rng);
                for (auto& x : V) x = nd(rng);
                std::vector<double> ref(el);
                reference(Q, K, V, ref, H, N, D, causal);  // [h][n][d]
                std::vector<__half> qkv(3 * el), Oh(el);
                for (int h = 0; h < H; h++)
                    for (int n = 0; n < N; n++)
                        for (int d = 0; d < D; d++) {
                            const size_t src = ((size_t)h * N + n) * D + d, row = (size_t)n * 3 * H * D;
                            qkv[row + 0 * H * D + h * D + d] = __float2half(Q[src]);
                            qkv[row + 1 * H * D + h * D + d] = __float2half(K[src]);
                            qkv[row + 2 * H * D + h * D + d] = __float2half(V[src]);
                        }
                const AttnLayout Li{(long long)N * 3 * H * D, D, 3 * H * D, H}, Lo{(long long)N * H * D, D, H * D, H};
                for (int v : {(int)V_A9_EXP2_SYNC, (int)V_A10A_ASYNC_HALF, (int)V_A10B_LDSM_X4, (int)V_A10C_BR128,
                              (int)V_A10D_BR128_X4, (int)V_A10E_ALL}) {
                    for (auto& x : Oh) x = __float2half(NAN);
                    const bool ok = launch_attention_strided(v, qkv.data(), qkv.data() + H * D, qkv.data() + 2 * H * D,
                                                             Oh.data(), H, N, D, causal, Li, Lo, nullptr);
                    double max_abs = 0;
                    size_t bad = 0;
                    for (int h = 0; h < H; h++)
                        for (int n = 0; n < N; n++)
                            for (int d = 0; d < D; d++) {
                                const double got = __half2float(Oh[(size_t)n * H * D + h * D + d]);
                                const double want = ref[((size_t)h * N + n) * D + d];
                                const double e = std::fabs(got - want);
                                if (!(e <= 1e-2 + 1e-2 * std::fabs(want))) bad++;
                                if (e > max_abs || std::isnan(e)) max_abs = std::isnan(e) ? INFINITY : e;
                            }
                    runs++;
                    if (bad || !ok) fails++;
                    printf("strided %s N=%-4d D=%-3d %-18s max_abs=%.3e  %s\n", causal ? "causal" : "full  ", N, D,
                           variant_name(v), max_abs, (bad || !ok) ? "FAIL" : "ok");
                    fflush(stdout);
                }
            }
    }
    printf("\n%d/%d passed\n", runs - fails, runs);
    return fails ? 1 : 0;
}
