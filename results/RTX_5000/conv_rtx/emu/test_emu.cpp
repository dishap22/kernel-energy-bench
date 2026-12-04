// Runs every convolution variant on the CPU (src/emu.cuh stand-in for CUDA) and compares it with an
// FP64 reference. No GPU needed. Build + run:  make emu   (or: g++ -std=c++20 -O1 -DEMU -pthread ...)
// Shapes are small but awkward: odd H/W (partial 8x8 tiles, partial Winograd tiles), non-square images,
// a GEMM column count that is not a multiple of the 128-wide tile, and both phases-at-once and one-at-a-time.
#include "../src/kernels.cu"
#include <cstdio>
#include <random>
#include <vector>
#include <string>

static void reference(const std::vector<float>& x, const std::vector<float>& w, std::vector<double>& y,
                      const ConvShape& s) {
    for (int n = 0; n < s.N; n++)
        for (int k = 0; k < s.K; k++)
            for (int p = 0; p < s.H; p++)
                for (int q = 0; q < s.W; q++) {
                    double acc = 0;
                    for (int c = 0; c < s.C; c++)
                        for (int r = 0; r < 3; r++)
                            for (int t = 0; t < 3; t++) {
                                const int ih = p + r - 1, iw = q + t - 1;
                                if (ih < 0 || ih >= s.H || iw < 0 || iw >= s.W) continue;
                                acc += (double)x[(((size_t)n * s.C + c) * s.H + ih) * s.W + iw] *
                                       w[(((size_t)k * s.C + c) * 3 + r) * 3 + t];
                            }
                    y[(((size_t)n * s.K + k) * s.H + p) * s.W + q] = acc;
                }
}

int main(int argc, char** argv) {
    int fails = 0, runs = 0;
    std::vector<ConvShape> cases = {{2, 16, 8, 8, 64}, {2, 32, 7, 7, 64}, {1, 16, 9, 13, 128}, {3, 48, 6, 10, 64}};
    std::string only = argc > 1 ? argv[1] : "";
    for (auto& s : cases) {
        const size_t xe = (size_t)s.N * s.C * s.H * s.W, ye = (size_t)s.N * s.K * s.H * s.W, we = (size_t)s.K * s.C * 9;
        std::mt19937 rng(42 + s.C + s.H);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x(xe), w(we);
        for (auto& v : x) v = nd(rng);
        for (auto& v : w) v = nd(rng) / std::sqrt(9.f * s.C);
        std::vector<double> ref(ye);
        reference(x, w, ref, s);

        for (int v = 0; v < V_OWN_COUNT; v++) {
            if (!only.empty() && only != variant_name(v) && only != std::to_string(v)) continue;
            std::vector<int> blocks = variant_block_tunable(v) ? std::vector<int>{64, 256} : std::vector<int>{0};
            for (int b : blocks) {
                if (!variant_supported(v, s, b)) { printf("  skip %s b%d\n", variant_name(v), b); continue; }
                // phase -1 = one launch_conv for the whole call; -2 = each kernel launched separately in order
                for (int mode : {-1, -2}) {
                    if (mode == -2 && variant_kernels(v) < 2) continue;
                    std::vector<float> y(ye, NAN);
                    std::vector<float> ws(variant_workspace_bytes(v, s) / 4 + 1, NAN);
                    if (mode == -1) launch_conv(v, x.data(), w.data(), y.data(), ws.data(), s, b, -1, nullptr);
                    else
                        for (int p = 0; p < variant_kernels(v); p++)
                            launch_conv(v, x.data(), w.data(), y.data(), ws.data(), s, b, p, nullptr);
                    const double tol = v == V_C4_WINOGRAD ? 1e-3 : 1e-4;
                    double max_abs = 0;
                    size_t bad = 0;
                    for (size_t i = 0; i < ye; i++) {
                        const double e = std::fabs(y[i] - ref[i]);
                        if (!(e <= tol + tol * std::fabs(ref[i]))) bad++;  // also catches NaN
                        if (e > max_abs || std::isnan(e)) max_abs = std::isnan(e) ? INFINITY : e;
                    }
                    runs++;
                    if (bad) fails++;
                    printf("N=%d C=%-3d H=%-2d W=%-2d K=%-3d %-18s b%-4d %-8s max_abs=%.3e  %s\n", s.N, s.C, s.H, s.W,
                           s.K, variant_name(v), b, mode == -1 ? "call" : "phases", max_abs, bad ? "FAIL" : "ok");
                    fflush(stdout);
                }
            }
        }
    }
    printf("\n%d/%d passed\n", runs - fails, runs);
    return fails ? 1 : 0;
}
