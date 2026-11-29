// CPU check of the decode ladder (all rungs, native and sms=k launches) against an FP64 reference.
#include "../src/decode.cuh"
#include <cstdio>
#include <random>
#include <vector>

int main() {
    int fails = 0, total = 0;
    struct Case { int B, Hq, Hkv, L, D; };
    const Case cases[] = {{2, 4, 2, 1100, 64}, {1, 8, 1, 700, 128}, {2, 2, 2, 300, 128}, {1, 8, 2, 1030, 64}};
    for (const Case& c : cases) {
        DecShape s{c.B, c.Hq, c.Hkv, c.L, c.D};
        std::mt19937 rng(11);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<__half> q((size_t)s.B * s.Hq * s.D), k((size_t)s.B * s.Hkv * s.L * s.D), v(k.size()), o(q.size());
        for (auto& x : q) x = __float2half(2.f * nd(rng));
        for (auto& x : k) x = __float2half(nd(rng));
        for (auto& x : v) x = __float2half(nd(rng));
        // fp8 copies for D5/D7, and the reference computed from what each rung actually reads
        std::vector<unsigned char> k8(k.size()), v8(v.size());
        for (size_t i = 0; i < k.size(); i++) { k8[i] = f8_encode(__half2float(k[i])); v8[i] = f8_encode(__half2float(v[i])); }
        std::vector<double> kd(k.size()), vd(v.size()), kq(k.size()), vq(v.size());
        for (size_t i = 0; i < k.size(); i++) {
            kd[i] = __half2float(k[i]); vd[i] = __half2float(v[i]);
            kq[i] = f8_decode(k8[i]); vq[i] = f8_decode(v8[i]);
        }
        // sanity of the fp8 codec: every code round-trips, values are within half a step
        for (int c = 0; c < 256; c++) {
            if ((c & 0x7f) == 0x7f) continue;
            const float x = f8_decode((unsigned char)c);
            if (f8_encode(x) != c && !(x == 0.f && (c & 0x7f) == 0)) { printf("fp8 codec round-trip FAIL code %d\n", c); fails++; }
        }
        std::vector<double> ref(q.size()), ref8(q.size());
        for (int pass = 0; pass < 2; pass++) {
        const std::vector<double>& KK = pass ? kq : kd;
        const std::vector<double>& VV = pass ? vq : vd;
        std::vector<double>& R = pass ? ref8 : ref;
        for (int b = 0; b < s.B; b++)
            for (int h = 0; h < s.Hq; h++) {
                const int hk = h / s.g();
                std::vector<double> sc(s.L);
                double mx = -1e300;
                for (int l = 0; l < s.L; l++) {
                    double a = 0;
                    for (int d = 0; d < s.D; d++)
                        a += (double)__half2float(q[((size_t)b * s.Hq + h) * s.D + d]) *
                             KK[(((size_t)b * s.Hkv + hk) * s.L + l) * s.D + d];
                    sc[l] = a / std::sqrt((double)s.D);
                    mx = std::max(mx, sc[l]);
                }
                double sum = 0;
                for (auto& x : sc) { x = std::exp(x - mx); sum += x; }
                for (int d = 0; d < s.D; d++) {
                    double a = 0;
                    for (int l = 0; l < s.L; l++) a += sc[l] * VV[(((size_t)b * s.Hkv + hk) * s.L + l) * s.D + d];
                    R[((size_t)b * s.Hq + h) * s.D + d] = a / sum;
                }
            }
        }
        const int nSM = 8;
        for (int var = 0; var < DV_COUNT; var++)
            for (int sms : {0, 3}) {
                if (var == DV_D0_UNFUSED && sms) continue;
                if (!dec_plan(var, s, nSM).ok && var != DV_D0_UNFUSED) continue;
                std::vector<float> ws(dec_workspace_bytes(var, s, nSM) / 4 + 1);
                for (auto& x : o) x = __float2half(-777.f);
                const bool ok_launch = dec_launch(var, q.data(), k.data(), v.data(), o.data(), ws.data(), s, nSM, sms, 0, nullptr,
                                                  k8.data(), v8.data());
                double maxe = 0, qerr = 0;
                const std::vector<double>& RR = dec_fp8(var) ? ref8 : ref;
                for (size_t i = 0; i < o.size(); i++) {
                    maxe = std::max(maxe, std::fabs(__half2float(o[i]) - RR[i]));
                    qerr = std::max(qerr, std::fabs(__half2float(o[i]) - ref[i]));
                }
                const bool ok = ok_launch && maxe < 1e-2;
                fails += !ok;
                total++;
                printf("B=%d Hq=%d Hkv=%d L=%4d D=%3d %-14s %-6s nsplit=%d max_abs=%.2e (vs fp16 cache %.2e) %s\n", s.B, s.Hq,
                       s.Hkv, s.L, s.D, dec_name(var), sms ? "sms=3" : "native", var ? dec_plan(var, s, nSM).nsplit : 1, maxe,
                       qerr, ok ? "ok" : "FAIL");
            }
    }
    printf("\n%d/%d passed\n", total - fails, total);
    return fails ? 1 : 0;
}
