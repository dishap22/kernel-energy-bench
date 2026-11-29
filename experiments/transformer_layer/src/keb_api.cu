// Plain-C entry points so Disha's kernel-energy-bench (keb) can measure OUR kernels with ITS harness,
// without changing kernel-energy-bench: keb_ours/ours.py loads this library with ctypes (as keb/kernel_lib.py does
// for keb's own kernels) and every launch goes on the stream keb passes (pytorch's current stream).
//   attention  : A0-A10e (attention/src/kernels.cu)
//   decode     : D0-D7 (decode.cuh), native or on k SMs
//   layer      : the whole transformer layer (prefill unfused / fused, decode D4 / D6), random or real weights
//   coloc      : prefill + decode (or attention + softmax) at the same time on split SMs (green contexts).
//                One call = np "prefill" + nd "decode" steps; the call returns when BOTH are done, so keb's
//                CUDA events and energy window cover the whole call. Needs keb's --no-graph.
// Build: see keb_ours/build.sh. Every function returns 0 on success unless it returns a value.
#define main block_main_unused
#include "main.cu"
#undef main

namespace kapi {
static bool g_init = false;
static int g_nsm = 0;
static size_t g_pad = 0;
static Exec g_prim, g_prim2;

static void init() {
    if (g_init) return;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    g_nsm = prop.multiProcessorCount;
    g_pad = std::min((size_t)prop.sharedMemPerBlockOptin, prop.sharedMemPerMultiprocessor / 2 + 2048);
    g_drv.load();
    make_primary(g_prim, g_nsm);
    make_primary(g_prim2, g_nsm);
    auto optin = [&](auto k) { CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)g_pad)); };
    optin(k_row<OP_LAYERNORM>); optin(k_row<OP_ADD>); optin(k_row<OP_ADD_LN>); optin(k_row<OP_GELU>); optin(k_row<OP_SOFTMAX>);
    optin(k_perm<PERM_SPLIT>); optin(k_perm<PERM_MERGE>); optin(k_perm<PERM_APPEND>);
    g_init = true;
}
static int rc_after() { return cudaGetLastError() == cudaSuccess ? 0 : 2; }
static void run_steps(std::vector<Step>& st, cudaStream_t s, cublasHandle_t h) { for (auto& x : st) x.run(s, h, 0); }

// ------------------------------------------------------------------ layer contexts
struct LayerCtx {
    Args a;
    Weights W;
    std::vector<std::unique_ptr<Gemm>> gm;
    std::vector<Step> ph[6];  // 0 prefill (A9), 1 prefill_fused (A9), 2 prefill_fused (fattn), 3 decode D4, 4 decode D6, 5 decode D7 (fp8 cache)
    const __half* fo[6] = {};
    size_t fn[6] = {};
};
static std::vector<std::unique_ptr<LayerCtx>> g_layers;

struct CoCtx {
    Args a;
    Weights W;
    std::vector<std::unique_ptr<Gemm>> gp, gd;
    std::vector<Step> P, D[2];  // D[0] = D4 (or softmax in pair mode), D[1] = D6
    const __half *fo_p = nullptr, *fo_d[2] = {};
    size_t fn_p = 0, fn_d[2] = {};
    std::vector<__half> ref_p, ref_d[2];
    std::vector<std::string> names;              // config names
    std::vector<std::pair<Exec*, Exec*>> ex;     // (prefill exec, decode exec); serial: both = prim
    std::vector<std::unique_ptr<Exec>> owned;
    cudaEvent_t ev0 = nullptr;                   // primary-context event: "the call starts here"
    int ndec = 2;
};
static std::vector<std::unique_ptr<CoCtx>> g_cos;
}  // namespace kapi
using namespace kapi;

extern "C" {

// ------------------------------------------------------------------ attention
int ours_attn_count() { return V_COUNT; }
const char* ours_attn_name(int v) { return variant_name(v); }
int ours_attn_block(int v) { return variant_block_tunable(v) ? 128 : variant_fixed_block(v); }
int ours_attn_supported(int v, int BH, int N, int D) { return variant_supported(v, BH, N, D, ours_attn_block(v)) ? 1 : 0; }
long long ours_attn_ws_bytes(int v, int BH, int N, int D) { return (long long)variant_workspace_bytes(v, BH, N, D); }
int ours_attn_launch(int v, const void* q, const void* k, const void* vv, void* o, void* ws, int BH, int N, int D,
                     int causal, void* stream) {
    if (!launch_attention(v, q, k, vv, o, ws, BH, N, D, ours_attn_block(v), causal, (cudaStream_t)stream)) return 1;
    return rc_after();
}

// ------------------------------------------------------------------ decode
int ours_dec_count() { return DV_COUNT; }
const char* ours_dec_name(int v) { return dec_name(v); }
int ours_dec_is_fp8(int v) { return dec_fp8(v) ? 1 : 0; }
int ours_dec_supported(int v, int B, int Hq, int Hkv, int L, int D, int sms) {
    init();
    if (v < 0 || v >= DV_COUNT || sms >= g_nsm) return 0;
    if (v == DV_D0_UNFUSED) return sms <= 0 ? 1 : 0;
    return dec_plan(v, DecShape{B, Hq, Hkv, L, D}, g_nsm).ok ? 1 : 0;
}
long long ours_dec_ws_bytes(int v, int B, int Hq, int Hkv, int L, int D) {
    init();
    return (long long)dec_workspace_bytes(v, DecShape{B, Hq, Hkv, L, D}, g_nsm);
}
int ours_dec_launch(int v, const void* q, const void* k, const void* vv, void* o, void* ws, const void* k8, const void* v8,
                    int B, int Hq, int Hkv, int L, int D, int sms, void* stream) {
    init();
    if (!dec_launch(v, (const __half*)q, (const __half*)k, (const __half*)vv, (__half*)o, ws, DecShape{B, Hq, Hkv, L, D},
                    g_nsm, sms, g_pad, (cudaStream_t)stream, k8, v8))
        return 1;
    return rc_after();
}
int ours_to_f8(const void* in, void* out, long long n, void* stream) {
    k_to_f8<<<1024, 256, 0, (cudaStream_t)stream>>>((const __half*)in, (unsigned char*)out, (size_t)n);
    return rc_after();
}

// ------------------------------------------------------------------ whole layer
// weights: "" = random (as in every run so far), else a llama_l0 folder (tools/get_llama_layer.py).
// fattn: the attention rung of phase 2 (fused). B x S prefill, dB x L decode.
int ours_layer_init(const char* weights, int fattn, int B, int S, int dB, int L) {
    init();
    std::unique_ptr<LayerCtx> c(new LayerCtx);
    c->a.weights = weights ? weights : "";
    c->a.B = B; c->a.S = S; c->a.dB = dB; c->a.L = L;
    g_x.clear();
    make_weights(c->a, c->W);
    c->a.fattn = V_A9_EXP2_SYNC;
    g_seed = 1000; c->ph[0] = build_prefill(c->a, c->W, c->gm, g_pad, &c->fo[0], &c->fn[0]);
    g_seed = 1000; c->ph[1] = build_prefill_fused(c->a, c->W, c->gm, g_pad, &c->fo[1], &c->fn[1]);
    c->a.fattn = fattn;
    g_seed = 1000; c->ph[2] = build_prefill_fused(c->a, c->W, c->gm, g_pad, &c->fo[2], &c->fn[2]);
    c->a.dvar = DV_D4_GQA; g_seed = 2000; c->ph[3] = build_decode(c->a, c->W, c->gm, g_pad, g_nsm, &c->fo[3], &c->fn[3]);
    c->a.dvar = DV_D6_UNROLL; g_seed = 2000; c->ph[4] = build_decode(c->a, c->W, c->gm, g_pad, g_nsm, &c->fo[4], &c->fn[4]);
    c->a.dvar = DV_D7_FP8_UNROLL; g_seed = 2000; c->ph[5] = build_decode(c->a, c->W, c->gm, g_pad, g_nsm, &c->fo[5], &c->fn[5]);
    CUDA_CHECK(cudaDeviceSynchronize());
    g_layers.push_back(std::move(c));
    return (int)g_layers.size() - 1;
}
int ours_layer_run(int h, int phase, void* stream) {
    auto& c = *g_layers[h];
    cudaStream_t s = (cudaStream_t)stream;
    CUBLAS_CHECK(cublasSetStream(g_prim.blas, s));
    run_steps(c.ph[phase], s, g_prim.blas);
    return rc_after();
}
// FP64 CPU checks of every kernel of the phase (after one run), and for the fused phases the final output
// against the unfused layer's. Returns the worst relative error.
double ours_layer_check(int h, int phase) {
    auto& c = *g_layers[h];
    CUBLAS_CHECK(cublasSetStream(g_prim.blas, g_prim.st));
    double e = 0;
    if (phase >= 1 && phase <= 2) {
        run_steps(c.ph[0], g_prim.st, g_prim.blas);
        CUDA_CHECK(cudaStreamSynchronize(g_prim.st));
        const auto ref = d2h(c.fo[0], c.fn[0]);
        run_steps(c.ph[phase], g_prim.st, g_prim.blas);
        CUDA_CHECK(cudaStreamSynchronize(g_prim.st));
        const auto got = d2h(c.fo[phase], c.fn[phase]);
        for (size_t i = 0; i < ref.size(); i++) e = std::max(e, relerr(hf(got[i]), hf(ref[i]), 5e-2));
    }
    for (auto& st : c.ph[phase]) {  // each kernel after a run of the steps before it
        st.run(g_prim.st, g_prim.blas, 0);
        CUDA_CHECK(cudaStreamSynchronize(g_prim.st));
        if (st.check) e = std::max(e, st.check());
    }
    return e;
}

// ------------------------------------------------------------------ co-location
// pair = 0: prefill layer + decode layer (D4 / D6); pair = 1: attention (fattn) + softmax rows (pm x pn);
// pair = 2: fused prefill layer (fattn) + fp8-cache decode layer D7.
// splits: comma-separated decode SM counts, e.g. "24,32,48". Configs: serial, both_shared, split_dK...
int ours_coloc_init(const char* weights, int pair, int fattn, const char* splits) {
    init();
    std::unique_ptr<CoCtx> c(new CoCtx);
    Args& a = c->a;
    a.weights = weights ? weights : "";
    a.pair = pair == 1 ? 1 : 0;  // 2 = "stacked": fused prefill (fattn) + fp8 decode D7, the best of every rung
    a.fattn = fattn;
    g_x.clear();
    make_weights(a, c->W);
    if (pair == 2) {
        c->P = build_prefill_fused(a, c->W, c->gp, g_pad, &c->fo_p, &c->fn_p);
        a.dvar = DV_D7_FP8_UNROLL; c->D[0] = build_decode(a, c->W, c->gd, g_pad, g_nsm, &c->fo_d[0], &c->fn_d[0]);
        c->ndec = 1;
    } else if (pair) {
        c->P = build_pair_attn(a, &c->fo_p, &c->fn_p);
        c->D[0] = build_pair_softmax(a, g_pad, c->W.g2, c->W.b2, &c->fo_d[0], &c->fn_d[0]);
        c->ndec = 1;
    } else {
        c->P = build_prefill(a, c->W, c->gp, g_pad, &c->fo_p, &c->fn_p);
        a.dvar = DV_D4_GQA; c->D[0] = build_decode(a, c->W, c->gd, g_pad, g_nsm, &c->fo_d[0], &c->fn_d[0]);
        a.dvar = DV_D6_UNROLL; c->D[1] = build_decode(a, c->W, c->gd, g_pad, g_nsm, &c->fo_d[1], &c->fn_d[1]);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    // reference outputs: everything once, serially, on the primary context
    use(g_prim);
    run_steps(c->P, g_prim.st, g_prim.blas);
    for (int i = 0; i < c->ndec; i++) run_steps(c->D[i], g_prim.st, g_prim.blas);
    CUDA_CHECK(cudaStreamSynchronize(g_prim.st));
    c->ref_p = d2h(c->fo_p, std::min<size_t>(c->fn_p, 1 << 20));
    for (int i = 0; i < c->ndec; i++) c->ref_d[i] = d2h(c->fo_d[i], std::min<size_t>(c->fn_d[i], 1 << 20));
    CUDA_CHECK(cudaEventCreateWithFlags(&c->ev0, cudaEventDisableTiming));
    c->names.push_back("serial"); c->ex.push_back({&g_prim, &g_prim});
    c->names.push_back("both_shared"); c->ex.push_back({&g_prim, &g_prim2});
    unsigned* dmask;
    CUDA_CHECK(cudaMalloc(&dmask, 32 * sizeof(unsigned)));
    for (auto& sk : split(splits ? splits : "")) {
        const int kd = atoi(sk.c_str());
        if (kd <= 0 || kd >= g_nsm) continue;
        std::unique_ptr<Exec> de(new Exec), pe(new Exec);
        if (!make_green_pair(*de, *pe, a.device, kd, g_prim)) { fprintf(stderr, "split %d: green context pair failed\n", kd); use(g_prim); continue; }
        unsigned md[32], mp[32];
        const int ud = count_sms_used(*de, dmask, md), up = count_sms_used(*pe, dmask, mp);
        use(g_prim);
        int overlap = 0;
        for (int i = 0; i < 32; i++) overlap += __builtin_popcount(md[i] & mp[i]);
        printf("  split: decode side %d SMs (probe used %d), other side %d SMs (probe used %d), shared %d\n",
               de->k_actual, ud, pe->k_actual, up, overlap);
        if (ud > de->k_actual || up > pe->k_actual || overlap) { printf("  not confined/disjoint -> skipped\n"); continue; }
        // warm both executors (module load, cuBLAS setup) outside any measurement
        use(*pe); run_steps(c->P, pe->st, pe->blas); CUDA_CHECK(cudaStreamSynchronize(pe->st));
        use(*de); for (int i = 0; i < c->ndec; i++) run_steps(c->D[i], de->st, de->blas); CUDA_CHECK(cudaStreamSynchronize(de->st));
        use(g_prim);
        c->names.push_back("split_d" + std::to_string(de->k_actual));
        c->ex.push_back({pe.get(), de.get()});
        c->owned.push_back(std::move(de));
        c->owned.push_back(std::move(pe));
    }
    use(g_prim2); for (int i = 0; i < c->ndec; i++) run_steps(c->D[i], g_prim2.st, g_prim2.blas);
    CUDA_CHECK(cudaStreamSynchronize(g_prim2.st));
    use(g_prim);
    g_cos.push_back(std::move(c));
    return (int)g_cos.size() - 1;
}
int ours_coloc_count(int h) { return (int)g_cos[h]->names.size(); }
const char* ours_coloc_name(int h, int i) { return g_cos[h]->names[i].c_str(); }
int ours_coloc_ndec(int h) { return g_cos[h]->ndec; }

// one call: np steps of P and nd steps of D[dsel], started after everything already on `stream`, and
// `stream` waits until both are done
int ours_coloc_step(int h, int cfg, int dsel, int np, int nd, void* stream) {
    auto& c = *g_cos[h];
    cudaStream_t s = (cudaStream_t)stream;
    Exec *pe = c.ex[cfg].first, *de = c.ex[cfg].second;
    auto& Dd = c.D[dsel];
    CUDA_CHECK(cudaEventRecord(c.ev0, s));
    if (pe == de) {  // serial: one after the other on all SMs
        CUDA_CHECK(cudaStreamWaitEvent(pe->st, c.ev0, 0));
        for (int i = 0; i < np; i++) run_steps(c.P, pe->st, pe->blas);
        for (int i = 0; i < nd; i++) run_steps(Dd, pe->st, pe->blas);
        CUDA_CHECK(cudaEventRecord(pe->ev, pe->st));
        CUDA_CHECK(cudaStreamWaitEvent(s, pe->ev, 0));
        return rc_after();
    }
    use(*pe);
    CUDA_CHECK(cudaStreamWaitEvent(pe->st, c.ev0, 0));
    for (int i = 0; i < np; i++) run_steps(c.P, pe->st, pe->blas);
    CUDA_CHECK(cudaEventRecord(pe->ev, pe->st));
    use(*de);
    CUDA_CHECK(cudaStreamWaitEvent(de->st, c.ev0, 0));
    for (int i = 0; i < nd; i++) run_steps(Dd, de->st, de->blas);
    CUDA_CHECK(cudaEventRecord(de->ev, de->st));
    use(g_prim);
    CUDA_CHECK(cudaStreamWaitEvent(s, pe->ev, 0));
    CUDA_CHECK(cudaStreamWaitEvent(s, de->ev, 0));
    return rc_after();
}
// outputs of one call of this config against the serial reference (max relative error)
double ours_coloc_check(int h, int cfg, int dsel) {
    auto& c = *g_cos[h];
    CUDA_CHECK(cudaDeviceSynchronize());
    ours_coloc_step(h, cfg, dsel, 1, 1, g_prim.st);
    CUDA_CHECK(cudaStreamSynchronize(g_prim.st));
    for (auto& o : c.owned) { use(*o); CUDA_CHECK(cudaStreamSynchronize(o->st)); }
    use(g_prim);
    return std::max(cmp_out(c.ref_p, c.fo_p), cmp_out(c.ref_d[dsel], c.fo_d[dsel]));
}
}  // extern "C"
