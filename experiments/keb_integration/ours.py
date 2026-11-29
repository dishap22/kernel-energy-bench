"""our kernels as kernel-energy-bench workloads.

nothing in kernel-energy-bench is changed: these classes subclass its keb.workload.Workload /
Variant, and run.py adds them to keb.workloads.WORKLOADS in memory before calling keb.cli.main,
so the measurement is exactly hers (keb.runner.run_sweep: fp64 check, calibration, cuda graphs or
--no-graph, heat soak, --window s windows, --repeats shuffled rounds, the sampler's flags, the csv).

our kernels come from build/libours.so (block/src/keb_api.cu), loaded with ctypes and launched on
pytorch's current stream, the same way keb/kernel_lib.py launches hers.

workloads (shape MxN means):
  attn_d64, attn_d128, attn_d64_causal, attn_d128_causal   B x S, H = 32. A0-A10e + torch flash / cudnn
  decode_gqa (Hq 32, Hkv 8), decode_mha (Hq = Hkv = 32)     B x L, D = 128. D0-D7, D4-D7 also on 32 SMs, torch sdpa
  layer_prefill, layer_prefill_llama                       B x S (4x2048). unfused A9, fused A9, fused best rung
  layer_decode, layer_decode_llama                         B x L (16x4096). D4, D6, D7 (fp8 cache)
  coloc, coloc_llama                                       prefill layers x decode layers per call
  coloc_pair                                               attention calls x softmax calls per call
  coloc_stacked                                            fused prefill (A10d) layers x fp8 decode (D7) layers per call
  coloc_stacked                                            fused prefill layer (A10d) x fp8 decode layer (D7) per call
"""

import ctypes
import hashlib
import os
import pathlib

import torch
import torch.nn.functional as F

from keb.workload import Variant, Workload

HERE = pathlib.Path(__file__).resolve().parent
LIB_PATH = pathlib.Path(os.environ.get("OURS_LIB", HERE / "build" / "libours.so"))
WEIGHTS = os.environ.get("OURS_WEIGHTS", str(HERE.parent / "llama_l0"))
BEST_ATTN = int(os.environ.get("OURS_FATTN", "13"))  # fused layer's attention rung (13 = A10d, best at the layer shape)
SPLITS = os.environ.get("OURS_SPLITS", "24,32,48")
PAIR_SPLITS = os.environ.get("OURS_PAIR_SPLITS", "16,32,48")

_lib = None


def lib():
    global _lib
    if _lib is None:
        if not LIB_PATH.exists():
            raise FileNotFoundError(f"{LIB_PATH} not found; build it with: sh keb_ours/build.sh")
        L = ctypes.CDLL(str(LIB_PATH))
        vp, i, ll, d = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_double
        sig = {
            "ours_attn_count": ([], i), "ours_attn_name": ([i], ctypes.c_char_p), "ours_attn_supported": ([i] * 4, i),
            "ours_attn_ws_bytes": ([i] * 4, ll), "ours_attn_launch": ([i, vp, vp, vp, vp, vp, i, i, i, i, vp], i),
            "ours_dec_count": ([], i), "ours_dec_name": ([i], ctypes.c_char_p), "ours_dec_is_fp8": ([i], i),
            "ours_dec_supported": ([i] * 7, i), "ours_dec_ws_bytes": ([i] * 6, ll),
            "ours_dec_launch": ([i, vp, vp, vp, vp, vp, vp, vp, i, i, i, i, i, i, vp], i),
            "ours_to_f8": ([vp, vp, ll, vp], i),
            "ours_layer_init": ([ctypes.c_char_p, i, i, i, i, i], i), "ours_layer_run": ([i, i, vp], i),
            "ours_layer_check": ([i, i], d),
            "ours_coloc_init": ([ctypes.c_char_p, i, i, ctypes.c_char_p], i), "ours_coloc_count": ([i], i),
            "ours_coloc_name": ([i, i], ctypes.c_char_p), "ours_coloc_ndec": ([i], i),
            "ours_coloc_step": ([i, i, i, i, i, vp], i), "ours_coloc_check": ([i, i, i], d),
        }
        for name, (args, res) in sig.items():
            f = getattr(L, name)
            f.argtypes, f.restype = args, res
        L.build_id = hashlib.sha256(LIB_PATH.read_bytes()).hexdigest()[:12]
        _lib = L
    return _lib


def stream():
    return torch.cuda.current_stream().cuda_stream


def _check(rc, what):
    if rc:
        raise RuntimeError(f"{what}: {'variant cannot run this config' if rc == 1 else 'kernel launch failed'}")


class FnVariant(Variant):
    """a variant given as functions: supported(shape) -> reason or None, prepare(x) -> fn."""

    def __init__(self, name, prepare, supported=None):
        self.name = name
        self.dtype = torch.float16
        self._prepare = prepare
        self._supported = supported

    def supported(self, shape):
        return self._supported(shape) if self._supported else None

    def prepare(self, x):
        return self._prepare(x)


class OursWorkload(Workload):
    """common parts. x (the runner's 'input') is a tiny placeholder of the shape; the real tensors live in self.cur."""

    tolerance = {torch.float16: 2e-2}
    pass_metric = "max_norm_err"
    shapes = {}

    def __init__(self, blocks=(256,), kernels=True):
        self.variants = []
        self.kernel_build = lib().build_id if kernels else ""
        self.cur = None
        self.build(kernels)

    def build(self, kernels):
        raise NotImplementedError

    def placeholder(self, shape):
        return torch.zeros(shape, dtype=torch.uint8, device="cuda")


def _norm_err(got, ref):
    d = (got.double() - ref).abs()
    return (d.max() / ref.abs().max().clamp_min(1e-12)).item(), d.max().item()


# ------------------------------------------------------------------ attention
class AttnWorkload(OursWorkload):
    H = 32

    def __init__(self, D, causal, blocks=(256,), kernels=True):
        self.D, self.causal = D, causal
        self.name = f"attn_d{D}" + ("_causal" if causal else "")
        self.shapes = {"dram": "4x1024,4x2048,4x4096,4x8192"}
        super().__init__(blocks, kernels)

    def build(self, kernels):
        if kernels:
            L = lib()
            for v in range(L.ours_attn_count()):
                self.variants.append(FnVariant(L.ours_attn_name(v).decode(), self._ours(v), self._ours_ok(v)))
        from torch.nn.attention import SDPBackend
        for name, be in (("torch_flash_fp16", SDPBackend.FLASH_ATTENTION), ("torch_cudnn_fp16", SDPBackend.CUDNN_ATTENTION)):
            self.variants.append(FnVariant(name, self._torch(be)))

    def _ours_ok(self, v):
        def ok(shape):
            B, S = shape
            if not lib().ours_attn_supported(v, B * self.H, S, self.D):
                return f"kernel can't run S={S} D={self.D}"
            ws = lib().ours_attn_ws_bytes(v, B * self.H, S, self.D)
            if ws > 0.5 * torch.cuda.mem_get_info()[0]:
                return f"needs {ws / 2**30:.1f} GB for the N x N scores"
            return None
        return ok

    def _ours(self, v):
        def prepare(x):
            q, k, vv, B, S = self.cur
            o = torch.empty_like(q)
            nws = lib().ours_attn_ws_bytes(v, B * self.H, S, self.D)
            ws = torch.empty(max(nws, 1), dtype=torch.uint8, device="cuda")
            args = (v, q.data_ptr(), k.data_ptr(), vv.data_ptr(), o.data_ptr(), ws.data_ptr(), B * self.H, S, self.D,
                    int(self.causal))
            launch = lib().ours_attn_launch

            def fn():
                _check(launch(*args, stream()), f"attention variant {v}")
                return o
            fn.tensors = (q, k, vv, o, ws)
            return fn
        return prepare

    def _torch(self, backend):
        def prepare(x):
            from torch.nn.attention import sdpa_kernel
            q, k, vv, B, S = self.cur
            causal = self.causal

            def fn():
                with sdpa_kernel(backend):
                    return F.scaled_dot_product_attention(q, k, vv, is_causal=causal)
            return fn
        return prepare

    def make_input(self, shape, seed):
        B, S = shape
        g = torch.Generator(device="cuda").manual_seed(seed)
        mk = lambda: torch.randn(B, self.H, S, self.D, device="cuda", generator=g, dtype=torch.float16)
        self.cur = (mk(), mk(), mk(), B, S)
        return self.placeholder(shape)

    def reference(self, x):
        q, k, v, B, S = self.cur
        g = torch.Generator().manual_seed(7)
        pts = [(0, 0), (B * self.H - 1, S - 1), (0, S - 1), (B * self.H // 2, S // 3)]
        pts += [(int(torch.randint(B * self.H, (1,), generator=g)), int(torch.randint(S, (1,), generator=g))) for _ in range(28)]
        qf, kf, vf = (t.reshape(B * self.H, S, self.D) for t in (q, k, v))
        ref = []
        for bh, r in pts:
            n = r + 1 if self.causal else S
            s = (kf[bh, :n].double() @ qf[bh, r].double()) / self.D ** 0.5
            ref.append(torch.softmax(s, 0) @ vf[bh, :n].double())
        return pts, torch.stack(ref)

    def check(self, out, ref):
        pts, want = ref
        B, S = self.cur[3], self.cur[4]
        of = out.reshape(B * self.H, S, self.D)
        got = torch.stack([of[bh, r] for bh, r in pts])
        if torch.isnan(got).any():
            return False, {"max_norm_err": float("nan"), "max_abs_err": float("nan")}
        e, a = _norm_err(got, want)
        return e <= self.tolerance[torch.float16], {"max_norm_err": e, "max_abs_err": a}

    def min_bytes(self, shape, dtype):
        B, S = shape
        return 4 * B * self.H * S * self.D * 2


# ------------------------------------------------------------------ decode
class DecodeWorkload(OursWorkload):
    D = 128

    def __init__(self, Hq, Hkv, name, blocks=(256,), kernels=True):
        self.Hq, self.Hkv, self.name = Hq, Hkv, name
        self.shapes = {"dram": "16x4096,16x16384,16x32768"}
        super().__init__(blocks, kernels)

    def build(self, kernels):
        if kernels:
            L = lib()
            for v in range(L.ours_dec_count()):
                nm = L.ours_dec_name(v).decode()
                self.variants.append(FnVariant(nm, self._ours(v, 0), self._ok(v, 0)))
            for v in range(4, L.ours_dec_count()):
                nm = L.ours_dec_name(v).decode()
                self.variants.append(FnVariant(f"{nm}/sms32", self._ours(v, 32), self._ok(v, 32)))
        self.variants.append(FnVariant("torch_sdpa_fp16", self._torch))

    def _ok(self, v, sms):
        def ok(shape):
            B, L = shape
            return None if lib().ours_dec_supported(v, B, self.Hq, self.Hkv, L, self.D, sms) else "not supported"
        return ok

    def _ours(self, v, sms):
        def prepare(x):
            q, k, vv, k8, v8, B, L = self.cur
            o = torch.empty_like(q)
            nws = lib().ours_dec_ws_bytes(v, B, self.Hq, self.Hkv, L, self.D)
            ws = torch.empty(max(nws, 4), dtype=torch.uint8, device="cuda")
            fp8 = bool(lib().ours_dec_is_fp8(v))
            args = (v, q.data_ptr(), k.data_ptr(), vv.data_ptr(), o.data_ptr(), ws.data_ptr(), k8.data_ptr(), v8.data_ptr(),
                    B, self.Hq, self.Hkv, L, self.D, sms)
            launch = lib().ours_dec_launch

            def fn():
                _check(launch(*args, stream()), f"decode variant {v}")
                return (o, fp8)
            fn.tensors = (q, k, vv, k8, v8, o, ws)
            return fn
        return prepare

    def _torch(self, x):
        q, k, vv, k8, v8, B, L = self.cur
        q4 = q.view(B, self.Hq, 1, self.D)
        gqa = self.Hq != self.Hkv

        def fn():
            o = F.scaled_dot_product_attention(q4, k, vv, enable_gqa=gqa) if gqa else F.scaled_dot_product_attention(q4, k, vv)
            return (o.view(B, self.Hq, self.D), False)
        return fn

    def make_input(self, shape, seed):
        B, L = shape
        g = torch.Generator(device="cuda").manual_seed(seed)
        q = torch.randn(B, self.Hq, self.D, device="cuda", generator=g, dtype=torch.float16)
        k = torch.randn(B, self.Hkv, L, self.D, device="cuda", generator=g, dtype=torch.float16)
        v = torch.randn(B, self.Hkv, L, self.D, device="cuda", generator=g, dtype=torch.float16)
        k8 = torch.empty(k.shape, dtype=torch.uint8, device="cuda")
        v8 = torch.empty(v.shape, dtype=torch.uint8, device="cuda")
        _check(lib().ours_to_f8(k.data_ptr(), k8.data_ptr(), k.numel(), stream()), "fp8 copy")
        _check(lib().ours_to_f8(v.data_ptr(), v8.data_ptr(), v.numel(), stream()), "fp8 copy")
        self.cur = (q, k, v, k8, v8, B, L)
        return self.placeholder(shape)

    def reference(self, x):
        """fp64 reference with the fp16 cache and with the dequantized fp8 cache (what D5 / D7 read)."""
        q, k, v, k8, v8, B, L = self.cur
        g = self.Hq // self.Hkv
        out = {}
        for kind, kk, vvv in (("fp16", k, v), ("fp8", k8.view(torch.float8_e4m3fn), v8.view(torch.float8_e4m3fn))):
            res = []
            for b in range(B):
                kb = kk[b].double().repeat_interleave(g, 0)   # (Hq, L, D)
                vb = vvv[b].double().repeat_interleave(g, 0)
                s = torch.einsum("hld,hd->hl", kb, q[b].double()) / self.D ** 0.5
                res.append(torch.einsum("hl,hld->hd", torch.softmax(s, -1), vb))
                del kb, vb
            out[kind] = torch.stack(res)
        return out

    def check(self, out, ref):
        o, fp8 = out
        if torch.isnan(o).any():
            return False, {"max_norm_err": float("nan")}
        e, a = _norm_err(o, ref["fp8" if fp8 else "fp16"])
        e16, a16 = _norm_err(o, ref["fp16"])
        return e <= self.tolerance[torch.float16], {"max_norm_err": e, "max_abs_err": a, "norm_err_vs_fp16_cache": e16,
                                                    "abs_err_vs_fp16_cache": a16}

    def min_bytes(self, shape, dtype):
        B, L = shape
        return 2 * B * self.Hkv * L * self.D * 2  # the fp16 K and V cache (fp8 variants read half of this)


# ------------------------------------------------------------------ whole layer
_layer_handles = {}


def layer_handle(weights):
    key = weights or ""
    if key not in _layer_handles:
        _layer_handles[key] = lib().ours_layer_init(key.encode(), BEST_ATTN, 4, 2048, 16, 4096)
    return _layer_handles[key]


class LayerWorkload(OursWorkload):
    pass_metric = "max_rel_err"
    tolerance = {torch.float16: 5e-2}

    def __init__(self, decode, real, blocks=(256,), kernels=True):
        self.decode, self.real = decode, real
        self.name = ("layer_decode" if decode else "layer_prefill") + ("_llama" if real else "")
        self.shapes = {"dram": "16x4096" if decode else "4x2048"}
        super().__init__(blocks, kernels)

    def build(self, kernels):
        if not kernels:
            return
        best = lib().ours_attn_name(BEST_ATTN).decode()
        phases = [(3, "D4_gqa"), (4, "D6_unroll2"), (5, "D7_fp8_unroll2")] if self.decode else [(0, "unfused_A9"), (1, "fused_A9"), (2, f"fused_{best}")]
        for ph, nm in phases:
            self.variants.append(FnVariant(nm, self._prep(ph), self._ok))

    def _ok(self, shape):
        return None if tuple(shape) == ((16, 4096) if self.decode else (4, 2048)) else "the layer is built for one shape"

    def _prep(self, ph):
        def prepare(x):
            h = layer_handle(WEIGHTS if self.real else "")
            run = lib().ours_layer_run

            def fn():
                _check(run(h, ph, stream()), f"layer phase {ph}")
                return (h, ph)
            return fn
        return prepare

    def make_input(self, shape, seed):
        if self.real and not pathlib.Path(WEIGHTS, "emb.bin").exists():
            raise SystemExit(f"real weights not found in {WEIGHTS} (python3 tools/get_llama_layer.py, or set OURS_WEIGHTS)")
        return self.placeholder(shape)

    def reference(self, x):
        return None

    def check(self, out, ref):
        h, ph = out
        torch.cuda.synchronize()
        e = lib().ours_layer_check(h, ph)  # fp64 cpu check of every kernel (+ fused vs unfused output)
        return e <= self.tolerance[torch.float16], {"max_rel_err": e}

    def min_bytes(self, shape, dtype):
        return 0


# ------------------------------------------------------------------ co-location
class ColocWorkload(OursWorkload):
    pass_metric = "max_rel_err"
    tolerance = {torch.float16: 2e-2}

    def __init__(self, pair, real, blocks=(256,), kernels=True):
        self.pair, self.real = pair, real
        self.name = {1: "coloc_pair", 2: "coloc_stacked"}.get(pair, "coloc_llama" if real else "coloc")
        # per call: M "prefill" steps and N "decode" steps. layer: 1x4 ~ 75 % prefill time, 1x12 ~ 50 %, 1x35 ~ 25 %.
        # pair (attention ~1.1 ms, softmax ~0.4 ms): 1x1 ~ 70 %, 1x3 ~ 45 %, 1x8 ~ 25 %
        self.shapes = {"dram": "1x1,1x3,1x8" if pair == 1 else "1x4,1x12,1x35"}
        super().__init__(blocks, kernels)

    def build(self, kernels):
        if not kernels:
            return
        if self.real and not pathlib.Path(WEIGHTS, "emb.bin").exists():
            raise SystemExit(f"real weights not found in {WEIGHTS} (python3 tools/get_llama_layer.py, or set OURS_WEIGHTS)")
        L = lib()
        torch.cuda.init()
        torch.zeros(1, device="cuda")  # make sure pytorch's context is the current one
        self.h = L.ours_coloc_init((WEIGHTS if self.real else "").encode(), int(self.pair), BEST_ATTN,
                                   (PAIR_SPLITS if self.pair == 1 else SPLITS).encode())
        dnames = {1: ["softmax"], 2: ["D7"]}.get(self.pair, ["D4", "D6"])
        for c in range(L.ours_coloc_count(self.h)):
            cname = L.ours_coloc_name(self.h, c).decode()
            for dsel, dn in enumerate(dnames):
                self.variants.append(FnVariant(cname if self.pair == 1 else f"{cname}_{dn}", self._prep(c, dsel)))

    def _prep(self, cfg, dsel):
        def prepare(x):
            np_, nd = x.shape
            step, h = lib().ours_coloc_step, self.h

            nvtx = os.environ.get("OURS_NVTX") and torch.cuda.nvtx
            tag = f"{self.name}:{lib().ours_coloc_name(h, cfg).decode()}:{dsel}:{np_}x{nd}"

            def fn():
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("co-location spans several CUDA contexts and cannot be graph-captured; use --no-graph")
                if nvtx:
                    nvtx.range_push(tag)
                _check(step(h, cfg, dsel, np_, nd, stream()), "co-location step")
                if nvtx:
                    nvtx.range_pop()
                return (cfg, dsel)
            return fn
        return prepare

    def make_input(self, shape, seed):
        return self.placeholder(shape)

    def reference(self, x):
        return None

    def check(self, out, ref):
        cfg, dsel = out
        e = lib().ours_coloc_check(self.h, cfg, dsel)
        return e <= self.tolerance[torch.float16], {"max_rel_err": e}

    def min_bytes(self, shape, dtype):
        return 0


class Factory:
    """what keb.cli expects in WORKLOADS: callable as WORKLOADS[name](blocks, kernels=...) and with .shapes / .name."""

    def __init__(self, name, cls, args, shapes):
        # keb's scripts/run_all.py reads all three keys of every workload at import
        self.name, self.cls, self.args, self.shapes = name, cls, args, {"dram": shapes, "l2": shapes, "clocks": shapes}

    def __call__(self, blocks=(256,), kernels=True):
        if os.environ.get("OURS_FORCE_KERNELS"):  # under keb's profiler (see profile_target.py)
            kernels = True
        return self.cls(*self.args, blocks=blocks, kernels=kernels)


def workloads():
    w = []
    for D in (64, 128):
        for causal in (False, True):
            w.append((f"attn_d{D}" + ("_causal" if causal else ""), AttnWorkload, (D, causal), "4x1024,4x2048,4x4096,4x8192"))
    w.append(("decode_gqa", DecodeWorkload, (32, 8, "decode_gqa"), "16x4096,16x16384,16x32768"))
    w.append(("decode_mha", DecodeWorkload, (32, 32, "decode_mha"), "16x4096,16x16384,16x32768"))
    for dec in (False, True):
        for real in (False, True):
            name = ("layer_decode" if dec else "layer_prefill") + ("_llama" if real else "")
            w.append((name, LayerWorkload, (dec, real), "16x4096" if dec else "4x2048"))
    w.append(("coloc", ColocWorkload, (False, False), "1x4,1x12,1x35"))
    w.append(("coloc_llama", ColocWorkload, (False, True), "1x4,1x12,1x35"))
    w.append(("coloc_pair", ColocWorkload, (1, False), "1x1,1x3,1x8"))
    # everything at once: fused prefill (best attention rung) + fp8-cache decode D7, taking turns vs co-located.
    # its prefill / decode take less time than coloc's, so a given MxN is a slightly different time mix
    w.append(("coloc_stacked", ColocWorkload, (2, False), "1x4,1x12,1x35"))
    return {n: Factory(n, c, a, sh) for n, c, a, sh in w}
