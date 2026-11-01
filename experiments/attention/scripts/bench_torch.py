#!/usr/bin/env python3
"""PyTorch baselines on the same shapes, with the SAME measurement protocol as attention_bench
(idle power, warm-up, ~2 s windows of CUDA-graph batches, shuffled trials, NVML energy counter).
Writes rows with the same columns as results.csv, so the two files can be concatenated.

  python3 scripts/bench_torch.py --Ns 512,1024,2048,4096,8192 --out results_torch.csv
  (on the L40S server: ~/kernel-energy-bench/.venv/bin/python scripts/bench_torch.py ...)

Baselines, all fp16 in/out like the ladder (whichever this torch build supports; others are skipped):
  torch_naive_fp16    K0: eager  Q @ K^T * scale -> [causal mask] -> softmax -> @ V, S x S in memory
  torch_math_fp16     SDPA math backend (the same unfused computation inside SDPA)
  torch_mem_eff_fp16  xFormers-style memory-efficient fused kernel
  torch_flash_fp16    the plan's baseline: FlashAttention-2 kernel shipped in torch (target for A6-A8)
  torch_cudnn_fp16    cuDNN fused attention (torch >= 2.5, Hopper/Ada/Blackwell)
--causal 1 runs every baseline causal (K5).
"""
import argparse, csv, ctypes, math, os, random, time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

ap = argparse.ArgumentParser()
ap.add_argument("--Ns", default="512,1024,2048,4096,8192")
ap.add_argument("--D", type=int, default=64)
ap.add_argument("--H", type=int, default=32)
ap.add_argument("--B", type=int, default=4, help="0 = derive from --tokens")
ap.add_argument("--causal", type=int, default=0)
ap.add_argument("--tokens", type=int, default=16384)
ap.add_argument("--dist", default="normal", choices=["normal", "peaked"])
ap.add_argument("--baselines", default="all")
ap.add_argument("--window", type=float, default=2.0)
ap.add_argument("--warmup", type=float, default=2.0)
ap.add_argument("--cooldown", type=float, default=0.5)
ap.add_argument("--idle", type=float, default=3.0)
ap.add_argument("--trials", type=int, default=5)
ap.add_argument("--G", type=int, default=20)
ap.add_argument("--check_rows", type=int, default=64)
ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("--out", default="results_torch.csv")
a = ap.parse_args()

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = torch.device("cuda")
prop = torch.cuda.get_device_properties(dev)


# ---------------------------------------------------------------- NVML (ctypes, no pynvml needed)
class NVML:
    def __init__(self):
        self.ok = False
        try:
            self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        except OSError:
            return
        if self.lib.nvmlInit_v2() != 0:
            return
        self.h = ctypes.c_void_p()
        # CUDA and NVML device order can differ (and CUDA_VISIBLE_DEVICES renumbers): match by PCI id
        bus = None
        if all(hasattr(prop, f) for f in ("pci_domain_id", "pci_bus_id", "pci_device_id")):
            bus = f"{prop.pci_domain_id:08x}:{prop.pci_bus_id:02x}:{prop.pci_device_id:02x}.0"
        if bus and self.lib.nvmlDeviceGetHandleByPciBusId_v2(bus.encode(), ctypes.byref(self.h)) == 0:
            pass
        elif self.lib.nvmlDeviceGetHandleByIndex_v2(torch.cuda.current_device(), ctypes.byref(self.h)) != 0:
            return
        e = ctypes.c_ulonglong()
        self.ok = self.lib.nvmlDeviceGetTotalEnergyConsumption(self.h, ctypes.byref(e)) == 0

    def energy_mJ(self):
        e = ctypes.c_ulonglong()
        self.lib.nvmlDeviceGetTotalEnergyConsumption(self.h, ctypes.byref(e))
        return float(e.value)

    def _u(self, fn, *args):
        v = ctypes.c_uint()
        fn(self.h, *args, ctypes.byref(v))
        return v.value

    def sm_mhz(self): return self._u(self.lib.nvmlDeviceGetClockInfo, 1)    # NVML_CLOCK_SM
    def mem_mhz(self): return self._u(self.lib.nvmlDeviceGetClockInfo, 2)   # NVML_CLOCK_MEM
    def temp_c(self): return self._u(self.lib.nvmlDeviceGetTemperature, 0)

    def throttle(self):
        v = ctypes.c_ulonglong()
        self.lib.nvmlDeviceGetCurrentClocksThrottleReasons(self.h, ctypes.byref(v))
        return v.value


nv = NVML()
print(f"GPU: {prop.name}  energy counter: {'yes' if nv.ok else 'NO (time only)'}  torch {torch.__version__}")
idle_W = math.nan
if nv.ok:
    time.sleep(0.5)
    e0 = nv.energy_mJ(); time.sleep(a.idle); idle_W = (nv.energy_mJ() - e0) / (a.idle * 1000)
    print(f"Idle power: {idle_W:.2f} W")

CAUSAL = bool(a.causal)


def naive(q, k, v):
    """K0: plain eager attention, writes the S x S scores and probabilities to memory."""
    s = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(q.shape[-1]))
    if CAUSAL:
        n = q.shape[-2]
        s = s.masked_fill(torch.ones(n, n, dtype=torch.bool, device=q.device).triu(1), float("-inf"))
    return torch.softmax(s, dim=-1) @ v


def sdpa(backend):
    def op(q, k, v):
        with sdpa_kernel(backend):
            return F.scaled_dot_product_attention(q, k, v, is_causal=CAUSAL)
    return op


BASELINES = {
    "torch_naive_fp16": naive,
    "torch_math_fp16": sdpa(SDPBackend.MATH),
    "torch_mem_eff_fp16": sdpa(SDPBackend.EFFICIENT_ATTENTION),
    "torch_flash_fp16": sdpa(SDPBackend.FLASH_ATTENTION),
}
if hasattr(SDPBackend, "CUDNN_ATTENTION"):
    BASELINES["torch_cudnn_fp16"] = sdpa(SDPBackend.CUDNN_ATTENTION)
names = list(BASELINES) if a.baselines == "all" else a.baselines.split(",")

HEADER = ("gpu,sm,l2_kb,energy_method,dist,variant_id,variant,block,B,H,N,D,elem_bytes,flops,bytes_min,bytes_S,"
          "kernels,trials,launches_per_window,graph,time_us,time_us_std,energy_mJ,energy_mJ_std,energy_net_mJ,"
          "power_W,idle_W,sm_mhz,temp_c,tflops,gflop_per_J,pJ_per_flop_net,max_abs_err,mean_abs_err,max_rel_err,"
          "pass,nan_found,mem_mhz,throttle_mask,causal,plan_step").split(",")
new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
fout = open(a.out, "a", newline="")
w = csv.DictWriter(fout, fieldnames=HEADER)
if new:
    w.writeheader()


def mean_std(x):
    m = sum(x) / len(x)
    return m, (math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1)) if len(x) > 1 else 0.0)


rng = random.Random(a.seed)
for N in map(int, a.Ns.split(",")):
    B = a.B if a.B > 0 else max(1, a.tokens // N)
    H, D = a.H, a.D
    # useful FLOPs, same rule as attention_bench (causal only counts keys j <= i)
    flops = 2.0 * B * H * N * (N + 1) * D if CAUSAL else 4.0 * B * H * N * N * D
    print(f"\n=== dist={a.dist} {'causal' if CAUSAL else 'full'} B={B} H={H} N={N} D={D} ({flops / 1e9:.2f} GFLOP) ===")
    g = torch.Generator(device="cuda").manual_seed(a.seed + N)
    q = torch.randn(B, H, N, D, device=dev, generator=g) * (4.0 if a.dist == "peaked" else 1.0)
    k = torch.randn(B, H, N, D, device=dev, generator=g)
    v = torch.randn(B, H, N, D, device=dev, generator=g)
    # FP64 reference on sampled rows of the first and last head (same rule as the C++ harness)
    heads = [(0, 0), (B - 1, H - 1)] if B * H > 1 else [(0, 0)]
    nr = min(N, max(2, a.check_rows))
    rows = sorted({i * (N - 1) // (nr - 1) for i in range(nr)})
    ref = {}
    for (b, h) in heads:
        qq, kk, vv = q[b, h, rows].double(), k[b, h].double(), v[b, h].double()
        sc = qq @ kk.T / math.sqrt(D)
        if CAUSAL:
            sc = sc.masked_fill(torch.arange(N, device=dev)[None, :] > torch.tensor(rows, device=dev)[:, None],
                                float("-inf"))
        ref[(b, h)] = torch.softmax(sc, -1) @ vv

    cands = []
    # One graph memory pool shared by all baselines of this shape. Without it every captured graph keeps
    # its own pool alive (the unfused ones hold S x S buffers, 8.6 GB each at S=4k) and the GPU runs out
    # of memory. Sharing is safe here: graphs never run concurrently and nothing reads a graph's
    # intermediates or outputs between replays.
    pool = torch.cuda.graph_pool_handle()
    for name in names:
        op, dt = BASELINES[name], torch.float16
        qi, ki, vi = q.to(dt), k.to(dt), v.to(dt)
        try:
            out = op(qi, ki, vi)
            torch.cuda.synchronize()
        except Exception as ex:  # backend not available for this dtype / GPU / shape
            print(f"  skip {name}: {str(ex).splitlines()[0][:100]}")
            out = None
            torch.cuda.empty_cache()
            continue
        tol = 1e-2
        max_abs, sum_abs, max_ref, ok, nan = 0.0, 0.0, 0.0, True, False
        for (b, h), r in ref.items():
            got = out[b, h, rows].double()
            if not torch.isfinite(got).all():
                nan, ok = True, False
            err = (got - r).abs()
            max_abs = max(max_abs, err.max().item()); sum_abs += err.sum().item()
            max_ref = max(max_ref, r.abs().max().item())
            ok = ok and bool((err <= tol + tol * r.abs()).all())
        mean_abs = sum_abs / (len(ref) * len(rows) * D)
        print(f"  check {name:20s} max_abs={max_abs:.3e} {'PASS' if ok else 'FAIL'}")

        # time one call, pick G so a batch is ~20 ms, capture a CUDA graph of G calls
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); op(qi, ki, vi); e.record()
        torch.cuda.synchronize()
        G = int(max(1, min(a.G, 20.0 // max(s.elapsed_time(e), 1e-3))))
        graph, run = None, None
        try:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    op(qi, ki, vi)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                outs = [op(qi, ki, vi) for _ in range(G)]
            run = graph.replay
        except Exception as ex:
            print(f"  {name}: graph capture failed ({str(ex).splitlines()[0][:80]}), plain launches")
            graph = None
            torch.cuda.empty_cache()

            def run(qi=qi, ki=ki, vi=vi, op=op, G=G):
                for _ in range(G):
                    op(qi, ki, vi)
        run(); torch.cuda.synchronize()
        s.record()
        for _ in range(3): run()
        e.record(); torch.cuda.synchronize()
        nb = max(3, math.ceil(a.window * 1000 / max(s.elapsed_time(e) / 3, 1e-4)))
        cands.append(dict(name=name, dt=dt, run=run, G=G, nb=nb, graph=graph is not None, keep=(qi, ki, vi, graph),
                          err=(max_abs, mean_abs, max_abs / max_ref if max_ref else math.nan, ok, nan),
                          t=[], e=[], p=[], mhz=[], mem=[], temp=[], thr=0))

    for tr in range(a.trials):
        rng.shuffle(cands)
        for c in cands:
            time.sleep(a.cooldown)
            t0 = time.time()
            while time.time() - t0 < a.warmup:
                c["run"](); torch.cuda.synchronize()
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            w0 = time.time(); e0 = nv.energy_mJ() if nv.ok else math.nan
            s.record()
            for _ in range(c["nb"]): c["run"]()
            e.record(); e.synchronize()
            e1 = nv.energy_mJ() if nv.ok else math.nan; w1 = time.time()
            calls = c["nb"] * c["G"]
            c["t"].append(s.elapsed_time(e) * 1000 / calls)
            c["e"].append((e1 - e0) / calls)
            c["p"].append((e1 - e0) / (1000 * (w1 - w0)))
            if nv.ok:
                c["mhz"].append(nv.sm_mhz()); c["mem"].append(nv.mem_mhz()); c["temp"].append(nv.temp_c())
                c["thr"] |= nv.throttle()
        print(f"  trial {tr + 1}/{a.trials} done")

    print(f"\n  {'variant':20s} {'time_us':>12s} {'energy_mJ':>12s} {'power_W':>8s} {'TFLOP/s':>8s} {'pJ/flop':>9s}")
    for c in sorted(cands, key=lambda c: c["name"]):
        t, ts = mean_std(c["t"]); en, es = mean_std(c["e"]); p, _ = mean_std(c["p"])
        net = en - idle_W * t * 1e-3
        eb = 2 if c["dt"] == torch.float16 else 4
        avg = lambda x: sum(x) / len(x) if x else math.nan
        tf = flops / (t * 1e-6) / 1e12
        print(f"  {c['name']:20s} {t:12.1f} {en:12.4f} {p:8.1f} {tf:8.2f} {net * 1e9 / flops:9.3f}")
        w.writerow(dict(gpu=prop.name, sm=f"{prop.major}{prop.minor}", l2_kb=getattr(prop, "L2_cache_size", 0) // 1024,
                        energy_method="counter" if nv.ok else "none", dist=a.dist, variant_id=-1, variant=c["name"],
                        block=0, B=B, H=H, N=N, D=D, elem_bytes=eb, flops=f"{flops:.0f}",
                        bytes_min=f"{4.0 * B * H * N * D * eb:.0f}",
                        bytes_S=f"{4.0 * B * H * N * N * eb * (0.5 if CAUSAL else 1):.0f}"
                        if c["name"] in ("torch_math_fp16", "torch_naive_fp16") else 0,
                        kernels=0, trials=a.trials, launches_per_window=c["nb"] * c["G"], graph=int(c["graph"]),
                        time_us=f"{t:.6g}", time_us_std=f"{ts:.6g}", energy_mJ=f"{en:.6g}", energy_mJ_std=f"{es:.6g}",
                        energy_net_mJ=f"{net:.6g}", power_W=f"{p:.6g}", idle_W=f"{idle_W:.6g}",
                        sm_mhz=f"{avg(c['mhz']):.0f}", temp_c=f"{avg(c['temp']):.0f}", tflops=f"{tf:.6g}",
                        gflop_per_J=f"{flops / (en * 1e-3) / 1e9:.6g}", pJ_per_flop_net=f"{net * 1e9 / flops:.6g}",
                        max_abs_err=f"{c['err'][0]:.6g}", mean_abs_err=f"{c['err'][1]:.6g}",
                        max_rel_err=f"{c['err'][2]:.6g}", nan_found=int(c["err"][4]),
                        mem_mhz=f"{avg(c['mem']):.0f}", throttle_mask=c["thr"], causal=int(CAUSAL),
                        plan_step="K0" if c["name"] == "torch_naive_fp16" else
                        ("baseline" if c["name"] == "torch_flash_fp16" else "")) | {"pass": int(c["err"][3])})
        fout.flush()
    del cands
    torch.cuda.empty_cache()
fout.close()
print(f"\nDone. {a.out}")
