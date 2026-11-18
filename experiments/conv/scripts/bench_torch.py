#!/usr/bin/env python3
"""PyTorch baselines on the same shapes, with the SAME measurement protocol as conv_bench
(idle power, warm-up, ~2 s windows of CUDA-graph batches, shuffled trials, NVML energy counter).
Writes rows with the same columns as results.csv, so the two files can be concatenated.

  python3 scripts/bench_torch.py --shapes 64x56,128x28,256x14,512x7 --out results_torch.csv
  (on the L40S server: ~/kernel-energy-bench/.venv/bin/python scripts/bench_torch.py ...)

Baselines (fp32 in/out like the ladder; TF32 off except where named):
  torch_cudnn_fp32        K0: F.conv2d, cudnn.benchmark = True (cuDNN times its algorithms, keeps the fastest)
  torch_cudnn_fp32_nhwc   the same with channels_last tensors (the layout cuDNN's fastest kernels use)
  torch_unfold_gemm_fp32  F.unfold + matmul: PyTorch's own im2col + cuBLAS SGEMM (compare with C2)
  torch_cudnn_tf32        TF32 tensor cores allowed. Changes precision, so it is NOT a ladder reference:
                          it shows what the tensor cores would buy (cf. the GEMM plan's K5 note)
--profile 1: no timing; one call per (shape, baseline) between cudaProfilerStart/Stop, each preceded
by torch.cuda._sleep (an ATen 'spin_kernel', used as a call marker by merge_ncu.py). Run under
ncu --profile-from-start off (scripts/profile_ncu.sh does this).
"""
import argparse, csv, ctypes, math, os, random, time

import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--shapes", default="64x56,128x28,256x14,512x7", help="CxHW (K = C) or CxHxWxK")
ap.add_argument("--N", type=int, default=32)
ap.add_argument("--dist", default="normal", choices=["normal", "relu", "zeros"])
ap.add_argument("--baselines", default="all")
ap.add_argument("--window", type=float, default=2.0)
ap.add_argument("--warmup", type=float, default=2.0)
ap.add_argument("--cooldown", type=float, default=0.5)
ap.add_argument("--idle", type=float, default=3.0)
ap.add_argument("--idle_W", type=float, default=math.nan,
                help="use this idle power (W) instead of measuring it (one value for a whole sweep)")
ap.add_argument("--trials", type=int, default=5)
ap.add_argument("--G", type=int, default=20)
ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("--profile", type=int, default=0)
ap.add_argument("--manifest", default="profile_manifest_torch.csv")
ap.add_argument("--out", default="results_torch.csv")
a = ap.parse_args()

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = True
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


nv = NVML() if not a.profile else None
print(f"GPU: {prop.name}  energy counter: {'yes' if nv and nv.ok else 'NO (time only)'}  torch {torch.__version__}"
      f"  cuDNN {torch.backends.cudnn.version()}")
idle_W = math.nan
if nv and nv.ok and a.idle_W >= 0:
    idle_W = a.idle_W
    print(f"Idle power: {idle_W:.2f} W (given with --idle_W)")
elif nv and nv.ok:
    time.sleep(0.5)
    e0 = nv.energy_mJ(); time.sleep(a.idle); idle_W = (nv.energy_mJ() - e0) / (a.idle * 1000)
    print(f"Idle power: {idle_W:.2f} W")


def conv(x, w):
    return F.conv2d(x, w, padding=1)


def conv_tf32(x, w):
    torch.backends.cudnn.allow_tf32 = True
    try:
        return F.conv2d(x, w, padding=1)
    finally:
        torch.backends.cudnn.allow_tf32 = False


def unfold_gemm(x, w):
    n, c, h, wd = x.shape
    cols = F.unfold(x, 3, padding=1)                      # [N, C*9, H*W]: the 9x im2col buffer
    return (w.reshape(w.shape[0], -1) @ cols).reshape(n, w.shape[0], h, wd)


# name -> (op, memory format, tolerance). cuDNN's own pick may be Winograd or FFT, so it gets their 1e-3.
BASELINES = {
    "torch_cudnn_fp32": (conv, torch.contiguous_format, 1e-3),
    "torch_cudnn_fp32_nhwc": (conv, torch.channels_last, 1e-3),
    "torch_unfold_gemm_fp32": (unfold_gemm, torch.contiguous_format, 1e-4),
    "torch_cudnn_tf32": (conv_tf32, torch.contiguous_format, 1e-2),
}
names = list(BASELINES) if a.baselines == "all" else a.baselines.split(",")

HEADER = ("gpu,sm,l2_kb,energy_method,dist,variant_id,variant,phase,block,N,C,H,W,K,elem_bytes,flops,alg_flops,"
          "bytes_min,bytes_ws,kernels,trials,launches_per_window,graph,time_us,time_us_std,energy_mJ,energy_mJ_std,"
          "energy_net_mJ,power_W,idle_W,sm_mhz,temp_c,tflops,alg_tflops,gflop_per_J,pJ_per_flop_net,"
          "pJ_per_alg_flop_net,max_abs_err,mean_abs_err,max_rel_err,tol,pass,nan_found,mem_mhz,throttle_mask,"
          "plan_step").split(",")
if a.profile:
    man = open(a.manifest, "w", newline="")
    mw = csv.writer(man)
    mw.writerow(["call_idx", "variant_id", "variant", "block", "N", "C", "H", "W", "K", "measured"])
else:
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    fout = open(a.out, "a", newline="")
    w = csv.DictWriter(fout, fieldnames=HEADER)
    if new:
        w.writeheader()


def mean_std(x):
    m = sum(x) / len(x)
    return m, (math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1)) if len(x) > 1 else 0.0)


def parse_shape(t):
    f = [int(v) for v in t.split("x")]
    return (f[0], f[1], f[1], f[0]) if len(f) == 2 else tuple(f)   # C, H, W, K


rng = random.Random(a.seed)
call_idx = 0
for shape in a.shapes.split(","):
    C, H, W, K = parse_shape(shape)
    N = a.N
    flops = 2.0 * N * K * H * W * C * 9
    print(f"\n=== dist={a.dist} N={N} C={C} H={H} W={W} K={K} ({flops / 1e9:.2f} GFLOP) ===")
    g = torch.Generator(device="cuda").manual_seed(a.seed + C * 131 + H)
    x = torch.randn(N, C, H, W, device=dev, generator=g)
    if a.dist == "relu":
        x = x.clamp_min(0)
    elif a.dist == "zeros":
        x = torch.zeros_like(x)
    wt = torch.randn(K, C, 3, 3, device=dev, generator=g) / math.sqrt(9 * C)
    imgs = [0, N - 1] if N > 1 else [0]
    ref = F.conv2d(x[imgs].double(), wt.double(), padding=1)   # FP64 reference, same images as conv_bench

    cands = []
    pool = torch.cuda.graph_pool_handle()
    for name in names:
        op, fmt, tol = BASELINES[name]
        xi, wi = x.contiguous(memory_format=fmt), wt.contiguous(memory_format=fmt)
        try:
            out = op(xi, wi)   # first call: cudnn.benchmark times its algorithms here
            torch.cuda.synchronize()
        except Exception as ex:
            print(f"  skip {name}: {str(ex).splitlines()[0][:100]}")
            torch.cuda.empty_cache()
            continue
        if a.profile:
            for _ in range(2):
                op(xi, wi)
            torch.cuda.synchronize()
            mw.writerow([call_idx, -1, name, 0, N, C, H, W, K, 1]); call_idx += 1
            torch.cuda.profiler.start()
            torch.cuda._sleep(1)   # marker kernel
            op(xi, wi)
            torch.cuda.synchronize()
            torch.cuda.profiler.stop()
            continue
        got = out[imgs].double()
        err = (got - ref).abs()
        nan = not bool(torch.isfinite(got).all())
        max_abs, mean_abs, max_ref = err.max().item(), err.mean().item(), ref.abs().max().item()
        ok = (not nan) and bool((err <= tol + tol * ref.abs()).all())
        print(f"  check {name:24s} max_abs={max_abs:.3e} tol={tol:.0e} {'PASS' if ok else 'FAIL'}")

        # time one call, pick G so a batch is ~20 ms, capture a CUDA graph of G calls
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); op(xi, wi); e.record()
        torch.cuda.synchronize()
        G = int(max(1, min(a.G, 20.0 // max(s.elapsed_time(e), 1e-3))))
        graph, run = None, None
        try:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    op(xi, wi)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                outs = [op(xi, wi) for _ in range(G)]
            run = graph.replay
        except Exception as ex:
            print(f"  {name}: graph capture failed ({str(ex).splitlines()[0][:80]}), plain launches")
            graph = None
            torch.cuda.empty_cache()

            def run(xi=xi, wi=wi, op=op, G=G):
                for _ in range(G):
                    op(xi, wi)
        run(); torch.cuda.synchronize()
        s.record()
        for _ in range(3): run()
        e.record(); torch.cuda.synchronize()
        nb = max(3, math.ceil(a.window * 1000 / max(s.elapsed_time(e) / 3, 1e-4)))
        cands.append(dict(name=name, run=run, G=G, nb=nb, graph=graph is not None, keep=(xi, wi, graph), tol=tol,
                          err=(max_abs, mean_abs, max_abs / max_ref if max_ref else math.nan, ok, nan),
                          t=[], e=[], p=[], mhz=[], mem=[], temp=[], thr=0))
    if a.profile:
        continue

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

    print(f"\n  {'variant':24s} {'time_us':>12s} {'energy_mJ':>12s} {'power_W':>8s} {'TFLOP/s':>8s} {'pJ/flop':>9s}")
    for c in sorted(cands, key=lambda c: c["name"]):
        t, ts = mean_std(c["t"]); en, es = mean_std(c["e"]); p, _ = mean_std(c["p"])
        net = en - idle_W * t * 1e-3
        avg = lambda x: sum(x) / len(x) if x else math.nan
        tf = flops / (t * 1e-6) / 1e12
        ws = 9 * C * N * H * W * 4 if c["name"] == "torch_unfold_gemm_fp32" else 0
        print(f"  {c['name']:24s} {t:12.1f} {en:12.4f} {p:8.1f} {tf:8.2f} {net * 1e9 / flops:9.3f}")
        w.writerow(dict(gpu=prop.name, sm=f"{prop.major}{prop.minor}", l2_kb=getattr(prop, "L2_cache_size", 0) // 1024,
                        energy_method="counter" if nv.ok else "none", dist=a.dist, variant_id=-1, variant=c["name"],
                        phase="all", block=0, N=N, C=C, H=H, W=W, K=K, elem_bytes=4, flops=f"{flops:.0f}",
                        alg_flops=f"{flops:.0f}",   # cuDNN's algorithm is not known here: see ncu flops_ncu
                        bytes_min=f"{(N * C * H * W + K * C * 9 + N * K * H * W) * 4.0:.0f}", bytes_ws=ws,
                        kernels=0, trials=a.trials, launches_per_window=c["nb"] * c["G"], graph=int(c["graph"]),
                        time_us=f"{t:.6g}", time_us_std=f"{ts:.6g}", energy_mJ=f"{en:.6g}", energy_mJ_std=f"{es:.6g}",
                        energy_net_mJ=f"{net:.6g}", power_W=f"{p:.6g}", idle_W=f"{idle_W:.6g}",
                        sm_mhz=f"{avg(c['mhz']):.0f}", temp_c=f"{avg(c['temp']):.0f}", tflops=f"{tf:.6g}",
                        alg_tflops=f"{tf:.6g}", gflop_per_J=f"{flops / (en * 1e-3) / 1e9:.6g}",
                        pJ_per_flop_net=f"{net * 1e9 / flops:.6g}", pJ_per_alg_flop_net=f"{net * 1e9 / flops:.6g}",
                        max_abs_err=f"{c['err'][0]:.6g}", mean_abs_err=f"{c['err'][1]:.6g}",
                        max_rel_err=f"{c['err'][2]:.6g}", tol=f"{c['tol']:.0e}", nan_found=int(c["err"][4]),
                        mem_mhz=f"{avg(c['mem']):.0f}", throttle_mask=c["thr"],
                        plan_step="K0" if c["name"] == "torch_cudnn_fp32" else "") | {"pass": int(c["err"][3])})
        fout.flush()
    del cands
    torch.cuda.empty_cache()
if a.profile:
    man.close()
    print(f"\nDone. {a.manifest}")
else:
    fout.close()
    print(f"\nDone. {a.out}")
