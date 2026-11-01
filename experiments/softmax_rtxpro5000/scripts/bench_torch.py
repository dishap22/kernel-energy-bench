#!/usr/bin/env python3
"""Optional reference line: torch.softmax timing on the same shapes (time only).
usage: python3 scripts/bench_torch.py --Ns 256,1024,32768 --regime dram"""
import argparse, math, torch

ap = argparse.ArgumentParser()
ap.add_argument("--Ns", default="256,1024,4096,16384,32768")
ap.add_argument("--regime", default="dram")
ap.add_argument("--target_mb", type=float, default=128)
ap.add_argument("--l2_frac", type=float, default=0.25)
a = ap.parse_args()
l2 = torch.cuda.get_device_properties(0).L2_cache_size if hasattr(torch.cuda.get_device_properties(0), "L2_cache_size") else 4 * 2**20
print("N,M,time_us,eff_bw_GBps")
for N in map(int, a.Ns.split(",")):
    M = math.ceil(a.target_mb * 1e6 / (N * 4)) if a.regime == "dram" else max(1, int(a.l2_frac * l2 / (N * 4)))
    x = torch.randn(M, N, device="cuda")
    for _ in range(10): torch.softmax(x, -1)
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    iters = 200
    torch.cuda.synchronize(); s.record()
    for _ in range(iters): torch.softmax(x, -1)
    e.record(); torch.cuda.synchronize()
    t = s.elapsed_time(e) * 1e3 / iters
    print(f"{N},{M},{t:.2f},{2 * M * N * 4 / (t * 1e-6) / 1e9:.1f}")
