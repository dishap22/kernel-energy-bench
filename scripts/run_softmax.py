"""Measure every softmax variant over a set of shapes and save the results to CSV.

Run from the repo root:
    python -m scripts.run_softmax                          # full run
    python -m scripts.run_softmax --window 2 --repeats 1   # quick check
    python -m scripts.run_softmax --no-kernels             # PyTorch only, no build needed

Results go to results/<gpu>/softmax_<run id>.csv unless --out is given.
"""

import argparse
import datetime
import re
import statistics
from collections import defaultdict

from keb.energy import GpuEnergyMeter
from keb.results import ResultsWriter, git_version
from keb.runner import run_sweep
from keb.workloads.softmax import SoftmaxWorkload

# Every shape is 64 Mi elements (256 MB in fp32), far bigger than the L40S's
# 96 MB L2, so each call reads from DRAM. Only the row length changes.
DEFAULT_SHAPES = "65536x1024,16384x4096,4096x16384,2048x32768"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shapes", default=DEFAULT_SHAPES, help="comma-separated MxN, e.g. 4096x4096,1024x8192")
    p.add_argument("--blocks", default="256", help="block sizes for the CUDA kernels, e.g. 128,256")
    p.add_argument("--window", type=float, default=10.0, help="seconds per measurement")
    p.add_argument("--warmup", type=float, default=2.0, help="seconds of warm-up before each measurement")
    p.add_argument("--repeats", type=int, default=3, help="measurements per variant and shape")
    p.add_argument("--soak", type=float, default=120.0,
                   help="max seconds to heat-soak the GPU before measuring (0 to skip)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-kernels", action="store_true", help="only measure the PyTorch baselines")
    p.add_argument("--out", help="CSV path (default: results/<gpu>/softmax_<run id>.csv)")
    return p.parse_args()


def print_summary(rows):
    """Median time, energy and power per (shape, variant), fastest first."""
    groups = defaultdict(list)
    for r in rows:
        if r["status"] == "ok":
            groups[(r["M"], r["N"], r["variant"])].append(r)

    print(f"\n{'shape':>12} {'variant':24} {'time (us)':>10} {'energy (mJ)':>12} {'power (W)':>10} {'GB/s':>7}  flags")
    for shape in sorted({(M, N) for M, N, _ in groups}, key=lambda s: s[1]):
        entries = [(v, rs) for (M, N, v), rs in groups.items() if (M, N) == shape]
        entries.sort(key=lambda e: statistics.median(r["time_per_call_s"] for r in e[1]))
        for v, rs in entries:
            med = lambda key: statistics.median(r[key] for r in rs)
            flags = sorted({f for r in rs for f in r["flags"]})
            print(
                f"{shape[0]:>6}x{shape[1]:<5} {v:24} {med('time_per_call_s') * 1e6:10.1f} "
                f"{med('energy_per_call_j') * 1e3:12.3f} {med('avg_power_w'):10.1f} "
                f"{med('achieved_gbps'):7.1f}  {', '.join(flags)}"
            )
        print()


def main():
    args = parse_args()
    shapes = [tuple(int(d) for d in s.lower().split("x")) for s in args.shapes.split(",")]
    blocks = [int(b) for b in args.blocks.split(",")]

    meter = GpuEnergyMeter()
    workload = SoftmaxWorkload(blocks, kernels=not args.no_kernels)
    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    info = {"run_id": run_id, "gpu": meter.name, "git": git_version()}
    out = args.out or f"results/{re.sub(r'[^A-Za-z0-9]+', '_', meter.name)}/softmax_{run_id}.csv"

    per_measurement = args.window + args.warmup
    upper = (len(shapes) * len(workload.variants) * args.repeats * per_measurement + args.soak) / 60
    limit = meter.power_limit_w()
    print(f"GPU: {meter.name}   code: {info['git']}   "
          f"power limit: {f'{limit:.0f} W' if limit else 'not reported'}")
    print(f"{len(workload.variants)} variants x {len(shapes)} shapes x {args.repeats} repeats "
          f"-> at most ~{upper:.1f} min (less if some variants are skipped)")
    print(f"Writing {out}")

    writer = ResultsWriter(out)
    try:
        run_sweep(workload, shapes, meter, writer, info, window_s=args.window,
                  warmup_s=args.warmup, repeats=args.repeats, seed=args.seed, soak_s=args.soak)
    finally:
        writer.close()
        print_summary(writer.rows)
        print(f"Saved {len(writer.rows)} rows to {out}")


if __name__ == "__main__":
    main()
