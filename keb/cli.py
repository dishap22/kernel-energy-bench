"""the command line behind scripts/run.py: measure every variant of a workload over
a set of shapes, optionally at several gpu settings, and save the results to csv.
"""

import argparse
import contextlib
import datetime
import fnmatch
import itertools
import re
import statistics
from collections import defaultdict

import torch

from keb.energy import GpuEnergyMeter
from keb.gpu_settings import GpuSettings, describe
from keb.results import ResultsWriter, git_version
from keb.runner import run_sweep
from keb.workloads import WORKLOADS

# 64 Mi elements each (256 MB in fp32), far bigger than the L40S's 96 MB L2, so every call reads DRAM.
# only the row length changes
DEFAULT_SHAPES = "65536x1024,16384x4096,4096x16384,2048x32768"


def settings_list(text, convert):
    """'default,1800,1200' -> [None, 1800, 1200]. None means the gpu's default."""
    return [None if s.strip() == "default" else convert(s) for s in text.split(",")]


def parse_args(doc):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("workload", choices=WORKLOADS)
    p.add_argument("--shapes", default=DEFAULT_SHAPES, help="comma-separated MxN, e.g. 4096x4096,1024x8192")
    p.add_argument("--blocks", default="256", help="block sizes for the CUDA kernels, e.g. 128,256")
    p.add_argument("--window", type=float, default=10.0, help="seconds per measurement")
    p.add_argument("--warmup", type=float, default=2.0, help="seconds of warm-up before each measurement")
    p.add_argument("--repeats", type=int, default=3, help="rounds (each measures every variant once)")
    p.add_argument("--soak", type=float, default=120.0,
                   help="max seconds to heat-soak the GPU before each shape, per GPU setting (0 to skip)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-kernels", action="store_true", help="only measure the PyTorch baselines")
    p.add_argument("--variants", help="only these variants: comma-separated names or patterns, "
                                      "e.g. 'torch_fp16,S8*' (default: all)")
    p.add_argument("--no-graph", action="store_true",
                   help="launch calls one by one from Python instead of through CUDA graphs. "
                        "Short kernels may then wait on Python (flagged launch_bound)")
    p.add_argument("--sm-clocks", default="default",
                   help="SM clocks to lock to in MHz, e.g. default,1800,1200 ('default' = unlocked)")
    p.add_argument("--power-limits", default="default",
                   help="power limits in W, e.g. 350,250,150 ('default' = the GPU's default limit)")
    p.add_argument("--out", help="CSV path (default: results/<gpu>/<workload>_<run id>.csv)")
    return p.parse_args()


def print_summary(rows):
    """median time, energy and power per (gpu setting, shape, variant), fastest first."""
    groups = defaultdict(list)
    for r in rows:
        if r["status"] == "ok":
            setting = (r.get("sm_lock_mhz") or 0, r["power_limit_w"] or 0)
            groups[(setting, r["M"], r["N"], r["variant"])].append(r)

    for setting in sorted({s for s, _, _, _ in groups}):
        if len({s for s, _, _, _ in groups}) > 1:
            print(f"\n##### {describe(*setting)}")
        print(f"\n{'shape':>12} {'variant':24} {'time (us)':>10} {'energy (mJ)':>12} {'power (W)':>10} {'GB/s':>7}  flags")
        shapes = {(M, N) for s, M, N, _ in groups if s == setting}
        for shape in sorted(shapes, key=lambda s: s[1]):
            entries = [(v, rs) for (s, M, N, v), rs in groups.items() if s == setting and (M, N) == shape]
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


def main(doc):
    args = parse_args(doc)
    shapes = [tuple(int(d) for d in s.lower().split("x")) for s in args.shapes.split(",")]
    blocks = [int(b) for b in args.blocks.split(",")]
    sm_clocks = settings_list(args.sm_clocks, int)
    power_limits = settings_list(args.power_limits, float)
    # every combination of the two lists. without --sm-clocks / --power-limits it's just
    # [(None, None)], so the gpu is left alone and no sudo is needed
    settings = list(itertools.product(sm_clocks, power_limits))
    changes_gpu = settings != [(None, None)]

    meter = GpuEnergyMeter()
    meter.check_matches_torch()
    gpu = GpuSettings(meter) if changes_gpu else None
    if gpu:
        gpu.check(sm_clocks, power_limits)  # fail now, not after an hour of measuring
    workload = WORKLOADS[args.workload](blocks, kernels=not args.no_kernels)
    if args.variants:
        patterns = [v.strip() for v in args.variants.split(",")]
        workload.variants = [v for v in workload.variants
                             if any(fnmatch.fnmatchcase(v.name, p) or v.name.split("/")[0] == p for p in patterns)]
        if not workload.variants:
            raise SystemExit(f"--variants {args.variants} matches no variant")
    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    info = {"run_id": run_id, "gpu": meter.name, "git": git_version(),
            "kernel_build": workload.kernel_build,
            "driver": meter.driver_version(), "torch": torch.__version__}
    out = args.out or f"results/{re.sub(r'[^A-Za-z0-9]+', '_', meter.name)}/{workload.name}_{run_id}.csv"

    per_measurement = args.window + args.warmup
    per_setting = len(shapes) * (len(workload.variants) * args.repeats * per_measurement + args.soak)
    upper = len(settings) * per_setting / 60
    limit = meter.power_limit_w()
    print(f"GPU: {meter.name} ({meter.pci_bus_id()})   code: {info['git']}   "
          f"power limit: {f'{limit:.0f} W' if limit else 'not reported'}")
    if not changes_gpu and limit and limit != meter.default_power_limit_w():
        print(f"WARNING: the power limit isn't the default ({meter.default_power_limit_w():.0f} W); "
              "someone may have changed the GPU's settings")
    print(f"{len(workload.variants)} variants x {len(shapes)} shapes x {args.repeats} repeats"
          f"{f' x {len(settings)} GPU settings' if changes_gpu else ''} "
          f"-> at most ~{upper:.1f} min (less if some variants are skipped)")
    others = meter.other_processes()
    if others:
        print(f"WARNING: other processes are using this GPU (PIDs {', '.join(map(str, others))}); "
              "their energy will be counted as ours. Rows measured while they run are flagged other_gpu_processes")
    print(f"Writing {out}")

    writer = ResultsWriter(out)
    try:
        # the with-block puts the gpu back to defaults however the run ends
        with gpu or contextlib.nullcontext():
            for i, (sm_clock, power_limit) in enumerate(settings):
                if gpu:
                    gpu.apply(sm_clock, power_limit)
                    print(f"\n##### {describe(sm_clock, power_limit)}")
                # same inputs at every setting but a different order, so if the order
                # biases anything, it doesn't repeat the same way at every setting
                run_sweep(workload, shapes, meter, writer, {**info, "sm_lock_mhz": sm_clock or ""},
                          window_s=args.window, warmup_s=args.warmup, repeats=args.repeats,
                          seed=args.seed, order_seed=args.seed * 1000 + i, soak_s=args.soak,
                          graph=not args.no_graph)
    finally:
        writer.close()
        print_summary(writer.rows)
        print(f"Saved {len(writer.rows)} rows to {out}")
