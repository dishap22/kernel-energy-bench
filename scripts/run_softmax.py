"""Measure every softmax variant over a set of shapes and save the results to CSV.

Run from the repo root:
    python -m scripts.run_softmax                          # full run
    python -m scripts.run_softmax --window 2 --repeats 1   # quick check
    python -m scripts.run_softmax --no-kernels             # PyTorch only, no build needed
    python -m scripts.run_softmax --sm-clocks default,1800,1200    # clock sweep (needs sudo for nvidia-smi)
    python -m scripts.run_softmax --power-limits 350,250,150       # power-limit sweep (same)

Results go to results/<gpu>/softmax_<run id>.csv unless --out is given.
"""

import argparse
import contextlib
import datetime
import itertools
import re
import statistics
from collections import defaultdict

from keb.energy import GpuEnergyMeter
from keb.gpu_settings import GpuSettings, describe
from keb.results import ResultsWriter, git_version
from keb.runner import run_sweep
from keb.workloads.softmax import SoftmaxWorkload

# Every shape is 64 Mi elements (256 MB in fp32), far bigger than the L40S's
# 96 MB L2, so each call reads from DRAM. Only the row length changes.
DEFAULT_SHAPES = "65536x1024,16384x4096,4096x16384,2048x32768"


def settings_list(text, convert):
    """'default,1800,1200' -> [None, 1800, 1200]. None means the GPU's default."""
    return [None if s.strip() == "default" else convert(s) for s in text.split(",")]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shapes", default=DEFAULT_SHAPES, help="comma-separated MxN, e.g. 4096x4096,1024x8192")
    p.add_argument("--blocks", default="256", help="block sizes for the CUDA kernels, e.g. 128,256")
    p.add_argument("--window", type=float, default=10.0, help="seconds per measurement")
    p.add_argument("--warmup", type=float, default=2.0, help="seconds of warm-up before each measurement")
    p.add_argument("--repeats", type=int, default=3, help="measurements per variant and shape")
    p.add_argument("--soak", type=float, default=120.0,
                   help="max seconds to heat-soak the GPU before measuring, per GPU setting (0 to skip)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-kernels", action="store_true", help="only measure the PyTorch baselines")
    p.add_argument("--sm-clocks", default="default",
                   help="SM clocks to lock to in MHz, e.g. default,1800,1200 ('default' = unlocked)")
    p.add_argument("--power-limits", default="default",
                   help="power limits in W, e.g. 350,250,150 ('default' = the GPU's default limit)")
    p.add_argument("--out", help="CSV path (default: results/<gpu>/softmax_<run id>.csv)")
    return p.parse_args()


def print_summary(rows):
    """Median time, energy and power per (GPU setting, shape, variant), fastest first."""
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


def main():
    args = parse_args()
    shapes = [tuple(int(d) for d in s.lower().split("x")) for s in args.shapes.split(",")]
    blocks = [int(b) for b in args.blocks.split(",")]
    sm_clocks = settings_list(args.sm_clocks, int)
    power_limits = settings_list(args.power_limits, float)
    # Every combination of the two lists. Without --sm-clocks / --power-limits this is
    # just [(None, None)]: the GPU is left exactly as it is and no sudo is needed.
    settings = list(itertools.product(sm_clocks, power_limits))
    changes_gpu = settings != [(None, None)]

    meter = GpuEnergyMeter()
    meter.check_matches_torch()
    gpu = GpuSettings(meter) if changes_gpu else None
    if gpu:
        gpu.check(sm_clocks, power_limits)  # fail now, not after an hour of measuring
    workload = SoftmaxWorkload(blocks, kernels=not args.no_kernels)
    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    info = {"run_id": run_id, "gpu": meter.name, "git": git_version()}
    out = args.out or f"results/{re.sub(r'[^A-Za-z0-9]+', '_', meter.name)}/softmax_{run_id}.csv"

    per_measurement = args.window + args.warmup
    per_setting = len(shapes) * len(workload.variants) * args.repeats * per_measurement + args.soak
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
    print(f"Writing {out}")

    writer = ResultsWriter(out)
    try:
        # The with-block puts the GPU back to its defaults however the run ends.
        with gpu or contextlib.nullcontext():
            for sm_clock, power_limit in settings:
                if gpu:
                    gpu.apply(sm_clock, power_limit)
                    print(f"\n##### {describe(sm_clock, power_limit)}")
                # Each setting gets its own sweep, so it gets its own heat soak too:
                # a lower clock or power limit settles at a different temperature.
                run_sweep(workload, shapes, meter, writer, {**info, "sm_lock_mhz": sm_clock or ""},
                          window_s=args.window, warmup_s=args.warmup, repeats=args.repeats,
                          seed=args.seed, soak_s=args.soak)
    finally:
        writer.close()
        print_summary(writer.rows)
        print(f"Saved {len(writer.rows)} rows to {out}")


if __name__ == "__main__":
    main()
