"""tables for the below-900 MHz clock sweep (scripts/run_low_clocks.sh).

    python -m scripts.low_clocks_report                       # results/*/*_clocks*_low.csv (and unfinished .partial.csv)
    python -m scripts.low_clocks_report a.csv b.csv           # any keb csvs, e.g. the ones `run_low_clocks.sh check` makes

per kernel and SM clock lock: median energy, time and power over the repeats, % vs this session's 900 MHz rows,
and the SM clock the GPU actually ran at. the cheapest lock is marked *. warns when a lock didn't hold (keb's
sm_clock_off_lock flag) or the memory clock left its maximum. the anchors (default, 900 and 1200 MHz) are also
compared with the earlier sweep's medians, which shows how far this session drifted from it.
stdlib only, so it runs anywhere.
"""

import argparse
import collections
import csv
import glob
import math
import pathlib
import statistics

# the earlier sweep each new step extends (same kernels and shape), for the drift check on the anchors
EARLIER = {
    "softmax_clocks_low": "results/NVIDIA_L40S/softmax_clocks.csv",
    "layernorm_clocks_low": "results/NVIDIA_L40S/layernorm_clocks.csv",
    "moe_clocks_e8_low": "results/NVIDIA_L40S/moe_clocks_e8.csv",
    "decode_clocks_low": "experiments/final_results/l40s_keb/decode_clk_1_decode_clk.csv",
    "layer_decode_clocks_low": "experiments/final_results/l40s_keb/layer_clk_1_layer_clk.csv",
}
ANCHORS = (0, 1200, 900)  # 0 = default (unlocked)


def load(path):
    """(workload, shape, variant) -> lock (0 = default) -> the ok rows"""
    d = collections.defaultdict(lambda: collections.defaultdict(list))
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["status"] == "ok":
                lock = int(float(r["sm_lock_mhz"])) if r["sm_lock_mhz"] else 0
                d[(r["workload"], f"{r['M']}x{r['N']}", r["variant"])][lock].append(r)
    return d


def med(rows, key):
    vals = [float(r[key]) for r in rows if r.get(key) not in ("", None)]
    return statistics.median(vals) if vals else math.nan


def pct(a, b):
    return 100 * (a / b - 1) if b and not math.isnan(a) and not math.isnan(b) else math.nan


def fmt_pct(x):
    return "" if math.isnan(x) else f"{x:+.1f}%"


def lock_name(lock):
    return "default" if lock == 0 else f"{lock} MHz"


def report(path):
    step = pathlib.Path(path).name.removesuffix(".csv").removesuffix(".partial")
    data = load(path)
    earlier_path = EARLIER.get(step)
    earlier = load(earlier_path) if earlier_path and pathlib.Path(earlier_path).exists() else {}
    max_mem = max((float(r["mem_mhz_max"]) for locks in data.values() for rows in locks.values() for r in rows
                   if r["mem_mhz_max"]), default=math.nan)
    print(f"\n=================== {path}" + ("   (unfinished)" if ".partial" in path else ""))
    summary = []
    for (workload, shape, variant), locks in sorted(data.items()):
        E = {k: med(v, "energy_per_call_j") * 1e3 for k, v in locks.items()}
        T = {k: med(v, "time_per_call_s") * 1e6 for k, v in locks.items()}
        best = min((k for k in E if k), key=lambda k: E[k], default=None)  # cheapest locked clock
        ref = 900 if 900 in E else None
        print(f"\n{workload} {shape} {variant}")
        print(f"  {'setting':>9} {'n':>2} {'energy mJ':>10} {'vs 900':>8} {'time us':>10} {'vs 900':>8} "
              f"{'power W':>8} {'SM MHz':>7} {'mem MHz':>8}  flags")
        for k in sorted(locks, key=lambda k: (k != 0, -k)):
            rows = locks[k]
            flags = collections.Counter(f for r in rows for f in r["flags"].split(";") if f)
            sm = med(rows, "sm_mhz_mean")
            mem_min = min((float(r["mem_mhz_min"]) for r in rows if r["mem_mhz_min"]), default=math.nan)
            print(f"  {lock_name(k):>9} {len(rows):>2} {E[k]:10.3f} {fmt_pct(pct(E[k], E.get(ref))):>8} "
                  f"{T[k]:10.1f} {fmt_pct(pct(T[k], T.get(ref))):>8} {med(rows, 'avg_power_w'):8.1f} "
                  f"{sm:7.0f} {mem_min:8.0f}  {' '.join(f'{f}x{n}' for f, n in sorted(flags.items()))}"
                  + ("   <- cheapest lock" if k == best else ""))
            if k and "sm_clock_off_lock" in flags:
                print(f"  !! lock did not hold at {k} MHz in {flags['sm_clock_off_lock']} of {len(rows)} rows "
                      f"(SM ran at {sm:.0f} MHz)")
            if mem_min < max_mem - 100:
                print(f"  !! memory clock dropped to {mem_min:.0f} MHz at {lock_name(k)} (max {max_mem:.0f})")
        old = earlier.get((workload, shape, variant), {})
        drift = [f"{lock_name(k)} {fmt_pct(pct(E[k], med(old[k], 'energy_per_call_j') * 1e3))}"
                 for k in ANCHORS if k in E and k in old]
        if drift:
            print(f"  energy vs the earlier sweep ({earlier_path}): {', '.join(drift)}")
        if best is not None and ref is not None:
            summary.append((workload, variant, best, pct(E[best], E[ref]), pct(T[best], T[ref])))
    if summary:
        print(f"\n  cheapest lock per kernel ({step}), vs 900 MHz in this session:")
        for workload, variant, best, de, dt in summary:
            print(f"    {workload:12} {variant:24} {best:>4} MHz   energy {fmt_pct(de):>7}   time {fmt_pct(dt):>7}")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csvs", nargs="*", help="keb result csvs (default: results/*/*_clocks*_low.csv and .partial.csv)")
    paths = p.parse_args().csvs or sorted(glob.glob("results/*/*_clocks*_low.csv") +
                                          glob.glob("results/*/*_clocks*_low.partial.csv"))
    if not paths:
        raise SystemExit("no results/*/*_clocks*_low.csv yet (bash scripts/run_low_clocks.sh)")
    summary = [s for path in paths for s in report(path)]
    below = [s for s in summary if s[2] < 900]
    print(f"\n{len(below)} of {len(summary)} kernels are cheapest below 900 MHz")


if __name__ == "__main__":
    main()
