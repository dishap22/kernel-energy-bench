"""turn the per-launch ncu csvs from profile_l40s.sh into one table.

  python summarize_ncu.py reports        # writes reports/summary.csv, prints a readable table

columns (all per call; torch rows sum every kernel the call launched):
  dram_x   DRAM bytes / minimum bytes (read input once + write output once)
  l2_x     L2 (lts) bytes / minimum bytes: passes over the data even when it never leaves L2
  l2_hit   L2 sector hit rate, %
  inst_M   warp instructions executed, millions
  dram_%   DRAM throughput, % of peak;  sm_%: SM throughput;  l2_%: L2 throughput  (roofline position)
  occ_%    achieved occupancy (warps active, % of peak)
  sm_mhz   SM clock during the profiled launch (check the phase B locks held)
  stalls   top 3 warp stall reasons, cycles per issued instruction
"""

import csv
import pathlib
import re
import sys

FP16 = {"torch_fp16", "S8_fp16_io"}
STALL = [re.compile(r"^smsp__average_warps?_issue_stalled_(\w+?)_per_issue_active\.ratio$"),
         re.compile(r"^smsp__average_warp_latency_issue_stalled_(\w+?)\.ratio$"),
         re.compile(r"^smsp__pcsamp_warps_issue_stalled_(\w+)$")]
IGNORE_STALLS = {"selected", "not_selected"}  # 'selected' = actually issuing, not a stall


def num(s):
    try:
        return float(str(s).replace(",", ""))
    except ValueError:
        return None


def read_kernels(path):
    with open(path, newline="") as f:
        lines = [l for l in f if not l.startswith("==")]  # ncu log lines, if any slipped in
    rows = list(csv.DictReader(lines))
    # second row holds the units; kernel rows have a kernel name
    return [r for r in rows if r.get("Kernel Name") and r.get("ID", "").strip().isdigit()]


def total(ks, metric):
    vals = [num(k.get(metric)) for k in ks]
    vals = [v for v in vals if v is not None]
    return sum(vals) if vals else None


def weighted(ks, metric):
    """duration-weighted mean, for percentages and ratios across a call's kernels."""
    pairs = [(num(k.get(metric)), num(k.get("gpu__time_duration.sum")) or 1) for k in ks]
    pairs = [(v, w) for v, w in pairs if v is not None]
    return sum(v * w for v, w in pairs) / sum(w for _, w in pairs) if pairs else None


def stalls(ks):
    for rx in STALL:
        found = {}
        for col in ks[0]:
            m = rx.match(col)
            if m and m.group(1) not in IGNORE_STALLS:
                v = weighted(ks, col)
                if v is not None:
                    found[m.group(1)] = v
        if found:
            top = sorted(found.items(), key=lambda kv: -kv[1])[:3]
            return " ".join(f"{k}:{v:.1f}" for k, v in top)
    return ""


def summarize(path):
    phase = path.parent.name
    shape, variant = path.stem.split("__")
    M, N = (int(s) for s in shape.split("x"))
    ks = read_kernels(path)
    if not ks:
        return None
    minb = 2 * M * N * (2 if variant in FP16 else 4)
    dram = (total(ks, "dram__bytes_read.sum") or 0) + (total(ks, "dram__bytes_write.sum") or 0)
    lts = total(ks, "lts__t_bytes.sum")
    dur = total(ks, "gpu__time_duration.sum")  # ns
    clk = weighted(ks, "sm__cycles_elapsed.avg.per_second")
    inst = total(ks, "smsp__inst_executed.sum")
    names = sorted({re.sub(r"\(.*", "", k["Kernel Name"])[:60] for k in ks})
    return {
        "phase": phase, "shape": shape, "variant": variant, "kernels": len(ks),
        "kernel_names": " + ".join(names),
        "grid": "/".join(k.get("launch__grid_size", k.get("Grid Size", "")) for k in ks),
        "block": "/".join(k.get("launch__block_size", k.get("Block Size", "")) for k in ks),
        "time_us": dur / 1e3 if dur else None,
        "sm_mhz": clk / 1e6 if clk else None,
        "dram_x": dram / minb if dram else None,
        "l2_x": lts / minb if lts else None,
        "l2_hit": weighted(ks, "lts__t_sector_hit_rate.pct"),
        "inst_M": inst / 1e6 if inst else None,
        "dram_%": weighted(ks, "dram__throughput.avg.pct_of_peak_sustained_elapsed"),
        "sm_%": weighted(ks, "sm__throughput.avg.pct_of_peak_sustained_elapsed"),
        "l2_%": weighted(ks, "lts__throughput.avg.pct_of_peak_sustained_elapsed"),
        "occ_%": weighted(ks, "sm__warps_active.avg.pct_of_peak_sustained_active"),
        "stalls": stalls(ks),
    }


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.2f}" if abs(v) < 10 else f"{v:.0f}"
    return str(v)


def main():
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "reports")
    rows = [r for p in sorted(root.glob("*/*__*.csv")) if (r := summarize(p))]
    if not rows:
        sys.exit(f"no ncu csvs under {root}")
    with open(root / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cols = ["variant", "time_us", "sm_mhz", "dram_x", "l2_x", "l2_hit", "inst_M", "dram_%", "sm_%", "l2_%", "occ_%", "grid", "block", "stalls"]
    key = lambda r: (r["phase"], -int(r["shape"].split("x")[0]) * int(r["shape"].split("x")[1]), int(r["shape"].split("x")[1]))
    current = None
    for r in sorted(rows, key=key):
        if (r["phase"], r["shape"]) != current:
            current = (r["phase"], r["shape"])
            print(f"\n## phase {r['phase']}  {r['shape']}\n")
            print("| " + " | ".join(cols) + " |")
            print("|" + "---|" * len(cols))
        print("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    print("\nPyTorch kernels:")
    for r in rows:
        if r["variant"].startswith("torch"):
            print(f"  {r['phase']} {r['shape']} {r['variant']}: {r['kernel_names']} grid {r['grid']} block {r['block']}")


if __name__ == "__main__":
    main()
