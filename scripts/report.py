"""build results/<gpu>/README.md, every table straight from the csvs.

run from the repo root after scripts.run_all:
    python -m scripts.report                        # every results/<gpu>/ folder
    python -m scripts.report results/NVIDIA_L40S    # one folder

the tables are generated so they can't drift from the data. don't edit the readme
by hand, rerun this.
"""

import csv
import json
import pathlib
import statistics
import sys
from collections import defaultdict

import torch

from keb.workloads import WORKLOADS
from scripts.run_all import EXPERIMENTS

# every experiment run_all can produce, in the order they appear in the report: grouped by workload
ORDER = [n for w in WORKLOADS for n in EXPERIMENTS if n.split("_")[0] == w]
TITLES = {
    "dram": "256 MB tensors, too big for L2: every call reads DRAM",
    "l2": "16 MB tensors, which stay in L2 between calls",
    "clocks": "SM clock sweep",
    "clocks_e8": "SM clock sweep, 8 experts",
    "clocks_e16": "SM clock sweep, 16 experts",
    "clocks_e256": "SM clock sweep, 256 experts",
    "fusion": "fusion ablation: R5 fused vs split into two kernels (small or input-sized intermediate)",
}
# these show up in the Capped column, so they're left out of the flags column
CAP_FLAGS = {"SwPowerCap", "sm_clock_drift"}


def med(rows, key):
    return statistics.median(float(r[key]) for r in rows)


def capped(rows):
    """average share of the window with the power cap active."""
    return statistics.mean(json.loads(r["reason_frac"] or "{}").get("SwPowerCap", 0.0) for r in rows)


def spread(rows):
    e = [float(r["energy_per_call_j"]) for r in rows]
    return (max(e) - min(e)) / statistics.median(e)


def setting(r):
    return f"{r['sm_lock_mhz']} MHz" if r["sm_lock_mhz"] else "default"


def fmt(x, digits=3):
    """about `digits` significant figures, without scientific notation."""
    if x == 0:
        return "0"
    decimals = max(0, digits - 1 - int(f"{abs(x):e}".split("e")[1]))
    return f"{x:.{decimals}f}"


def shapes_in(rows):
    seen = {}
    for r in rows:
        seen.setdefault((int(r["M"]), int(r["N"])), None)
    return list(seen)


def provenance(name, rows):
    ok = [r for r in rows if r["status"] == "ok"]
    vals = lambda key: ", ".join(sorted({r[key] for r in rows if r.get(key)})) or "-"
    flags = defaultdict(int)
    for r in ok:
        for f in filter(None, r["flags"].split(";")):
            flags[f] += 1
    temps = [float(r["temp_c_start"]) for r in ok]
    graph = "CUDA graphs" if any(r["graph_calls"] for r in ok) else "one by one from Python"
    return (f"| `{name}.csv` | {vals('run_id')} | {vals('git')} | {vals('kernel_build')} | "
            f"{len(ok)} ok, {sum(r['status'] == 'skipped' for r in rows)} skipped, "
            f"{sum(r['status'] == 'failed' for r in rows)} failed | {1 + max(int(r['repeat']) for r in ok)} | "
            f"{graph} | {min(temps):.0f}-{max(temps):.0f} °C | "
            f"{', '.join(f'{f} ×{n}' for f, n in sorted(flags.items())) or 'none'} |")


def not_measured(rows, shape):
    out = []
    for r in rows:
        line = f"{r['variant']} {r['status']} ({r['reason']})"
        # clock sweeps repeat the same skip at every setting, so list it once
        if (int(r["M"]), int(r["N"])) == shape and r["status"] != "ok" and line not in out:
            out.append(line)
    return f"\nNot measured: {'; '.join(out)}.\n" if out else ""


def variant_table(op, rows):
    """one shape at one setting: medians over rounds, fastest first."""
    workload = WORKLOADS[op](kernels=False)
    lines = ["| Variant | Time (µs) | Energy (mJ) | Power (W) | GB/s | nJ/byte | Capped | SM clock (MHz) | "
             "Start temp (°C) | Energy spread | Other flags |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    groups = defaultdict(list)
    for r in rows:
        groups[r["variant"]].append(r)
    for v, rs in sorted(groups.items(), key=lambda g: med(g[1], "time_per_call_s")):
        M, N = int(rs[0]["M"]), int(rs[0]["N"])
        min_bytes = workload.min_bytes((M, N), getattr(torch, rs[0]["dtype"]))
        flags = sorted({f for r in rs for f in r["flags"].split(";") if f and f not in CAP_FLAGS})
        lines.append(
            f"| {v} | {fmt(med(rs, 'time_per_call_s') * 1e6, 4)} | {fmt(med(rs, 'energy_per_call_j') * 1e3, 4)} | "
            f"{med(rs, 'avg_power_w'):.0f} | {med(rs, 'achieved_gbps'):.0f} | "
            f"{med(rs, 'energy_per_call_j') / min_bytes * 1e9:.3f} | {100 * capped(rs):.0f}% | "
            f"{med(rs, 'sm_mhz_mean'):.0f} | {med(rs, 'temp_c_start'):.0f} | {100 * spread(rs):.1f}% | "
            f"{', '.join(flags)} |")
    return "\n".join(lines)


def pivot(rows, settings, key, scale, label, bold_min=False):
    """variants down, settings across, the median of `key` at each setting."""
    groups = defaultdict(dict)
    for r in rows:
        groups[r["variant"]].setdefault(setting(r), []).append(r)
    lines = [f"**{label}**", "", f"| Variant | {' | '.join(settings)} |", "|---|" + "---:|" * len(settings)]
    # same order in every grid: fastest first at the first setting
    order = sorted(groups, key=lambda v: med(groups[v][settings[0]], "time_per_call_s")
                   if settings[0] in groups[v] else float("inf"))
    for v in order:
        by_setting = groups[v]
        values = {s: med(rs, key) * scale for s, rs in by_setting.items()}
        best = min(values.values())
        cells = []
        for s in settings:
            if s not in values:
                cells.append("-")
                continue
            cell = fmt(values[s], 4)
            cells.append(f"**{cell}**" if bold_min and values[s] == best else cell)
        lines.append(f"| {v} | {' | '.join(cells)} |")
    return "\n".join(lines)


def section(name, rows):
    op, kind = name.split("_", 1)
    ok = [r for r in rows if r["status"] == "ok"]
    out = [f"## {op}: {TITLES[kind]}", ""]
    for shape in shapes_in(rows):
        here = [r for r in ok if (int(r["M"]), int(r["N"])) == shape]
        out.append(f"### {op} {shape[0]} × {shape[1]}")
        out.append("")
        settings = list(dict.fromkeys(setting(r) for r in here))
        if len(settings) > 1:
            out.append(pivot(here, settings, "energy_per_call_j", 1e3,
                             "Energy per call (mJ); bold = lowest for that variant", bold_min=True))
            out.append("")
            out.append(pivot(here, settings, "time_per_call_s", 1e6, "Time per call (µs)"))
            out.append("")
            out.append(pivot(here, settings, "avg_power_w", 1, "Average power (W)"))
        else:
            out.append(variant_table(op, here))
        out.append(not_measured(rows, shape))
    return "\n".join(out)


def report(folder):
    found = {n: list(csv.DictReader(open(folder / f"{n}.csv", newline="")))
             for n in ORDER if (folder / f"{n}.csv").exists()}
    if not found:
        print(f"{folder}: no finished experiments")
        return
    out = [f"# Results: {folder.resolve().name.replace('_', ' ')}", "",
           "Generated by `python -m scripts.report` from the CSVs in this folder; don't edit by hand. "
           "How the numbers are measured, and what the flags mean: [the main README](../../README.md).", "",
           "Every value is the median over rounds. **nJ/byte** and **GB/s** use the minimum bytes "
           "(read the input once, write the output once). **Capped**: share of the window with the power cap "
           "active. **Energy spread**: (max − min) / median over rounds.", "",
           "## Data", "",
           "| File | Run | Commit | Kernel build | Rows | Rounds | Launches | Start temps | Flags (ok rows) |",
           "|---|---|---|---|---|---:|---|---|---|"]
    out += [provenance(n, rows) for n, rows in found.items()]
    first = next(r for rows in found.values() for r in rows)
    out += ["", f"GPU {first['gpu']}, driver {first['driver']}, PyTorch {first['torch']}.", ""]
    lin = folder / "linearity.txt"
    if lin.exists():
        out += ["## Linearity check", "", "Energy at 2n calls ÷ energy at n calls (should be 2), "
                "after a heat soak, alternating 4 rounds (`scripts/check_linearity.py`):", ""]
        out += [f"- {line.strip()}" for line in lin.read_text().splitlines() if "energy(2n)" in line]
        out.append("")
    out += [section(n, rows) for n, rows in found.items()]
    (folder / "README.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {folder / 'README.md'}")


if __name__ == "__main__":
    folders = [pathlib.Path(a) for a in sys.argv[1:]] or [p for p in pathlib.Path("results").iterdir() if p.is_dir()]
    for f in folders:
        report(f)
