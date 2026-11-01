#!/usr/bin/env python3
"""Plots for the attention ladder (matplotlib only, no pandas).
  python3 scripts/plot.py results.csv [results_torch.csv ...] --out plots
Ladder rungs A0-A9 are ordinal, so they share one hue light -> dark; torch baselines are gray.
"""
import argparse, collections, csv, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("csvs", nargs="+")
ap.add_argument("--out", default="plots")
ap.add_argument("--N", type=int, default=4096, help="sequence length for the Pareto plot")
ap.add_argument("--dist", default="normal")
ap.add_argument("--causal", type=int, default=0)
a = ap.parse_args()
a.out = a.out + ("_causal" if a.causal else "")
os.makedirs(a.out, exist_ok=True)

rows = []
for p in a.csvs:
    for r in csv.DictReader(open(p)):
        if r["dist"] == a.dist and int(r.get("causal", 0) or 0) == a.causal:
            rows.append(r)
f = lambda r, k: float(r[k]) if r[k] not in ("", "nan") else math.nan

# best block per (variant, N) by energy: one line per variant
best = {}
for r in rows:
    key = (r["variant"], int(r["N"]))
    if key not in best or f(r, "energy_mJ") < f(best[key], "energy_mJ"):
        best[key] = r
variants = sorted({k[0] for k in best}, key=lambda v: (v.startswith("torch"), v))
ladder = [v for v in variants if not v.startswith("torch")]
cmap = plt.get_cmap("Blues")
color = {v: cmap(0.35 + 0.65 * i / max(1, len(ladder) - 1)) for i, v in enumerate(ladder)}
grays = ["#555555", "#888888", "#aaaaaa", "#333333", "#777777", "#999999"]
style = {}
for i, v in enumerate(x for x in variants if x.startswith("torch")):
    color[v] = grays[i % len(grays)]
    style[v] = "--"

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 9})


def per_N(metric, ylabel, fname, logy=True):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for v in variants:
        pts = sorted((n, f(r, metric)) for (vv, n), r in best.items() if vv == v)
        pts = [p for p in pts if math.isfinite(p[1])]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], style.get(v, "-"), marker="o", ms=4, lw=2,
                    color=color[v], label=v)
    ax.set_xscale("log", base=2)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(f"sequence length S ({'causal' if a.causal else 'full'} attention)")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, fname), dpi=150)
    plt.close(fig)


per_N("time_us", "time per call (us)", "time_vs_N.png")
per_N("energy_mJ", "energy per call (mJ)", "energy_vs_N.png")
per_N("pJ_per_flop_net", "net energy per FLOP (pJ)", "pj_per_flop_vs_N.png")
per_N("power_W", "average board power (W)", "power_vs_N.png", logy=False)

# energy vs time at one N: points below the diagonal-ish trend are "cheaper than their speed suggests"
fig, ax = plt.subplots(figsize=(6, 5))
for v in variants:
    r = best.get((v, a.N))
    if not r:
        continue
    ax.errorbar(f(r, "time_us"), f(r, "energy_mJ"), xerr=f(r, "time_us_std"), yerr=f(r, "energy_mJ_std"),
                fmt="o", ms=6, color=color[v], label=v)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("time per call (us)"); ax.set_ylabel("energy per call (mJ)")
ax.set_title(f"N = {a.N}: energy vs time", fontsize=10)
ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(a.out, f"pareto_N{a.N}.png"), dpi=150); plt.close(fig)
print("plots ->", a.out)
