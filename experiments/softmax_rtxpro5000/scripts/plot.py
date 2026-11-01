#!/usr/bin/env python3
"""Plots from results.csv.  usage: python3 scripts/plot.py results.csv [--outdir plots] [--N 32768]"""
import argparse, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--outdir", default="plots")
ap.add_argument("--N", type=int, default=0, help="N for Pareto plots (default: largest)")
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)

df = pd.read_csv(a.csv)
df = df[df.time_us.notna()]
gpu = df.gpu.iloc[0]

for regime, g in df.groupby("regime"):
    # best block per (variant, N) = lowest net energy (falls back to time if energy missing)
    key = "energy_net_mJ" if g.energy_net_mJ.notna().any() else "time_us"
    best = g.loc[g.groupby(["variant", "N"])[key].idxmin()]
    variants = sorted(best.variant.unique())

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for v in variants:
        d = best[best.variant == v].sort_values("N")
        axs[0].plot(d.N, d.time_us / (d.M * d.N) * 1e3, marker="o", label=v)   # ns per element
        if key == "energy_net_mJ":
            axs[1].plot(d.N, d.nJ_per_byte, marker="o", label=v)
    axs[0].set_ylabel("time per element (ns)"); axs[1].set_ylabel("net energy per byte moved (nJ/B)")
    for ax in axs:
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("row length N"); ax.grid(alpha=.3)
    axs[0].legend(fontsize=7)
    fig.suptitle(f"{gpu} - {regime} regime (best block per point)")
    fig.tight_layout(); fig.savefig(f"{a.outdir}/{regime}_vs_N.png", dpi=150); plt.close(fig)

    # Pareto: time vs energy at one N
    N = a.N or int(g.N.max())
    d = g[g.N == N]
    if d.empty or key != "energy_net_mJ":
        continue
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for v, dv in d.groupby("variant"):
        axs[0].errorbar(dv.time_us, dv.energy_net_mJ, xerr=dv.time_us_std, yerr=dv.energy_mJ_std,
                        fmt="o", label=v, capsize=2)
    axs[0].set_xlabel("time per launch (us)"); axs[0].set_ylabel("net energy per launch (mJ)")
    axs[0].set_title(f"time vs energy, N={N}"); axs[0].legend(fontsize=7); axs[0].grid(alpha=.3)

    ref = d[d.variant == "S3_block_shfl"]
    if not ref.empty:
        base = ref.energy_net_mJ.min()
        for v, dv in d.groupby("variant"):
            axs[1].scatter(dv.max_rel_err.clip(lower=1e-9), dv.energy_net_mJ / base, label=v)
        axs[1].set_xscale("log"); axs[1].set_xlabel("max relative error vs FP64")
        axs[1].set_ylabel("net energy / S3 energy"); axs[1].set_title("accuracy vs energy"); axs[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{a.outdir}/{regime}_pareto_N{N}.png", dpi=150); plt.close(fig)

print("plots ->", a.outdir)
