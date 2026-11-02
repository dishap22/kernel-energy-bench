#!/usr/bin/env python3
"""Plots for the convolution ladder (matplotlib only, no pandas).
  python3 scripts/plot.py results.csv [results_torch.csv ...] --out plots
  python3 scripts/plot.py results_dist.csv --dist_plot 1 --out plots      # data-dependent energy
Ladder rungs C0-C4 are ordinal, so they share one hue light -> dark; cuDNN forced algorithms are orange,
torch baselines gray. All four ResNet layers do the same useful FLOPs (2 N K H W C 9 = 7.4 GFLOP at N=32),
so the x axis is the layer and the lines are directly comparable.
"""
import argparse, collections, csv, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("csvs", nargs="+")
ap.add_argument("--out", default="plots")
ap.add_argument("--shape", default="64x56", help="layer (CxHW) for the Pareto plot")
ap.add_argument("--dist", default="normal")
ap.add_argument("--dist_plot", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

rows = []
for p in a.csvs:
    rows += list(csv.DictReader(open(p)))
f = lambda r, k: float(r[k]) if r.get(k, "") not in ("", "nan") else math.nan
layer = lambda r: f"{r['C']}x{r['H']}" if r["C"] == r["K"] and r["H"] == r["W"] else f"{r['C']}x{r['H']}x{r['W']}x{r['K']}"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 9})


def colors(variants):
    ladder = [v for v in variants if v[:1] == "C" and v[1:2].isdigit()]
    cud = [v for v in variants if v.startswith("cudnn")]
    tor = [v for v in variants if v.startswith("torch")]
    col, sty = {}, {}
    for i, v in enumerate(ladder):
        col[v] = plt.get_cmap("Blues")(0.35 + 0.65 * i / max(1, len(ladder) - 1))
    for i, v in enumerate(cud):
        col[v] = plt.get_cmap("Oranges")(0.35 + 0.65 * i / max(1, len(cud) - 1)); sty[v] = ":"
    for i, v in enumerate(tor):
        col[v] = ["#333333", "#666666", "#999999", "#bbbbbb"][i % 4]; sty[v] = "--"
    return col, sty


if a.dist_plot:
    # energy per call by input distribution, normalised to dist=normal: same work, different bit patterns
    by = collections.defaultdict(dict)
    for r in rows:
        if r.get("phase", "all") == "all":
            by[(r["variant"], layer(r))][r["dist"]] = f(r, "energy_mJ")
    keys = sorted(k for k in by if "normal" in by[k])
    dists = sorted({d for k in keys for d in by[k]} - {"normal"})
    fig, ax = plt.subplots(figsize=(max(7, 0.5 * len(keys)), 4.5))
    wd = 0.8 / max(1, len(dists))
    for i, d in enumerate(dists):
        ax.bar([j + i * wd for j in range(len(keys))], [by[k].get(d, math.nan) / by[k]["normal"] for k in keys],
               wd, label=f"dist={d}")
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xticks([j + wd * (len(dists) - 1) / 2 for j in range(len(keys))])
    ax.set_xticklabels([f"{v}\n{l}" for v, l in keys], rotation=90, fontsize=6)
    ax.set_ylabel("energy per call / energy with dist=normal")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "energy_vs_dist.png"), dpi=150); plt.close(fig)
    print("plots ->", a.out)
    raise SystemExit

rows = [r for r in rows if r["dist"] == a.dist]
whole = [r for r in rows if r.get("phase", "all") == "all"]
layers = sorted({layer(r) for r in whole}, key=lambda s: -int(s.split("x")[1]))   # 56 -> 7, network order
# best block per (variant, layer) by energy: one line per variant
best = {}
for r in whole:
    key = (r["variant"], layer(r))
    if key not in best or f(r, "energy_mJ") < f(best[key], "energy_mJ"):
        best[key] = r
variants = sorted({k[0] for k in best}, key=lambda v: (v.startswith("torch"), v.startswith("cudnn"), v))
color, style = colors(variants)


def per_layer(metric, ylabel, fname, logy=True):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for v in variants:
        pts = [(i, f(best[(v, l)], metric)) for i, l in enumerate(layers) if (v, l) in best]
        pts = [p for p in pts if math.isfinite(p[1])]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], style.get(v, "-"), marker="o", ms=4, lw=2,
                    color=color[v], label=v)
    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels([f"{l.split('x')[1]}x{l.split('x')[1]}x{l.split('x')[0]}" if l.count("x") == 1 else l
                        for l in layers])
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("ResNet-50 3x3 layer (H x W x C), batch " + (whole[0]["N"] if whole else "?"))
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, fname), dpi=150)
    plt.close(fig)


per_layer("time_us", "time per call (us)", "time_vs_layer.png")
per_layer("energy_mJ", "energy per call (mJ)", "energy_vs_layer.png")
per_layer("pJ_per_flop_net", "net energy per useful FLOP (pJ)", "pj_per_flop_vs_layer.png")
per_layer("pJ_per_alg_flop_net", "net energy per executed FLOP (pJ)", "pj_per_alg_flop_vs_layer.png")
per_layer("power_W", "average board power (W)", "power_vs_layer.png", logy=False)

# energy vs time at one layer
fig, ax = plt.subplots(figsize=(6, 5))
for v in variants:
    r = best.get((v, a.shape))
    if r:
        ax.errorbar(f(r, "time_us"), f(r, "energy_mJ"), xerr=f(r, "time_us_std"), yerr=f(r, "energy_mJ_std"),
                    fmt="o", ms=6, color=color[v], label=v)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("time per call (us)"); ax.set_ylabel("energy per call (mJ)")
ax.set_title(f"layer {a.shape}: energy vs time", fontsize=10)
ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(a.out, f"pareto_{a.shape}.png"), dpi=150); plt.close(fig)

# per-kernel net energy of the multi-kernel rungs (--phases 1 rows), next to the whole call's
ph = [r for r in rows if r.get("phase", "all") != "all"]
if ph:
    multi = sorted({r["variant"] for r in ph})
    fig, axs = plt.subplots(1, len(multi), figsize=(5 * len(multi), 4.5), squeeze=False)
    for ax, v in zip(axs[0], multi):
        phases = list(dict.fromkeys(r["phase"] for r in ph if r["variant"] == v))
        bottom = [0.0] * len(layers)
        cm = plt.get_cmap("tab10")
        for i, p in enumerate(phases):
            vals = []
            for l in layers:
                rr = [r for r in ph if r["variant"] == v and r["phase"] == p and layer(r) == l]
                vals.append(min((f(r, "energy_net_mJ") for r in rr), default=0.0))
            ax.bar(range(len(layers)), vals, bottom=bottom, color=cm(i), label=p)
            bottom = [b + x for b, x in zip(bottom, vals)]
        tot = [f(best[(v, l)], "energy_net_mJ") if (v, l) in best else math.nan for l in layers]
        ax.plot(range(len(layers)), tot, "k_", ms=25, mew=2, label="whole call")
        ax.set_xticks(range(len(layers))); ax.set_xticklabels(layers)
        ax.set_ylabel("net energy per call (mJ)"); ax.set_title(v, fontsize=10)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "phase_energy.png"), dpi=150); plt.close(fig)

# K5's question: Winograd vs implicit GEMM (same SGEMM kernel). Does energy follow the FLOPs or the time?
pairs = [l for l in layers if ("C4_winograd", l) in best and ("C3_implicit_gemm", l) in best]
if pairs:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    wd = 0.27
    for i, (lab, fn) in enumerate([("executed FLOPs", lambda r: f(r, "alg_flops")),
                                   ("time", lambda r: f(r, "time_us")),
                                   ("net energy", lambda r: f(r, "energy_net_mJ"))]):
        ax.bar([j + (i - 1) * wd for j in range(len(pairs))],
               [fn(best[("C4_winograd", l)]) / fn(best[("C3_implicit_gemm", l)]) for l in pairs], wd, label=lab)
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xticks(range(len(pairs))); ax.set_xticklabels(pairs)
    ax.set_ylabel("C4 Winograd / C3 implicit GEMM")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "winograd_vs_gemm.png"), dpi=150); plt.close(fig)
print("plots ->", a.out)
