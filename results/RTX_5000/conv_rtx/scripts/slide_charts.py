#!/usr/bin/env python3
"""Two slide-sized convolution charts from results.csv + results_torch.csv (total energy per call).
  python3 scripts/slide_charts.py plots/slides
-> conv_energy_1200.png    grouped bars: C0-C4, PyTorch's cuDNN pick, cuDNN's best forced algorithm, per layer
-> conv_time_energy_56.png time vs energy at 56x56 with lines of constant board power
Fonts are sized for a 1920-wide slide with the image shown about 900-960 px wide.
"""
import csv, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else "plots/slides"
os.makedirs(OUT, exist_ok=True)
r = list(csv.DictReader(open("results.csv"))) + list(csv.DictReader(open("results_torch.csv")))


def get(v, H, b=None):
    return [x for x in r if x["variant"] == v and x["H"] == H and x["phase"] == "all" and (b is None or x["block"] == b)][0]


E = lambda x: float(x["energy_mJ"])
T = lambda x: float(x["time_us"])
layers = [("56", "56×56×64"), ("28", "28×28×128"), ("14", "14×14×256"), ("7", "7×7×512")]
INK, MUTED, GRID = "#333333", "#595959", "#e3e3e3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 17, "axes.edgecolor": "#8a8a8a",
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})
# ladder = ordinal, one blue light -> dark (all >= 3:1 on white); baselines grey and orange, apart in lightness too
blues = ["#7393c9", "#5f86c4", "#4570b3", "#2f5a9a", "#1d3f73"]
GRAY, ORANGE = "#6e6e6e", "#c9731f"
best_cudnn = lambda H: min((x for x in r if x["variant"].startswith("cudnn_") and x["H"] == H and x["phase"] == "all"), key=E)
series = [("C0 naive direct", lambda H: get("C0_naive_direct", H, "256"), blues[0]),
          ("C1 tiled direct", lambda H: get("C1_tiled_direct", H), blues[1]),
          ("C2 im2col + GEMM", lambda H: get("C2_im2col_gemm", H), blues[2]),
          ("C3 implicit GEMM", lambda H: get("C3_implicit_gemm", H), blues[3]),
          ("C4 Winograd", lambda H: get("C4_winograd", H), blues[4]),
          ("PyTorch (cuDNN's pick)", lambda H: get("torch_cudnn_fp32", H), GRAY),
          ("cuDNN, best forced algorithm", best_cudnn, ORANGE)]

# chart 1: grouped bars, y cut at 300 mJ (C0's true value written on its bar)
fig, ax = plt.subplots(figsize=(9.6, 6.0))
YMAX = 300
n = len(series); w = 0.84 / n
for i, (name, fn, c) in enumerate(series):
    xs = [j - 0.42 + w * (i + 0.5) for j in range(len(layers))]
    ys = [E(fn(H)) for H, _ in layers]
    ax.bar(xs, [min(y, YMAX) for y in ys], w, color=c, edgecolor="white", linewidth=1.5, label=name, zorder=3)
    for x, y in zip(xs, ys):
        if y > YMAX:
            ax.plot([x - w / 2, x + w / 2], [YMAX - 12, YMAX - 4], color="white", lw=3, zorder=4)
            ax.text(x, YMAX - 22, f"{y:.0f}", ha="center", va="top", fontsize=12.5, color="white", rotation=90, zorder=5)
for j, (H, _) in enumerate(layers):   # values for C4 and the two baselines: the comparison the slide makes
    for i in (4, 5, 6):
        x = j - 0.42 + w * (i + 0.5); y = E(series[i][1](H))
        ax.text(x, y + 6, f"{y:.0f}", ha="center", va="bottom", fontsize=12.5, color=MUTED, rotation=90)
ax.set_xticks(range(len(layers))); ax.set_xticklabels([l for _, l in layers])
ax.set_xlabel("ResNet-50 3×3 layer, batch 32, fp32")
ax.set_ylabel("total energy per call (mJ)")
ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
ax.set_ylim(0, YMAX)
ax.legend(ncol=3, fontsize=14, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), handlelength=1.1,
          columnspacing=1.0)
fig.tight_layout(); fig.savefig(f"{OUT}/conv_energy_1200.png", dpi=200, facecolor="white"); plt.close(fig)

# chart 2: time vs energy at 56x56, dashed lines = constant board power (E = P * t)
H = "56"
pts = [("C1 tiled direct", get("C1_tiled_direct", H), blues[1]), ("C2 im2col + GEMM", get("C2_im2col_gemm", H), blues[2]),
       ("C3 implicit GEMM", get("C3_implicit_gemm", H), blues[3]), ("C4 Winograd", get("C4_winograd", H), blues[4]),
       ("PyTorch (cuDNN's pick)", get("torch_cudnn_fp32", H), GRAY), ("cuDNN Winograd (forced)", get("cudnn_winograd", H), ORANGE)]
fig, ax = plt.subplots(figsize=(9.6, 6.4))
tt = np.array([150, 1300])
for P in (150, 200, 250, 300, 350):
    ax.plot(tt, P * tt / 1000, color="#bdbdbd", lw=1.2, ls="--", zorder=1)
    tx = min(1270, 385 / P * 1000)
    ax.text(tx, P * tx / 1000 + 4, f"{P} W", fontsize=13, color="#8a8a8a", ha="right", va="bottom")
pos = {"C1 tiled direct": (920, 120, "center"), "C2 im2col + GEMM": (880, 320, "center"), "C3 implicit GEMM": (470, 108, "left"),
       "C4 Winograd": (560, 205, "center"), "PyTorch (cuDNN's pick)": (175, 150, "left"), "cuDNN Winograd (forced)": (300, 38, "left")}
for name, x, c in pts:
    ax.scatter(T(x), E(x), s=150, color=c, edgecolor="white", linewidth=2, zorder=3)
    tx, ty, ha = pos[name]
    ax.annotate(f"{name}\n{T(x):.0f} µs, {E(x):.0f} mJ", (T(x), E(x)), xytext=(tx, ty), textcoords="data",
                ha=ha, va="center", fontsize=14, color=INK, zorder=4, bbox=dict(fc="white", ec="none", pad=1.5),
                arrowprops=dict(arrowstyle="-", color="#9a9a9a", lw=1, shrinkA=4, shrinkB=7))
ax.set_xlim(150, 1300); ax.set_ylim(20, 400)
ax.set_xlabel("time per call (µs)"); ax.set_ylabel("total energy per call (mJ)")
ax.set_title("56×56×64 layer: dashed lines = constant board power", fontsize=15, color=MUTED, loc="left")
ax.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(f"{OUT}/conv_time_energy_56.png", dpi=200, facecolor="white"); plt.close(fig)
print("wrote", OUT)
