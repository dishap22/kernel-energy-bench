"""the energy model's end-to-end test: pick a real MoE model's serving clock from profiles alone.

scripts/energy_model.py (main fit: every workload, both harnesses; it has never seen these models) predicts every
kernel of a prefill and of a decode step (profile_phases.sh's ncu profiles) at each clock, and the sums are compared
with what serve_energy.py measured on the whole model. runs anywhere (numpy only), from any directory:
    python experiments/moe_model/predict_serve.py

eager Hugging Face launches every kernel from Python, so part of a decode step is the GPU waiting on the CPU. a
sum over kernels misses that, so each kernel takes max(c, its GPU time), with one CPU cost per launch c fitted per
(model, mix, phase) to the time measured at DEFAULT clocks only. while waiting, the GPU draws P0(f), the model's
power with no work. the measured locked-clock runs are never used, so every locked-clock number is a prediction.
the table also gives the plain sum over kernels (no CPU term), to show what the CPU term does.
"""

import argparse
import collections
import csv
import math
import os
import pathlib
import statistics
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from scripts.energy_model import MAX_BOOST, hats, kernel, main_fit, predict  # noqa: E402

MIXES = {"prompt": (16, 2048, 16), "chat": (32, 512, 128), "gen": (32, 128, 512)}  # as profile_phases.py
SETTINGS = [("default", None), ("1800", 1800), ("1500", 1500), ("1200", 1200), ("900", 900)]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def load_profile(path):
    ks = []
    for r in csv.DictReader(open(path, newline="")):
        f = num(r["sm_hz"]) / 1e6
        k = kernel("serve", r["kernel"], num(r["dram_B"]), num(r["l2_B"]), num(r["warp_inst"]),
                   num(r["fma_warp_inst"]), num(r["xu_warp_inst"]), num(r["smem_wavefronts"]), num(r["tensor_ops"]),
                   num(r["dram_pct"]) / 100, np.nanmax([num(r["sm_pct"]), num(r["l2_pct"])]) / 100,
                   f if math.isfinite(f) and f > 0 else MAX_BOOST, num(r["time_s"]))
        ks.append((k, int(r["count"])))
    return ks


def load_measured(model_short):
    """serve_energy.py's medians over rounds: {(mix, setting, phase): (energy J, time s)} per prefill call or per
    decode step. the newest serve csv of the model."""
    files = sorted(HERE.glob(f"results/serve_{model_short}_*.csv"))
    if not files:
        return {}, None
    groups = collections.defaultdict(list)
    for r in csv.DictReader(open(files[-1], newline="")):
        groups[(r["mix"], r["setting"], r["phase"])].append(r)
    out = {}
    for (mix, setting, phase), rs in groups.items():
        steps = 1 if phase == "prefill" else int(rs[0]["G"]) - 1
        out[(mix, setting, phase)] = (statistics.median(float(r["energy_j"]) for r in rs) / steps,
                                      statistics.median(float(r["time_s"]) for r in rs) / steps)
    return out, files[-1]


def phase_prediction(model, ks, w0):
    """per setting: GPU-only and with-CPU energy and time of one call, plus the fitted CPU cost per launch."""
    per = {name: [predict(model, k, lock) for k, _ in ks] for name, lock in SETTINGS}
    n = [c for _, c in ks]
    t_def = np.array([p["t_pred"] for p in per["default"]])
    # c: sum(n * max(c, t)) = w0 at default clocks (0 if the kernels alone already take longer)
    c = 0.0
    if w0 and w0 > float(np.dot(n, t_def)):
        lo, hi = 0.0, w0 / sum(n)
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if np.dot(n, np.maximum(mid, t_def)) < w0 else (lo, mid)
        c = (lo + hi) / 2
    res = {}
    for name, lock in SETTINGS:
        t = np.array([p["t_pred"] for p in per[name]])
        e = np.array([p["e_pred"] for p in per[name]])
        idle = float(np.dot(n, np.maximum(0.0, c - t)))
        p0 = float((hats([lock or MAX_BOOST]) @ model.p0)[0])
        res[name] = {"e_gpu": float(np.dot(n, e)), "t_gpu": float(np.dot(n, t)),
                     "e": float(np.dot(n, e)) + p0 * idle, "t": float(np.dot(n, t)) + idle}
    return res, c


def pct(a, b):
    return f"{100 * (a / b - 1):+.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles", default=str(HERE / "results" / "profiles"))
    ap.add_argument("--out", default=str(HERE / "results" / "predict_serve.csv"))
    a = ap.parse_args()
    profiles = pathlib.Path(a.profiles).resolve()
    out_path = pathlib.Path(a.out).resolve()
    os.chdir(REPO)  # energy_model's data paths are relative to the repo root
    model = main_fit()

    found = collections.defaultdict(dict)  # model short name -> {(phase, mix): path}
    for p in sorted(profiles.glob("*_*_*.csv")):  # <model>_<phase>_<mix>.csv
        short, phase, mix = p.stem.rsplit("_", 2)
        if phase in ("prefill", "decode") and mix in MIXES:
            found[short][(phase, mix)] = p
    if not found:
        raise SystemExit(f"no profiles in {profiles}: run profile_phases.sh on the GPU server first")

    out_rows = []
    for short, profs in found.items():
        measured, src = load_measured(short)
        print(f"\n## {short}   (measured: {src.name if src else 'none'})")
        print("\nper call (prefill) or per decode step; CPU cost per launch fitted at default clocks only:")
        print("| Mix | Phase | Kernels | GPU busy at default | CPU per launch | Setting | Energy: measured / predicted "
              "(kernels only) | Time: measured / predicted (kernels only) |")
        print("|---|---|---:|---:|---:|---|---|---|")
        pred = {}
        for (phase, mix), path in sorted(profs.items(), key=lambda x: (list(MIXES).index(x[0][1]), x[0][0] != "prefill")):
            ks = load_profile(path)
            w0 = measured.get((mix, "default", phase), (None, None))[1]
            res, c = phase_prediction(model, ks, w0)
            pred[(mix, phase)] = res
            busy = f"{100 * res['default']['t_gpu'] / w0:.0f}%" if w0 else "-"
            for name, _ in SETTINGS:
                r, m = res[name], measured.get((mix, name, phase))
                e_cell = (f"{m[0]:.3g} J / {r['e']:.3g} J ({pct(r['e'], m[0])}) ({r['e_gpu']:.3g} J)" if m
                          else f"- / {r['e']:.3g} J ({r['e_gpu']:.3g} J)")
                t_cell = (f"{m[1] * 1e3:.3g} / {r['t'] * 1e3:.3g} ms ({pct(r['t'], m[1])}) ({r['t_gpu'] * 1e3:.3g} ms)"
                          if m else f"- / {r['t'] * 1e3:.3g} ms")
                first = name == "default"
                print(f"| {mix if first else ''} | {phase if first else ''} | "
                      f"{sum(n for _, n in ks) if first else ''} | {busy if first else ''} | "
                      f"{f'{c * 1e6:.1f} us' if first else ''} | {name} | {e_cell} | {t_cell} |")
                out_rows.append({"model": short, "mix": mix, "phase": phase, "setting": name,
                                 "kernels": sum(n for _, n in ks), "cpu_per_launch_s": c,
                                 "energy_meas_j": m[0] if m else "", "time_meas_s": m[1] if m else "",
                                 "energy_pred_j": r["e"], "time_pred_s": r["t"],
                                 "energy_pred_gpu_only_j": r["e_gpu"], "time_pred_gpu_only_s": r["t_gpu"]})

        # whole requests: prefill + (G - 1) decode steps, against default clocks
        print("\nwhole request batch (prefill + G-1 decode steps), change vs default clocks: energy, latency")
        print("| Mix | Setting | Measured | Predicted | Predicted, kernels only |")
        print("|---|---|---|---|---|")
        picks = []
        for mix, (B, P, G) in MIXES.items():
            if (mix, "prefill") not in pred or (mix, "decode") not in pred:
                continue
            def total(src, name, ek="e", tk="t"):
                if src == "meas":
                    pm, dm = measured.get((mix, name, "prefill")), measured.get((mix, name, "decode"))
                    return (pm[0] + (G - 1) * dm[0], pm[1] + (G - 1) * dm[1]) if pm and dm else None
                pr, dr = pred[(mix, "prefill")][name], pred[(mix, "decode")][name]
                return pr[ek] + (G - 1) * dr[ek], pr[tk] + (G - 1) * dr[tk]
            base = {s: total(s, "default") for s in ("meas", "pred")}
            base["gpu"] = total("pred", "default", "e_gpu", "t_gpu")
            cells = collections.defaultdict(dict)
            for name, _ in SETTINGS:
                vals = {"meas": total("meas", name), "pred": total("pred", name),
                        "gpu": total("pred", name, "e_gpu", "t_gpu")}
                fmt = {k: f"{pct(v[0], base[k][0])} E, {pct(v[1], base[k][1])} T" if v and base[k] else "-"
                       for k, v in vals.items()}
                for k, v in vals.items():
                    if v:
                        cells[k][name] = v[0]
                print(f"| {mix if name == 'default' else ''} | {name} | {fmt['meas']} | {fmt['pred']} | {fmt['gpu']} |")
            best = {k: min(v, key=v.get) for k, v in cells.items() if v}
            if "meas" in best:
                regret = {k: 100 * (cells["meas"][best[k]] / cells["meas"][best["meas"]] - 1) for k in ("pred", "gpu")}
                picks.append((mix, best, regret))
        if picks:
            print("\ncheapest single clock per mix: measured vs the model's pick (regret = measured extra energy):")
            print("| Mix | Measured best | Model's pick | Regret | Kernels-only pick | Regret |")
            print("|---|---|---|---:|---|---:|")
            for mix, best, regret in picks:
                print(f"| {mix} | {best['meas']} | {best['pred']} | {regret['pred']:.1f}% | {best['gpu']} | "
                      f"{regret['gpu']:.1f}% |")

    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
