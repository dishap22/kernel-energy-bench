"""predict a kernel's energy at any SM clock from one ncu profile, including when the power cap kicks in.

run from the repo root (numpy only):
    python -m scripts.energy_model                    # leave-one-workload-out test, prints the tables
    python -m scripts.energy_model --out results/NVIDIA_L40S/energy_model.csv

the model, per kernel, from counts in its profile (clock-independent: bytes, instructions by class):

  time      T(f) = T_prof * tau(f) / tau(f_prof),   tau(f) = max(d, c * f_prof / f)
            d = DRAM busy share, c = max(SM, L2) busy share at the profile clock (predict_clock.py's roofline)
  power     P(f) = P0(f) + e_dram * DRAM B/s + g(f) * (e_l2 * L2 B/s + sum_c e_c * class_c rate)
            classes: FMA-pipe warp instructions, XU (exp, rsqrt) warp instructions, other warp instructions,
            shared-memory wavefronts, tensor-core FLOPs. P0(f) (static + clock tree) and g(f) (how dynamic energy per op grows with
            clock, i.e. voltage^2; g(2100) = 1) are piecewise linear in f. DRAM is on its own clock and voltage,
            so its cost doesn't scale with g.
  the cap   the GPU runs at the requested clock (or max boost for 'default') unless P(f) > the cap; then the
            firmware lowers the clock until P(f) = cap. so f_run = min(f_lock, f where P(f) = cap)
  energy    E = P(f_run) * T(f_run)

fitted on the uncapped rows only (a capped row's power is the cap, so says nothing about the costs).
test: leave one workload out (fit on the others, predict every setting of the held-out one, capped or not).
baseline: the same fit with one instruction class (all warp instructions) and no shared memory, like
scripts/profile_report.py. attention is also tested one config at a time (N, causal): with the layer's
profiles missing it is the only workload with tensor-core kernels.

known gaps: kernels that wait on DRAM latency (R2_reg_topk) look SM-bound to the time model, like in
predict_clock.py; throttling under the cap at default clocks is less efficient than a fixed lock, which the
model doesn't capture; conv profiles from before 29 nov have no clock (max boost is assumed).

data: results/<gpu>/ (softmax, layernorm, moe: energy csvs + profile_*.csv), experiments/attention/results/day2
and experiments/conv (their own csvs), and the transformer layer (experiments/transformer_layer/results, once
its scripts/profile_ncu.sh has been run). only kernels with both a profile and an energy row are used.
"""

import argparse
import collections
import csv
import json
import pathlib
import statistics

import numpy as np

KNOTS = np.array([900.0, 1200, 1500, 1800, 2100, 2520])
MAX_BOOST = 2520.0  # L40S max boost: where 'default' runs when the cap doesn't bind
CAP_W = 350.0
ATTN_PROFILE_MHZ = 1110.0  # attention's ncu ran with the default --clock-control base (L40S base clock)
CONV_PROFILE_MHZ = 2520.0  # conv's ncu ran with --clock-control none: single launches run at max boost
LOCKS = [2100, 1800, 1500, 1200, 900]
UNIT = {"fma": "warp inst", "xu": "warp inst", "other": "warp inst", "smem": "smem wavefront", "tensor": "FLOP"}


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def seconds(t):
    """profile time_s: the october profiles (softmax, layernorm) wrote ns by mistake, later ones seconds.
    no kernel here takes more than a second, so anything above 1 is ns."""
    return t * 1e-9 if t > 1 else t


def rows_of(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- data

def kernel(workload, name, dram, l2, warp, fma, xu, smem, tensor_flops, d, c, f_prof, t_prof):
    other = max(warp - fma - xu, 0.0)
    return {"workload": workload, "kernel": name, "dram": dram, "l2": l2,
            "counts": {"fma": fma, "xu": xu, "other": other, "smem": smem, "tensor": tensor_flops},
            "d": d, "c": c, "f_prof": f_prof, "t_prof": t_prof}


def load_rowops(folder):
    """softmax, layernorm, moe: medians over rounds per setting, joined with the default-clock profile."""
    prof = {}
    for path in sorted(folder.glob("profile_*.csv"), key=lambda p: ("_main" not in p.stem, p.name)):
        if path.name == "profile_energy.csv":
            continue
        for r in rows_of(path):
            if r["status"] != "ok" or r["sm_lock_mhz"]:
                continue
            key = (r["workload"], r["variant"], r["M"], r["N"])
            if key in prof:
                continue
            elems = float(r["M"]) * float(r["N"]) / 1e3
            prof[key] = kernel(
                r["workload"], f"{r['variant']}@{r['M']}x{r['N']}", num(r["dram_bytes"]), num(r["l2_bytes"]),
                num(r["warp_inst"]), num(r["fma_warp_inst_per_kelem"]) * elems, num(r["xu_warp_inst"]),
                num(r["l1tex__data_pipe_lsu_wavefronts_mem_shared.sum"]), 0.0,
                num(r["dram_throughput_pct"]) / 100,
                max(num(r["sm_throughput_pct"]), num(r["l2_throughput_pct"])) / 100,
                num(r["sm_mhz"]), seconds(num(r["time_s"])))
    groups = collections.defaultdict(list)
    for path in sorted(folder.glob("*.csv")):
        if path.name.startswith(("profile_", "clock_prediction", "energy_model")) or ".partial" in path.name:
            continue
        for r in rows_of(path):
            if r.get("status") == "ok" and "energy_per_call_j" in r:
                groups[(r["workload"], r["variant"], r["M"], r["N"], r["sm_lock_mhz"])].append(r)
    out = []
    for (w, v, M, N, lock), rs in groups.items():
        k = prof.get((w, v, M, N))
        if not k:
            continue
        med = lambda key: statistics.median(float(r[key]) for r in rs)
        capped = statistics.mean(json.loads(r["reason_frac"] or "{}").get("SwPowerCap", 0.0) for r in rs)
        out.append({**k, "lock": float(lock) if lock else None, "time": med("time_per_call_s"),
                    "energy": med("energy_per_call_j"), "power": med("avg_power_w"),
                    "f_meas": med("sm_mhz_mean"), "capped": capped > 0.05})
    return out


def lock_blocks(rows, locks=LOCKS):
    """the attention and conv sweeps have no lock column: they ran the locks in order, one block each."""
    per = len(rows) // len(locks)
    return [locks[i // per] for i in range(len(rows))]


def load_attention(day2):
    prof = attention_profiles(day2)
    out = []
    for name, causal in (("results_clocks.csv", "0"), ("results_clocks_causal.csv", "1")):
        rs = rows_of(day2 / name)
        for r, lock in zip(rs, lock_blocks(rs)):
            k = prof.get((r["variant"], r["N"], r["D"], causal))
            if k:
                out.append(measured(k, r, lock))
    return out


def attention_profiles(day2):
    """(variant, N, D, causal) -> kernel"""
    prof = {}
    for name, causal in (("ncu_metrics.csv", "0"), ("ncu_metrics_a9.csv", "0"), ("ncu_metrics_causal.csv", "1")):
        for r in rows_of(day2 / name):
            key = (r["variant"], r["N"], r["D"], causal)
            tensor = num(r["flops"]) if num(r["tensor_active_pct"]) > 0 else 0.0
            prof.setdefault(key, kernel(
                "attention", f"{r['variant']}@N{r['N']}{'c' if causal == '1' else ''}",
                num(r["dram_total_B"]), num(r["l2_B"]), num(r["warp_inst"]), num(r["ffma_thread_inst"]) / 32,
                num(r["xu_warp_inst"]), num(r["smem_wavefronts"]), tensor, num(r["dram_bw_pct"]) / 100,
                num(r["sm_pct"]) / 100, ATTN_PROFILE_MHZ, num(r["gpu_time_ns"]) * 1e-9))
    return prof


def load_conv(folder):
    prof = {}
    for name in ("ncu_metrics.csv", "ncu_metrics_torch.csv"):
        for r in rows_of(folder / name):
            fma = (num(r["ffma_thread_inst"]) + num(r["fadd_thread_inst"]) + num(r["fmul_thread_inst"])) / 32
            tensor = num(r["flops_ncu"]) if num(r["tensor_active_pct"]) > 0 else 0.0
            prof[(r["variant"], r["C"], r["H"])] = kernel(
                "conv", f"{r['variant']}@C{r['C']}H{r['H']}", num(r["dram_total_B"]), num(r["l2_B"]),
                num(r["warp_inst"]), fma, num(r["xu_warp_inst"]), num(r["smem_wavefronts"]), tensor,
                num(r["dram_bw_pct"]) / 100, np.nanmax([num(r["sm_pct"]), num(r.get("l2_pct"))]) / 100,
                # profiles made after 29 nov record the clock (sm_hz); the older ones didn't
                num(r["sm_hz"]) / 1e6 if num(r.get("sm_hz")) > 0 else CONV_PROFILE_MHZ,
                num(r["gpu_time_ns"]) * 1e-9)
    out = []
    rs = rows_of(folder / "results_clocks.csv")
    for r, lock in zip(rs, lock_blocks(rs)):
        if r["phase"] == "all" and (k := prof.get((r["variant"], r["C"], r["H"]))):
            out.append(measured(k, r, lock))
    rs = rows_of(folder / "results_clocks_torch.csv")  # 2 shapes x 5 locks, in lock order
    for r, lock in zip(rs, lock_blocks(rs)):
        if r["phase"] == "all" and (k := prof.get((r["variant"], r["C"], r["H"]))):
            out.append(measured(k, r, lock))
    return out


def layer_profiles(folder):
    prof = {}
    if not (folder / "ncu_metrics.csv").exists():
        return prof
    for r in rows_of(folder / "ncu_metrics.csv"):
        tensor = num(r["flops"]) if num(r["tensor_active_pct"]) > 0 else 0.0
        prof[(r["phase"], r["step"])] = kernel(
            "layer", f"{r['phase']}:{r['step']}", num(r["dram_total_B"]), num(r["l2_B"]), num(r["warp_inst"]),
            num(r["fma_warp_inst"]), num(r["xu_warp_inst"]), num(r["smem_wavefronts"]), tensor,
            num(r["dram_bw_pct"]) / 100, max(num(r["sm_pct"]), num(r["l2_pct"])) / 100, num(r["sm_mhz"]),
            num(r["gpu_time_ns"]) * 1e-9)
    return prof


def load_layer(folder, csv_name="results_block_kernels.csv", cap=None):
    """the transformer layer's kernels (cuBLAS GEMMs on tensor cores, attention, row ops), native setting, every
    clock: results_block_kernels.csv, joined with scripts/profile_ncu.sh's ncu_metrics.csv (nothing without it).
    with cap: one of scripts/run_power_limits.sh's files, run at default clocks under that power limit."""
    prof = layer_profiles(folder)
    if not prof or not (folder / csv_name).exists():
        return []
    out = []
    for r in rows_of(folder / csv_name):
        if r["mech"] == "native" and (k := prof.get((r["phase"], r["step"]))):
            out.append({**measured(k, r, int(r["lock_mhz"]) or None), "cap": cap or CAP_W})
    return out


def load_power_limits(layer_folder, knobs_folder, day2):
    """runs under a power limit (nvidia-smi -pl), at default clocks: never used for fitting. the layer's kernels
    (scripts/run_power_limits.sh: results_block_kernels_pl<W>.csv) and attention A9 at N=4096
    (experiments/energy_knobs_decode/results/knobs/attn_pl<W>.csv). each comes with its own default-limit rows."""
    out = []
    for path in sorted(layer_folder.glob("results_block_kernels_pl*.csv")):
        out += load_layer(layer_folder, path.name, cap=float(path.stem.split("_pl")[-1]))
    if out and not any(r["cap"] == CAP_W for r in out):
        # no same-session 350 W run: fall back to the clock sweep's default-clock rows (another session)
        out += [r for r in load_layer(layer_folder) if r["lock"] is None]
    prof = attention_profiles(day2)
    for path in sorted(knobs_folder.glob("attn_pl*.csv")) + [knobs_folder / "attn_default.csv"]:
        if not path.exists():
            continue
        cap = float(path.stem.split("_pl")[-1]) if "_pl" in path.stem else CAP_W
        groups = collections.defaultdict(list)
        for r in rows_of(path):
            groups[(r["variant"], r["N"], r["D"], r.get("causal", "0") or "0")].append(r)
        for key, rs in groups.items():
            if not (k := prof.get(key)):
                continue
            med = lambda c: statistics.median(num(r[c]) for r in rs)
            out.append({**k, "lock": None, "cap": cap, "time": med("time_us") * 1e-6,
                        "energy": med("energy_mJ") * 1e-3, "power": med("power_W"), "f_meas": med("sm_mhz"),
                        "capped": any(int(r["throttle_mask"]) & 4 for r in rs)})
    return out


def measured(k, r, lock):
    return {**k, "lock": float(lock) if lock else None,"time": num(r["time_us"]) * 1e-6, "energy": num(r["energy_mJ"]) * 1e-3,
            "power": num(r["power_W"]), "f_meas": num(r["sm_mhz"]), "capped": int(r["throttle_mask"]) & 4 > 0}


# ---------------------------------------------------------------- model

def hats(f):
    """piecewise-linear basis on KNOTS, clamped at both ends. f: array -> (n, len(KNOTS))."""
    f = np.clip(np.asarray(f, float), KNOTS[0], KNOTS[-1])
    return np.stack([np.interp(f, KNOTS, np.eye(len(KNOTS))[i]) for i in range(len(KNOTS))], axis=1)


def rates(rows, classes, t=None, f=None):
    """GB/s or G/s of dram, l2 and each class, at time t (default: each row's measured time)."""
    t = np.array([r["time"] for r in rows]) if t is None else t
    dram = np.array([r["dram"] for r in rows]) / t / 1e9
    other = np.stack([np.array([r["l2"] for r in rows]) / t / 1e9] +
                     [np.array([sum(r["counts"][c] for c in cls) for r in rows]) / t / 1e9 for cls in classes], 1)
    return dram, other


class PowerModel:
    """P = P0(f) + e_dram*dram + g(f) * (other @ e). fitted by alternating least squares on relative error."""

    def __init__(self, classes):
        self.classes = classes  # list of lists: each entry sums those count classes into one rate

    def fit(self, rows, iters=60):
        f = np.array([r["f_meas"] for r in rows])
        y = np.array([r["power"] for r in rows])
        dram, other = rates(rows, self.classes)
        H, w = hats(f), 1 / y
        live = other.max(0) > 0  # a class nobody in the training set uses can't be fitted: its cost stays 0
        g = np.ones(len(KNOTS))
        for _ in range(iters):
            # P0 knots, e_dram and the class costs, given g
            sol = nonneg_lstsq(H, np.column_stack([dram, (H @ g)[:, None] * other[:, live]]), y, w)
            e_dram, e = sol[0], np.zeros(other.shape[1])
            e[live] = sol[1:]
            # P0 knots, e_dram and g's knots, given the costs (g(2100) = 1; the costs absorb the scale)
            sol = nonneg_lstsq(H, np.column_stack([dram, H * (other @ e)[:, None]]), y, w)
            g = sol[1:] / np.interp(2100, KNOTS, sol[1:])
        sol = nonneg_lstsq(H, np.column_stack([dram, (H @ g)[:, None] * other[:, live]]), y, w, full=True)
        self.p0, self.e_dram, self.g = sol[:len(KNOTS)], sol[len(KNOTS)], g
        self.e = np.zeros(other.shape[1])
        self.e[live] = sol[len(KNOTS) + 1:]
        return self

    def power(self, rows, f, t):
        dram, other = rates(rows, self.classes, t=t)
        H = hats(f)
        return H @ self.p0 + self.e_dram * dram + (H @ self.g) * (other @ self.e)


def nonneg_lstsq(free, pos, y, w, full=False):
    """weighted least squares with the `pos` columns' coefficients kept >= 0 (drop the most negative, refit).
    returns pos's coefficients, or free's then pos's with full=True."""
    keep = np.ones(pos.shape[1], bool)
    while True:
        X = np.column_stack([free, pos[:, keep]])
        sol = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
        c = sol[free.shape[1]:]
        if (c >= 0).all():
            break
        keep[np.flatnonzero(keep)[np.argmin(c)]] = False
    coef = np.zeros(pos.shape[1])
    coef[keep] = c
    return np.concatenate([sol[:free.shape[1]], coef]) if full else coef


def time_at(k, f):
    tau = lambda x: max(k["d"], k["c"] * k["f_prof"] / x)
    return k["t_prof"] * tau(f) / tau(k["f_prof"])


def run_clock(model, k, f_lock):
    """the clock the GPU actually settles at: the lock, or lower if the cap binds there. the cap is the row's
    power limit (nvidia-smi -pl), 350 W unless it was run under a lower one."""
    cap = k.get("cap", CAP_W)
    p = lambda f: model.power([k], np.array([f]), np.array([time_at(k, f)]))[0]
    if p(f_lock) <= cap:
        return f_lock, False
    lo, hi = 300.0, f_lock
    if p(lo) > cap:
        return lo, True
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if p(mid) <= cap else (lo, mid)
    return lo, True


def predict(model, k, lock):
    f_lock = lock or MAX_BOOST
    f, capped = run_clock(model, k, f_lock)
    t = time_at(k, f)
    p = model.power([k], np.array([f]), np.array([t]))[0]
    return {"f_pred": f, "capped_pred": capped, "t_pred": t, "p_pred": p, "e_pred": p * t}


# ---------------------------------------------------------------- evaluation

FEATURES = {"new": [["fma"], ["xu"], ["other"], ["smem"], ["tensor"]],
            "baseline": [["fma", "xu", "other"], ["tensor"]]}


def usable(r):
    return all(np.isfinite([r["time"], r["energy"], r["power"], r["f_meas"], r["dram"], r["l2"], r["d"], r["c"],
                            r["t_prof"]]))


def power_limit_table(rows, full):
    """section 5: runs under a power limit, at default clocks. 'unseen' is fitted without the workload, 'all' on
    everything (only the limit is new to it). a group is a layer phase (sum of its kernels) or one attention kernel,
    compared with itself at the default 350 W limit."""
    held = {w: PowerModel(FEATURES["new"]).fit([r for r in full["rows"] if r["workload"] != w and not r["capped"]])
            for w in dict.fromkeys(r["workload"] for r in rows)}
    pred = {name: [predict(m(r), r, r["lock"]) for r in rows]
            for name, m in (("unseen", lambda r: held[r["workload"]]), ("all", lambda r: full["model"]))}
    group = lambda r: r["kernel"].split(":")[0] if r["workload"] == "layer" else r["kernel"]
    print("\npower limits (nvidia-smi -pl) at default clocks, never used for fitting. change vs the same kernels at "
          "350 W; 'unseen' = fitted without this workload, 'all' = fitted on everything (only the limit is new):")
    print("| Workload | Kernels | Limit | Measured | Predicted, unseen | Predicted, all | "
          "Energy err per kernel, unseen / all | Clock MHz: measured / unseen / all |")
    print("|---|---|---:|---|---|---|---:|---|")
    keys = list(dict.fromkeys((r["workload"], group(r)) for r in rows))
    for w, g in keys:
        idx = [i for i, r in enumerate(rows) if (r["workload"], group(r)) == (w, g)]
        caps = sorted({rows[i]["cap"] for i in idx}, reverse=True)
        if CAP_W not in caps:
            continue
        def tot(cap, e_key, t_key, src):
            ii = [i for i in idx if rows[i]["cap"] == cap]
            get = (lambda i, k: rows[i][k]) if src == "meas" else (lambda i, k: pred[src][i][k])
            e, t = sum(get(i, e_key) for i in ii), sum(get(i, t_key) for i in ii)
            f = sum(get(i, "f_meas" if src == "meas" else "f_pred") * get(i, t_key) for i in ii) / t
            return e, t, f, ii
        for cap in caps:
            if cap == CAP_W:
                continue
            cells, clocks = [], []
            for src, ek, tk in (("meas", "energy", "time"), ("unseen", "e_pred", "t_pred"), ("all", "e_pred", "t_pred")):
                e0, t0, _, _ = tot(CAP_W, ek, tk, src)
                e, t, f, ii = tot(cap, ek, tk, src)
                cells.append(f"{100 * (e / e0 - 1):+.1f}% E, {100 * (t / t0 - 1):+.1f}% T")
                clocks.append(f"{f:.0f}")
            errs = {s: np.median([abs(pred[s][i]["e_pred"] / rows[i]["energy"] - 1) for i in ii]) * 100
                    for s in ("unseen", "all")}
            print(f"| {w} | {g} | {cap:.0f} W | {cells[0]} | {cells[1]} | {cells[2]} | "
                  f"{errs['unseen']:.1f}% / {errs['all']:.1f}% | {' / '.join(clocks)} |")


def pct(xs, q):
    return float(np.percentile(np.abs(xs), q)) * 100 if len(xs) else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/NVIDIA_L40S")
    ap.add_argument("--out", help="write one row per (kernel, setting) with the held-out predictions")
    ap.add_argument("--layer", default="experiments/transformer_layer/results",
                    help="folder with the layer's results_block_kernels.csv and ncu_metrics.csv")
    a = ap.parse_args()

    rows = load_rowops(pathlib.Path(a.results))
    rows += load_attention(pathlib.Path("experiments/attention/results/day2"))
    rows += load_conv(pathlib.Path("experiments/conv"))
    rows += load_layer(pathlib.Path(a.layer))
    rows = [r for r in rows if usable(r)]
    workloads = list(dict.fromkeys(r["workload"] for r in rows))
    print("rows (kernel x setting), uncapped / capped:")
    for w in workloads:
        rs = [r for r in rows if r["workload"] == w]
        print(f"  {w:10} {sum(not r['capped'] for r in rs):4} / {sum(r['capped'] for r in rs):3}   "
              f"kernels {len({r['kernel'] for r in rs}):3}   tensor-core kernels "
              f"{len({r['kernel'] for r in rs if r['counts']['tensor'] > 0})}")

    # 1. fit on everything, to show the costs
    full = PowerModel(FEATURES["new"]).fit([r for r in rows if not r["capped"]])
    print("\nfit on all workloads (uncapped rows):")
    print("  P0(f) W:  " + "  ".join(f"{int(k)}:{p:.0f}" for k, p in zip(KNOTS, full.p0)))
    print("  g(f):     " + "  ".join(f"{int(k)}:{x:.2f}" for k, x in zip(KNOTS, full.g)))
    print(f"  DRAM {full.e_dram * 1e3:.0f} pJ/B   L2 {full.e[0] * 1e3:.0f} pJ/B   " + "   ".join(
        f"{'+'.join(c)} {x * 1e3:.3g} pJ/{UNIT[c[0]]}"
        for c, x in zip(FEATURES['new'], full.e[1:])) + "   (costs at 2100 MHz)")

    # 2. leave one workload out
    out_rows = []
    summary = []
    for held in workloads:
        train = [r for r in rows if r["workload"] != held and not r["capped"]]
        test = [r for r in rows if r["workload"] == held]
        res = {}
        for name, feats in FEATURES.items():
            m = PowerModel(feats).fit(train)
            unc = [r for r in test if not r["capped"]]
            # (a) power at the measured time and clock: the power model alone
            p_err = (m.power(unc, np.array([r["f_meas"] for r in unc]), np.array([r["time"] for r in unc]))
                     / np.array([r["power"] for r in unc]) - 1)
            # (b) the whole pipeline from the profile: clock (cap), time, energy
            preds = [predict(m, r, r["lock"]) for r in test]
            e_err = np.array([p["e_pred"] / r["energy"] - 1 for p, r in zip(preds, test)])
            t_err = np.array([p["t_pred"] / r["time"] - 1 for p, r in zip(preds, test)])
            cap_hit = np.mean([p["capped_pred"] == r["capped"] for p, r in zip(preds, test)])
            f_err = np.array([p["f_pred"] - r["f_meas"] for p, r in zip(preds, test) if r["capped"]])
            # (c) best locked clock per kernel
            hits, regrets = 0, []
            by_k = collections.defaultdict(dict)
            for p, r in zip(preds, test):
                if r["lock"] in LOCKS:
                    by_k[r["kernel"]][r["lock"]] = (p["e_pred"], r["energy"])
            for k, d in by_k.items():
                if len(d) < len(LOCKS):
                    continue
                best = min(d, key=lambda f: d[f][1])
                pick = min(d, key=lambda f: d[f][0])
                hits += pick == best
                regrets.append(d[pick][1] / d[best][1] - 1)
            res[name] = {"p_med": pct(p_err, 50), "p_p90": pct(p_err, 90), "e_med": pct(e_err, 50),
                         "e_p90": pct(e_err, 90), "t_med": pct(t_err, 50), "cap": cap_hit * 100,
                         "f_med": float(np.median(np.abs(f_err))) if len(f_err) else float("nan"),
                         "hits": f"{hits}/{len(regrets)}",
                         "reg_med": pct(np.array(regrets), 50), "reg_max": pct(np.array(regrets), 100),
                         "tensor_cost": m.e[-1] if feats[-1] == ["tensor"] else 0}
            if name == "new":
                for p, r in zip(preds, test):
                    out_rows.append({"workload": held, "kernel": r["kernel"],
                                     "lock": int(r["lock"]) if r["lock"] else "default",
                                     "capped": r["capped"], "capped_pred": p["capped_pred"],
                                     "f_meas": round(r["f_meas"]), "f_pred": round(p["f_pred"]),
                                     "time_s": r["time"], "time_pred_s": p["t_pred"],
                                     "power_w": round(r["power"], 1), "power_pred_w": round(p["p_pred"], 1),
                                     "energy_j": r["energy"], "energy_pred_j": p["e_pred"],
                                     "energy_err_%": round(100 * (p["e_pred"] / r["energy"] - 1), 1)})
        summary.append((held, res))

    print("\nleave one workload out (fit on the others, predict this one). |errors|, median (90th pct):")
    print("| Held out | Model | Power, measured time+clock | Energy, from profile | Time, from profile | "
          "Cap predicted right | Capped clock err (MHz) | Best clock right | Regret median / worst |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for held, res in summary:
        for name, x in res.items():
            print(f"| {held} | {name} | {x['p_med']:.1f}% ({x['p_p90']:.1f}%) | {x['e_med']:.1f}% ({x['e_p90']:.1f}%) | "
                  f"{x['t_med']:.1f}% | {x['cap']:.0f}% | {x['f_med']:.0f} | {x['hits']} | "
                  f"{x['reg_med']:.1f}% / {x['reg_max']:.1f}% |")
    for held, res in summary:
        if res["new"]["tensor_cost"] == 0 and any(r["counts"]["tensor"] > 0 for r in rows if r["workload"] == held):
            print(f"\nnote: with {held} held out, no training kernel uses tensor cores, so their cost is fitted as 0")

    # 3. attention is the only workload with tensor-core kernels, so held out above, their cost is unknown.
    # what it looks like once the model has seen some: hold out one attention config at a time instead
    print("\nattention, one config held out (the other configs teach the model the tensor-core cost):")
    print("| Held out | Power, measured time+clock | Energy, from profile | Cap predicted right | "
          "Capped clock err (MHz) | Tensor cost (pJ/FLOP) |")
    print("|---|---:|---:|---:|---:|---:|")
    config = lambda r: r["kernel"].split("@")[1]
    attn = [r for r in rows if r["workload"] == "attention"]
    for c in dict.fromkeys(config(r) for r in attn):
        m = PowerModel(FEATURES["new"]).fit(
            [r for r in rows if not r["capped"] and not (r["workload"] == "attention" and config(r) == c)])
        test = [r for r in attn if config(r) == c]
        unc = [r for r in test if not r["capped"]]
        p_err = (m.power(unc, np.array([r["f_meas"] for r in unc]), np.array([r["time"] for r in unc]))
                 / np.array([r["power"] for r in unc]) - 1)
        preds = [predict(m, r, r["lock"]) for r in test]
        e_err = np.array([p["e_pred"] / r["energy"] - 1 for p, r in zip(preds, test)])
        f_err = [abs(p["f_pred"] - r["f_meas"]) for p, r in zip(preds, test) if r["capped"]]
        print(f"| attention {c} | {pct(p_err, 50):.1f}% ({pct(p_err, 90):.1f}%) | {pct(e_err, 50):.1f}% "
              f"({pct(e_err, 90):.1f}%) | {100 * np.mean([p['capped_pred'] == r['capped'] for p, r in zip(preds, test)]):.0f}% | "
              f"{np.median(f_err) if f_err else float('nan'):.0f} | {m.e[-1] * 1e3:.2f} |")

    # 4. using it: pick the transformer layer's clocks from the held-out predictions (the model never saw
    # layer data), and score the picks against the measurements (whole layer = sum of its kernels alone)
    layer = [r for r in out_rows if r["workload"] == "layer"]
    if layer:
        print("\ntransformer layer, clocks picked by the model (fitted without the layer) vs the best measured,"
              " energy and time vs default clocks:")
        print("| Phase | One clock: model | One clock: best | Per kernel: model | Per kernel: best |")
        print("|---|---|---|---|---|")
        for phase in dict.fromkeys(r["kernel"].split(":")[0] for r in layer):
            rs = [r for r in layer if r["kernel"].startswith(phase + ":")]
            cell = {(r["kernel"], str(r["lock"])): r for r in rs}
            kernels = list(dict.fromkeys(r["kernel"] for r in rs))
            settings = list(dict.fromkeys(str(r["lock"]) for r in rs))
            tot = lambda s, key: sum(cell[(k, s)][key] for k in kernels)
            e0, t0 = tot("default", "energy_j"), tot("default", "time_s")
            fmt = lambda e, t, s="": f"{s}{100 * (e / e0 - 1):+.1f}% E, {100 * (t / t0 - 1):+.1f}% T"
            one = lambda key: min(settings, key=lambda s: tot(s, key))
            pm, pb = one("energy_pred_j"), one("energy_j")
            per = lambda key: {k: min(settings, key=lambda s: cell[(k, s)][key]) for k in kernels}
            km, kb = per("energy_pred_j"), per("energy_j")
            sum_at = lambda pick, key: sum(cell[(k, pick[k])][key] for k in kernels)
            print(f"| {phase} | {fmt(tot(pm, 'energy_j'), tot(pm, 'time_s'), pm + ': ')} | "
                  f"{fmt(tot(pb, 'energy_j'), tot(pb, 'time_s'), pb + ': ')} | "
                  f"{fmt(sum_at(km, 'energy_j'), sum_at(km, 'time_s'))} | {fmt(sum_at(kb, 'energy_j'), sum_at(kb, 'time_s'))} |")

    # 5. power limits: the cap in the model is just the limit. never used for fitting
    limited = [r for r in load_power_limits(pathlib.Path(a.layer),
                                            pathlib.Path("experiments/energy_knobs_decode/results/knobs"),
                                            pathlib.Path("experiments/attention/results/day2")) if usable(r)]
    if limited:
        power_limit_table(limited, {"rows": rows, "model": full})

    if a.out:
        with open(a.out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(out_rows[0]))
            wr.writeheader()
            wr.writerows(out_rows)
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
