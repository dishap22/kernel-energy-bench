"""predict each kernel's energy-optimal SM clock from ONE ncu profile, and score it against the clock sweep.

  python predict_clock.py reports/summary.csv softmax_clocks.csv [--calib torch@16384x4096]
  python predict_clock.py results/NVIDIA_L40S/profile_softmax_main.csv results/NVIDIA_L40S/softmax_clocks.csv

idea: a launch's time has a part that doesn't care about the SM clock (DRAM) and a part that
scales with it (SM work, and L2, which runs on the core clock on the L40S). one profile at clock f0
gives the size of each as a share of peak throughput:
    d = dram_% / 100        c = max(sm_%, l2_%) / 100
so the time at clock f, relative to f0, is predicted as
    roofline:  T(f) ∝ max(d, c * f0 / f)       (the two overlap perfectly)
    serial:    T(f) ∝ d + c * f0 / f           (they don't overlap at all)
the knee f* = f0 * c / d is where lowering the clock starts to cost time.

power at each clock comes from ONE calibration kernel's measured power curve (relative to 2100 MHz),
so energy E(f) ∝ P_cal(f) * T(f), and the predicted optimum is the argmin over the locked clocks.
the calibration kernel is left out of the score.

score per (shape, variant), against the sweep medians:
  hit        predicted optimum == measured optimum
  regret_%   extra energy from running at the predicted optimum instead of the measured one
  time_err_% mean |predicted - measured| time over the locked clocks, with predictions anchored at 2100 MHz
"""

import argparse
import collections
import csv
import statistics

LOCKS = [2100, 1800, 1500, 1200, 900]  # the sweep's locked clocks; 'default' is capped/unlocked, so left out


def load_sweep(path):
    d = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r["status"] != "ok" or not r["sm_lock_mhz"]:
            continue
        variant = r["variant"].split("/")[0]  # "S3_block_shfl/b256" -> "S3_block_shfl"
        t, e = float(r["time_per_call_s"]), float(r["energy_per_call_j"])
        d[(f"{r['M']}x{r['N']}", variant, int(float(r["sm_lock_mhz"])))].append((t, e))
    return {k: (statistics.median(t for t, _ in v), statistics.median(e for _, e in v)) for k, v in d.items()}


def load_profiles(path, phase="A"):
    """reads either this kit's reports/summary.csv or the repo's results/<gpu>/profile_softmax_main.csv."""
    out = {}
    for r in csv.DictReader(open(path)):
        f = lambda k: float(r[k]) if r.get(k) not in (None, "", "-") else None
        if "phase" in r:  # this kit's summary.csv
            if r["phase"] != phase:
                continue
            out[(r["shape"], r["variant"])] = {"f0": f("sm_mhz"), "dram": f("dram_%"), "sm": f("sm_%"), "l2": f("l2_%")}
        else:  # scripts/profile.py: one row per config, default clocks only
            if r.get("status") != "ok" or r.get("sm_lock_mhz"):
                continue
            out[(f"{r['M']}x{r['N']}", r["variant"].split("/")[0])] = {
                "f0": f("sm_mhz"), "dram": f("dram_throughput_pct"), "sm": f("sm_throughput_pct"),
                "l2": f("l2_throughput_pct")}
    return out


def time_model(p, kind):
    d = (p["dram"] or 0) / 100
    c = max(p["sm"] or 0, p["l2"] or 0) / 100
    f0 = p["f0"]
    if kind == "roofline":
        return lambda f: max(d, c * f0 / f)
    return lambda f: d + c * f0 / f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summary")
    ap.add_argument("sweep")
    ap.add_argument("--calib", default="torch@16384x4096", help="variant@shape whose power curve is used")
    ap.add_argument("--out", default="clock_prediction.csv")
    a = ap.parse_args()

    sweep = load_sweep(a.sweep)
    prof = load_profiles(a.summary)
    cal_v, cal_s = a.calib.split("@")
    p_cal = {f: sweep[(cal_s, cal_v, f)][1] / sweep[(cal_s, cal_v, f)][0] for f in LOCKS}
    p_rel = {f: p_cal[f] / p_cal[2100] for f in LOCKS}
    print("calibration power curve (W):", {f: round(p, 1) for f, p in p_cal.items()})

    rows = []
    pairs = sorted({(s, v) for s, v, _ in sweep})
    for shape, variant in pairs:
        if (shape, variant) == (cal_s, cal_v):
            continue
        p = prof.get((shape, variant))
        meas = {f: sweep.get((shape, variant, f)) for f in LOCKS}
        if not p or p["f0"] is None or p["dram"] is None or any(v is None for v in meas.values()):
            continue
        e_meas = {f: meas[f][1] for f in LOCKS}
        best = min(LOCKS, key=e_meas.get)
        row = {"shape": shape, "variant": variant, "measured_opt": best,
               "knee_mhz": round(p["f0"] * max(p["sm"] or 0, p["l2"] or 0) / p["dram"]) if p["dram"] else None}
        for kind in ("roofline", "serial"):
            T = time_model(p, kind)
            t_pred = {f: meas[2100][0] * T(f) / T(2100) for f in LOCKS}
            pred = min(LOCKS, key=lambda f: p_rel[f] * t_pred[f])
            row[f"{kind}_opt"] = pred
            row[f"{kind}_hit"] = pred == best
            row[f"{kind}_regret_%"] = round(100 * (e_meas[pred] / e_meas[best] - 1), 1)
            row[f"{kind}_time_err_%"] = round(100 * statistics.mean(abs(t_pred[f] / meas[f][0] - 1) for f in LOCKS[1:]), 1)
        rows.append(row)

    if not rows:
        raise SystemExit("no (shape, variant) in both the profile summary (phase A) and the sweep")
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cols = list(rows[0])
    print("\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    for kind in ("roofline", "serial"):
        hits = sum(r[f"{kind}_hit"] for r in rows)
        print(f"\n{kind}: optimum hit {hits}/{len(rows)}, "
              f"median energy regret {statistics.median(r[f'{kind}_regret_%'] for r in rows)}%, "
              f"worst {max(r[f'{kind}_regret_%'] for r in rows)}%, "
              f"median time error {statistics.median(r[kind + '_time_err_%'] for r in rows):.1f}%")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
