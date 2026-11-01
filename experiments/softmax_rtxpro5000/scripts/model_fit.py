#!/usr/bin/env python3
"""Does energy follow memory traffic + runtime?   E_net ~= a*DRAM_bytes + b*time   (Energy-Roofline form)
usage: python3 scripts/model_fit.py results.csv ncu_metrics_dram.csv [ncu_metrics_l2.csv ...]
       python3 scripts/model_fit.py results.csv --use-floor    # fallback: use theoretical min traffic"""
import argparse
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("results")
ap.add_argument("ncu", nargs="*")
ap.add_argument("--use-floor", action="store_true")
a = ap.parse_args()

res = pd.read_csv(a.results)
res = res[res.energy_net_mJ.notna()]
keys = ["regime", "variant_id", "block", "M", "N"]
if a.use_floor or not a.ncu:
    df = res.copy(); df["bytes"] = df.bytes_floor
    print("[using theoretical-minimum traffic (bytes_floor) as the traffic term]")
else:
    n = pd.concat([pd.read_csv(f) for f in a.ncu])
    cols = keys + ["dram_total_B"] + (["inst_executed"] if "inst_executed" in n.columns else [])
    df = res.merge(n[cols], on=keys, how="inner")
    df["bytes"] = df.dram_total_B
df = df[df.bytes.notna()]
print(f"{len(df)} points\n")

def fit(cols, label, d):
    X = np.column_stack([d[c].values for c in cols]); y = d.energy_net_mJ.values
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    ss_res = ((y - pred) ** 2).sum(); ss_tot = ((y - y.mean()) ** 2).sum()
    mape = np.mean(np.abs((y - pred) / y)) * 100
    print(f"{label:28s} R2={1 - ss_res / ss_tot:6.3f}  MAPE={mape:6.1f}%  coef={ {k: float(f'{v:.3g}') for k, v in zip(cols, coef)} }")
    return coef

d = df.copy()
for scope, dd in [("ALL", d)] + [(r, g) for r, g in d.groupby("regime")]:
    print(f"--- {scope} ({len(dd)} pts)")
    fit(["bytes"], "E ~ bytes", dd)
    fit(["time_us"], "E ~ time", dd)
    c = fit(["bytes", "time_us"], "E ~ bytes + time", dd)
    print(f"    => {c[0] * 1e9:.1f} pJ/byte moved,  {c[1] * 1e3:.1f} W effective static/time power")
    if "inst_executed" in dd.columns and dd.inst_executed.notna().all():
        dd = dd.assign(inst_M=dd.inst_executed / 1e6)
        c3 = fit(["bytes", "time_us", "inst_M"], "E ~ bytes + time + inst", dd)
        print(f"    => {c3[2] * 1e3:.1f} pJ per warp-instruction (inst_M = millions of warp instructions)")
    print()

# residuals: which variants does the model get wrong?
c = np.linalg.lstsq(np.column_stack([d.bytes, d.time_us]), d.energy_net_mJ, rcond=None)[0]
d["pred"] = d.bytes * c[0] + d.time_us * c[1]
d["resid_pct"] = (d.energy_net_mJ - d.pred) / d.pred * 100
print("mean residual % by variant (positive = uses MORE energy than traffic+time predict):")
print(d.groupby("variant").resid_pct.mean().round(1).to_string())
