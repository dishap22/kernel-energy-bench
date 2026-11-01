#!/usr/bin/env python3
"""Where is the fastest variant NOT the most energy-efficient?  (the 'winner map')
usage: python3 scripts/winner_map.py results.csv [--max_rel 1e-5] [--outdir plots]
For each (regime, N): fastest variant, lowest-net-energy variant, lowest EDP variant (best block each).
--max_rel excludes approximate variants (e.g. S7/S8) whose max relative error exceeds the threshold."""
import argparse, os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--max_rel", type=float, default=float("inf"))
ap.add_argument("--outdir", default="plots")
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)

df = pd.read_csv(a.csv)
df = df[df.time_us.notna() & df.energy_net_mJ.notna()].copy()
df = df[(df.max_rel_err.isna()) | (df.max_rel_err <= a.max_rel)]
df["edp"] = df.energy_net_mJ * df.time_us          # mJ*us

rows = []
for (regime, N), g in df.groupby(["regime", "N"]):
    t = g.loc[g.time_us.idxmin()]
    e = g.loc[g.energy_net_mJ.idxmin()]
    d = g.loc[g.edp.idxmin()]
    # cost of picking the time-optimal config, in energy terms
    penalty = (t.energy_net_mJ / e.energy_net_mJ - 1) * 100
    rows.append(dict(regime=regime, N=N, fastest=f"{t.variant}/b{t.block}", greenest=f"{e.variant}/b{e.block}",
                     min_edp=f"{d.variant}/b{d.block}", disagree=t.variant != e.variant or t.block != e.block,
                     energy_penalty_of_fastest_pct=round(penalty, 2),
                     time_penalty_of_greenest_pct=round((e.time_us / t.time_us - 1) * 100, 2)))
out = pd.DataFrame(rows).sort_values(["regime", "N"])
print(out.to_string(index=False))
print(f"\n{out.disagree.sum()}/{len(out)} configs where fastest != most energy-efficient")
out.to_csv(f"{a.outdir}/winner_map.csv", index=False)
