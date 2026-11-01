#!/usr/bin/env python3
"""Recompute net energy with ONE fixed idle value.
The harness measures idle right after each chunk, when the GPU is still warm, so per-chunk idle drifts
(42.6 W cold vs 48-77 W after load on the RTX PRO 5000). Use the cold value for every row.
usage: python3 scripts/fix_net.py results_pro5000.csv [results_dist.csv ...] [--idle 42.6]"""
import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("csv", nargs="+")
ap.add_argument("--idle", type=float, default=42.6, help="cold idle power in W")
a = ap.parse_args()
for f in a.csv:
    d = pd.read_csv(f)
    d["idle_W"] = a.idle
    d["energy_net_mJ"] = d.energy_mJ - a.idle * d.time_us * 1e-3   # W x us = uJ -> mJ
    d["nJ_per_byte"] = d.energy_net_mJ * 1e6 / d.bytes_floor
    out = f.replace(".csv", "_fixed.csv")
    d.to_csv(out, index=False)
    print(out, len(d), "rows, min net mJ =", round(d.energy_net_mJ.min(), 3))
