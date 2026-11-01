#!/usr/bin/env bash
# Data-dependence of energy for memory-bound kernels (same shapes, different data patterns).
#   ./scripts/run_dist_sweep.sh   -> results_dist.csv (has a 'dist' column)
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=${BIN:-build/softmax_bench}; DEV=${DEV:-0}; N=${N:-4096}
for D in normal wide zeros const sorted_asc sorted_desc; do
  $BIN --device "$DEV" --dist "$D" --regime dram --Ns "$N" --variants S1_online,S3_block_shfl,S4_block_vec4,S7_fastmath \
       --blocks 256 --trials 5 --window 2.0 --out results_dist.csv
done
python3 - <<'PY'
import pandas as pd
d = pd.read_csv("results_dist.csv")
p = d.pivot_table(index="variant", columns="dist", values="energy_net_mJ")
print("\nnet energy per launch (mJ):\n", p.round(4).to_string())
print("\nrelative to 'normal' (%):\n", (100 * (p.div(p["normal"], axis=0) - 1)).round(1).to_string())
PY
