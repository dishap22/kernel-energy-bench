#!/usr/bin/env bash
# Sensor validation: does the sampled-power integration agree with the hardware energy counter,
# and is energy-per-launch independent of window length?  (Counter exists on Turing, not Pascal.)
# On Pascal this still checks window-length invariance of the sampled method.
#   DEV=0 ./scripts/run_validate.sh
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=${BIN:-build/softmax_bench}; DEV=${DEV:-0}
VAL_OUT=${VAL_OUT:-validate.csv}
rm -f "$VAL_OUT"   # never mix runs: the file is appended to
$BIN --device "$DEV" --validate 1 --regime dram --Ns 4096 --variants S3_block_shfl,S0_naive --blocks 256 \
     --windows 0.5,1,2,4 --warmup 2 --trials 5 --check 0 --val_out "$VAL_OUT"
VAL_OUT="$VAL_OUT" python3 - <<'PY'
import os, pandas as pd
d = pd.read_csv(os.environ["VAL_OUT"])
g = d.groupby(["variant", "window_s"]).agg(counter=("e_counter_mJ", "mean"), sampled=("e_sampled_mJ", "mean"),
        sampled_cv_pct=("e_sampled_mJ", lambda x: 100 * x.std() / x.mean()), ratio=("ratio_sampled_over_counter", "mean"))
print(g.round(4).to_string())
print("\nWant: ratio ~ 1.00 and flat vs window; sampled_cv_pct small for windows >= 2 s.")
PY
