#!/usr/bin/env bash
# Full sweep: correctness (normal + wide inputs), DRAM-bound energy sweep, L2-resident energy sweep.
#   ./scripts/run_sweep.sh                 # full run (~1 h with defaults)
#   QUICK=1 ./scripts/run_sweep.sh         # smoke test (~10 min)
#   DEV=1 OUT=r_gpu1.csv ./scripts/run_sweep.sh
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/softmax_bench}
OUT=${OUT:-results.csv}
DEV=${DEV:-0}
NS=${NS:-256,1024,4096,16384,32768}
BLOCKS=${BLOCKS:-128,256,512}
TRIALS=${TRIALS:-5}
WINDOW=${WINDOW:-2.0}
if [[ "${QUICK:-0}" == "1" ]]; then BLOCKS=256; TRIALS=3; WINDOW=1.0; NS=1024,32768; fi

$BIN --list >/dev/null
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,power.limit,temperature.gpu --format=csv || true

echo "### 1/3 correctness vs FP64 (normal + wide inputs)"
$BIN --device "$DEV" --check_only 1 --regime dram --target_mb 32 --Ns "$NS" --blocks 256 --dist normal --out check_normal.csv
$BIN --device "$DEV" --check_only 1 --regime dram --target_mb 32 --Ns "$NS" --blocks 256 --dist wide   --out check_wide.csv

echo "### 2/3 DRAM-bound sweep"
$BIN --device "$DEV" --regime dram --target_mb 128 --Ns "$NS" --blocks "$BLOCKS" \
     --trials "$TRIALS" --window "$WINDOW" --out "$OUT"

echo "### 3/3 L2-resident sweep"
$BIN --device "$DEV" --regime l2 --l2_frac 0.25 --Ns "$NS" --blocks "$BLOCKS" \
     --trials "$TRIALS" --window "$WINDOW" --out "$OUT"

echo "Done -> $OUT (plus check_normal.csv, check_wide.csv). Next: scripts/profile_ncu.sh, scripts/plot.py"
