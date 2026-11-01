#!/usr/bin/env bash
# Full attention sweep: correctness (normal + peaked inputs), energy sweep (full and causal),
# torch baselines. Shapes follow the Eval plan: B=4, H=32, S=512..8k, D=64 (D=128: D=128 ./scripts/...).
#   ./scripts/run_sweep.sh                 # full run (~2.5 h with defaults on an L40S; CAUSALS=0 halves it)
#   QUICK=1 ./scripts/run_sweep.sh         # smoke test (~10 min)
#   PY=~/kernel-energy-bench/.venv/bin/python ./scripts/run_sweep.sh   # python with torch for the baselines
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/attention_bench}
OUT=${OUT:-results.csv}
TORCH_OUT=${TORCH_OUT:-results_torch.csv}
DEV=${DEV:-0}
NS=${NS:-512,1024,2048,4096,8192}
D=${D:-64}
B=${B:-4}
H=${H:-32}
CAUSALS=${CAUSALS:-0 1}
BLOCKS=${BLOCKS:-64,128}
TRIALS=${TRIALS:-5}
WINDOW=${WINDOW:-2.0}
PY=${PY:-python3}
if [[ "${QUICK:-0}" == "1" ]]; then NS=1024,4096; BLOCKS=128; TRIALS=2; WINDOW=1.0; CAUSALS=0; fi
SHAPE="--B $B --H $H --D $D"

$BIN --list
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,power.limit,temperature.gpu --format=csv || true

echo "### 1/3 correctness vs FP64 (normal + peaked inputs, full + causal)"
for c in 0 1; do
  $BIN --device "$DEV" --check_only 1 --Ns "$NS" $SHAPE --causal $c --blocks "$BLOCKS" --dist normal --out check_normal.csv
  $BIN --device "$DEV" --check_only 1 --Ns "$NS" $SHAPE --causal $c --blocks "$BLOCKS" --dist peaked --out check_peaked.csv
done

HAVE_TORCH=0; $PY -c "import torch" 2>/dev/null && HAVE_TORCH=1
[[ $HAVE_TORCH == 1 ]] || echo "  no torch in '$PY' -> baselines skipped (set PY=/path/to/python-with-torch)"
for c in $CAUSALS; do
  echo "### 2/3 energy sweep, causal=$c"
  $BIN --device "$DEV" --Ns "$NS" $SHAPE --causal $c --blocks "$BLOCKS" --trials "$TRIALS" --window "$WINDOW" --out "$OUT"
  if [[ $HAVE_TORCH == 1 ]]; then
    echo "### 3/3 torch baselines (K0 eager naive, SDPA backends), causal=$c"
    CUDA_VISIBLE_DEVICES=$DEV $PY scripts/bench_torch.py --Ns "$NS" $SHAPE --causal $c --trials "$TRIALS" \
      --window "$WINDOW" --out "$TORCH_OUT"
  fi
done
echo "Done -> $OUT, $TORCH_OUT (+ check_*.csv). Next: scripts/profile_ncu.sh, scripts/plot.py"
