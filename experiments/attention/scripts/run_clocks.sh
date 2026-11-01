#!/usr/bin/env bash
# Locked-SM-clock sweep (same clocks as the softmax clock sweep): where is energy lowest?
# Expectation: the memory-bound unfused rung (A2, like softmax/LayerNorm) saves energy at low clocks
# (time barely moves); the compute-bound fused rungs (A4 CUDA cores, A5-A8 tensor cores, torch flash)
# slow down roughly in proportion, so their energy-optimal clock should be higher.
# Needs passwordless `sudo nvidia-smi`. Resets clocks on exit (after kill -9: sudo nvidia-smi -rgc).
#   ./scripts/run_clocks.sh
#   CLOCKS="2100 1500 900" NS=4096 VARIANTS=2,4,6,8 ./scripts/run_clocks.sh
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=${BIN:-build/attention_bench}
OUT=${OUT:-results_clocks.csv}
TORCH_OUT=${TORCH_OUT:-results_clocks_torch.csv}
DEV=${DEV:-0}
CLOCKS=${CLOCKS:-2100 1800 1500 1200 900}
NS=${NS:-1024,4096}
D=${D:-64}
VARIANTS=${VARIANTS:-2,4,5,6,7,8,9}
SHAPE="--B ${B:-4} --H ${H:-32} --D $D --causal ${CAUSAL:-0}"
TRIALS=${TRIALS:-3}
PY=${PY:-python3}

trap 'sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null || true' EXIT INT TERM
for c in $CLOCKS; do
  echo "### SM clock locked at $c MHz"
  sudo -n nvidia-smi -i "$DEV" -lgc "$c,$c"
  $BIN --device "$DEV" --Ns "$NS" $SHAPE --variants "$VARIANTS" --blocks 128 --trials "$TRIALS" --out "$OUT"
  if $PY -c "import torch" 2>/dev/null; then
    CUDA_VISIBLE_DEVICES=$DEV $PY scripts/bench_torch.py --Ns "$NS" $SHAPE --baselines torch_flash_fp16,torch_naive_fp16 \
      --trials "$TRIALS" --out "$TORCH_OUT"
  fi
done
echo "Done -> $OUT $TORCH_OUT (the sm_mhz column holds the clock each row actually ran at)"
