#!/usr/bin/env bash
# Locked-SM-clock sweep (same clocks as the softmax and attention clock sweeps): where is energy lowest?
# Expectation: the compute-bound rungs (C1, C3, C4's GEMM, cuDNN) slow down roughly in proportion to the
# clock, so their energy-optimal clock should be high; the memory-heavy parts (C2's im2col, Winograd's
# transforms) barely slow down, like softmax/LayerNorm, and should be cheapest at low clocks. --phases 1
# measures those parts separately, so one run shows both behaviours inside the same algorithm.
# Needs passwordless `sudo nvidia-smi`. Resets clocks on exit (after kill -9: sudo nvidia-smi -rgc).
#   ./scripts/run_clocks.sh
#   CLOCKS="2100 1500 900" SHAPES=64x56 VARIANTS=1,3,4 ./scripts/run_clocks.sh
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=${BIN:-build/conv_bench}
OUT=${OUT:-results_clocks.csv}
TORCH_OUT=${TORCH_OUT:-results_clocks_torch.csv}
DEV=${DEV:-0}
CLOCKS=${CLOCKS:-2100 1800 1500 1200 900}
SHAPES=${SHAPES:-64x56,256x14}
VARIANTS=${VARIANTS:-1,2,3,4}
TRIALS=${TRIALS:-3}
PY=${PY:-python3}

trap 'sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null || true' EXIT INT TERM
for c in $CLOCKS; do
  echo "### SM clock locked at $c MHz"
  sudo -n nvidia-smi -i "$DEV" -lgc "$c,$c"
  # idle depends on the locked clock: measure it once per clock, use it for ours and torch's rows
  sleep "${IDLE_SETTLE:-20}"
  IDLE_W=$($BIN --device "$DEV" --idle_only 1 --settle 10 --idle 5 | sed -n 's/^IDLE_W=//p')
  [[ -n "$IDLE_W" ]] || { echo "idle measurement failed"; exit 1; }
  echo "idle at $c MHz: $IDLE_W W"
  $BIN --device "$DEV" --shapes "$SHAPES" --N "${NB:-32}" --variants "$VARIANTS" --phases 1 --trials "$TRIALS" --idle_W "$IDLE_W" --out "$OUT"
  if $PY -c "import torch" 2>/dev/null; then
    CUDA_VISIBLE_DEVICES=$DEV $PY scripts/bench_torch.py --shapes "$SHAPES" --N "${NB:-32}" --baselines torch_cudnn_fp32 \
      --trials "$TRIALS" --idle_W "$IDLE_W" --out "$TORCH_OUT"
  fi
done
echo "Done -> $OUT $TORCH_OUT (the sm_mhz column holds the clock each row actually ran at)"
