#!/usr/bin/env bash
# Full convolution sweep: correctness (normal + relu inputs), energy sweep with per-kernel phase rows,
# torch baselines, then the input-data sweep. Shapes follow the Eval plan: ResNet-50 3x3 layers
# 56x56x64, 28x28x128, 14x14x256, 7x7x512, batch 32, stride 1, pad 1, fp32.
#   ./scripts/run_sweep.sh                 # full run (~1 h on an L40S)
#   QUICK=1 ./scripts/run_sweep.sh         # smoke test (~5 min)
#   PY=~/kernel-energy-bench/.venv/bin/python ./scripts/run_sweep.sh   # python with torch for the baselines
#   NB=128 OUT=results_n128.csv TORCH_OUT=results_torch_n128.csv ./scripts/run_sweep.sh   # inputs no longer fit in L2
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/conv_bench}
OUT=${OUT:-results.csv}
TORCH_OUT=${TORCH_OUT:-results_torch.csv}
DIST_OUT=${DIST_OUT:-results_dist.csv}
DEV=${DEV:-0}
SHAPES=${SHAPES:-64x56,128x28,256x14,512x7}
NB=${NB:-32}
BLOCKS=${BLOCKS:-128,256}
TRIALS=${TRIALS:-5}
WINDOW=${WINDOW:-2.0}
DISTS=${DISTS:-relu zeros}     # extra input distributions for step 4 ("" to skip)
PY=${PY:-python3}
if [[ "${QUICK:-0}" == "1" ]]; then SHAPES=64x56,512x7; BLOCKS=256; TRIALS=2; WINDOW=1.0; DISTS=""; fi

$BIN --list
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,power.limit,temperature.gpu --format=csv || true

echo "### 1/4 correctness vs FP64 (normal + relu inputs)"
$BIN --device "$DEV" --check_only 1 --shapes "$SHAPES" --N "$NB" --blocks "$BLOCKS" --dist normal --out check_normal.csv
$BIN --device "$DEV" --check_only 1 --shapes "$SHAPES" --N "$NB" --blocks "$BLOCKS" --dist relu --out check_relu.csv

echo "### 2/4 energy sweep (whole calls + one row per kernel of C2 / C4)"
$BIN --device "$DEV" --shapes "$SHAPES" --N "$NB" --blocks "$BLOCKS" --phases 1 --trials "$TRIALS" --window "$WINDOW" --out "$OUT"

if $PY -c "import torch" 2>/dev/null; then
  echo "### 3/4 torch baselines (K0 cuDNN benchmark=True, NHWC, unfold+GEMM, TF32)"
  CUDA_VISIBLE_DEVICES=$DEV $PY scripts/bench_torch.py --shapes "$SHAPES" --N "$NB" --trials "$TRIALS" \
    --window "$WINDOW" --out "$TORCH_OUT"
else
  echo "  no torch in '$PY' -> baselines skipped (set PY=/path/to/python-with-torch)"
fi

for d in $DISTS; do
  echo "### 4/4 input data: dist=$d (same work, different bit patterns: data-dependent power)"
  $BIN --device "$DEV" --shapes "$SHAPES" --N "$NB" --blocks 256 --trials 3 --window "$WINDOW" --dist "$d" --out "$DIST_OUT"
  if $PY -c "import torch" 2>/dev/null; then
    CUDA_VISIBLE_DEVICES=$DEV $PY scripts/bench_torch.py --shapes "$SHAPES" --N "$NB" --baselines torch_cudnn_fp32 \
      --trials 3 --window "$WINDOW" --dist "$d" --out "$DIST_OUT"
  fi
done
echo "Done -> $OUT, $TORCH_OUT, $DIST_OUT (+ check_*.csv). Next: scripts/profile_ncu.sh, scripts/plot.py"
