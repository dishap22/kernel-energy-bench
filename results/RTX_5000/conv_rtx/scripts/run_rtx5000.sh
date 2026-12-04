#!/usr/bin/env bash
# Convolution ladder on the RTX PRO 5000 (Blackwell sm_120, 110 SMs, 300 W cap). No root on that server, so no
# clock locks: everything runs at the default clock (expect most rows at the 300 W cap, throttle_mask 4).
# Run from a FRESH copy of experiments/conv (no result CSVs in it):
#   nohup bash scripts/run_rtx5000.sh > run_rtx.log 2>&1 &
#   tail -f run_rtx.log
# Steps: build (sm_120 + cuDNN) -> correctness on all layers -> ~3 min heat soak -> energy sweep (one idle value
# for every run) + torch baselines + input data -> Nsight Compute (if allowed) -> plots (if matplotlib) -> one .tgz.
# Override: PY=/path/to/python  DEV=1 (GPU index)  CUDA=/usr/local/cuda-13.x  SOAK=180 (s)  SKIP_NCU=1
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH=${CUDA:-/usr/local/cuda}/bin:$PATH
export PY=${PY:-/data/cs3406/team03/pro5000/.venv/bin/python}
export DEV=${DEV:-0}
SOAK=${SOAK:-180}
log() { echo; echo "### $* ($(date '+%H:%M:%S'))"; }

log "start on $(hostname)"
nvidia-smi
nvidia-smi -q -d POWER | grep -i -E 'limit' || true
for f in results.csv results_torch.csv results_dist.csv check_gpu.csv; do
  [[ -e $f ]] && { echo "$f already exists: run this in a fresh copy of the conv folder"; exit 1; }
done
if $PY -c "import torch" 2>/dev/null; then
  $PY -c "import torch; print('torch', torch.__version__, 'on', torch.cuda.get_device_name($DEV))"
else
  echo "WARNING: no torch in $PY: the PyTorch baselines will be skipped"
fi

log "build for sm_120"
make clean >/dev/null
make ARCHS=120 CUDNN=1 PY="$PY" || { echo "cuDNN build failed, building without the forced cuDNN algorithms"; make ARCHS=120; } || exit 1
build/conv_bench --list

log "correctness on all four layers (FP64 reference)"
build/conv_bench --device "$DEV" --check_only 1 --blocks 128,256 --out check_gpu.csv | tee check_gpu.log
if grep -q -E 'FAIL|nan_found=1' check_gpu.log; then echo "a kernel FAILED the check: stopping"; exit 1; fi
echo "all checks passed"

log "heat soak ${SOAK}s (results not kept)"
build/conv_bench --device "$DEV" --shapes 64x56 --variants 3 --trials 1 --window "$SOAK" --check 0 \
  --out soak_discard.csv >/dev/null
rm -f soak_discard.csv
nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm --format=csv

log "energy sweep: whole calls + phases, torch baselines, input data (default clock)"
IDLE_SETTLE=${IDLE_SETTLE:-30} bash scripts/run_sweep.sh || { echo "sweep failed"; exit 1; }

log "Nsight Compute"
if [[ ${SKIP_NCU:-0} == 1 ]]; then
  echo "skipped (SKIP_NCU=1)"
elif ! command -v ncu >/dev/null; then
  echo "ncu not on PATH, skipped"
else
  # without root, ncu can be refused access to the counters (ERR_NVGPUCTRPERM): then only this step is lost
  bash scripts/profile_ncu.sh || echo "ncu failed (often: no permission for GPU counters without root), continuing"
fi

log "plots"
if $PY -c "import matplotlib" 2>/dev/null; then
  $PY scripts/plot.py results.csv results_torch.csv --out plots || true
  for s in 128x28 256x14 512x7; do $PY scripts/plot.py results.csv results_torch.csv --shape "$s" --out plots || true; done
  [[ -s results_dist.csv ]] && { $PY scripts/plot.py results_dist.csv --dist_plot 1 --out plots || true; }
else
  echo "no matplotlib: make the plots on your laptop from the CSVs"
fi

log "pack"
OUTTGZ=../conv_rtx5000_results_$(date +%Y%m%d_%H%M).tgz
tar czf "$OUTTGZ" ./*.csv ./*.log plots 2>/dev/null || tar czf "$OUTTGZ" ./*.csv ./*.log
ls -la "$OUTTGZ"
log "done"
