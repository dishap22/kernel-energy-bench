#!/usr/bin/env bash
# Everything, unattended: build, energy sweep (+ torch baselines, input-data sweep), Nsight Compute,
# locked-clock sweep (only if passwordless sudo nvidia-smi works), plots. ~2 h on an L40S.
# Survives closing the terminal when started with nohup:
#   cd ~/kernel-energy-bench/experiments/conv
#   nohup bash scripts/run_all.sh > run_all.log 2>&1 &
#   tail -f run_all.log            # watch (Ctrl+C stops watching, not the run)
# Stop it: pkill -f scripts/run_all.sh; pkill conv_bench; sudo nvidia-smi -rgc
#   CUDA=/usr/local/cuda-13.1 PY=~/kernel-energy-bench/.venv/bin/python CUDNN=1 bash scripts/run_all.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH=${CUDA:-/usr/local/cuda-13.1}/bin:$PATH
export PY=${PY:-$HOME/kernel-energy-bench/.venv/bin/python}
CUDNN=${CUDNN:-1}

echo "start: $(date)  host: $(hostname)"
nvidia-smi
if [[ -s results.csv ]]; then
  echo "results.csv already exists: move or delete it first (the sweep appends to it)"; exit 1
fi

echo "### build"
make clean >/dev/null
make ARCHS=89 CUDNN="$CUDNN" PY="$PY" || { echo "build with CUDNN=$CUDNN failed, retrying without cuDNN"; make ARCHS=89; } || exit 1
build/conv_bench --list

echo "### 1/4 energy sweep  $(date)"
bash scripts/run_sweep.sh || { echo "sweep failed"; exit 1; }

echo "### 2/4 Nsight Compute  $(date)"
if command -v ncu >/dev/null; then
  bash scripts/profile_ncu.sh || echo "ncu failed (see above), continuing"
else
  echo "ncu not on PATH, skipped"
fi

echo "### 3/4 locked-clock sweep  $(date)"
if sudo -n nvidia-smi -L >/dev/null 2>&1; then
  bash scripts/run_clocks.sh || echo "clock sweep failed, continuing"
else
  echo "no passwordless sudo nvidia-smi, skipped"
fi

echo "### 4/4 plots  $(date)"
$PY scripts/plot.py results.csv results_torch.csv --out plots || true
[[ -s results_dist.csv ]] && { $PY scripts/plot.py results_dist.csv --dist_plot 1 --out plots || true; }
echo "done: $(date)"
