#!/usr/bin/env bash
# The layer under power limits, for the energy model's power-limit test (scripts/energy_model.py in the repo
# root): every kernel alone and the whole layer, native setting only, default clocks, at each limit.
# ~5-10 min per limit. 350 W (the default) comes first, as the same-session control: the clock sweep's
# default-clock rows were measured in another session, and the row ops there ran slower at the same clock.
#   bash scripts/run_power_limits.sh 2>&1 | tee results/power_limits.log
#   PLS="300 250" bash scripts/run_power_limits.sh
# Needs passwordless sudo nvidia-smi. The limit and clocks are reset on exit and on Ctrl+C
# (after kill -9: sudo nvidia-smi -pl 350 && sudo nvidia-smi -rgc).
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${DEV:-0}
TRIALS=${TRIALS:-3}
PLS=${PLS:-350 300 250 200}
make ARCHS=89 || exit 1
DEFAULT_PL=$(nvidia-smi -i "$DEV" --query-gpu=power.default_limit --format=csv,noheader,nounits | tr -d ' ')
DEFAULT_PL=${DEFAULT_PL%.*}
reset() {
  sudo -n nvidia-smi -i "$DEV" -pl "$DEFAULT_PL" >/dev/null 2>&1 || true
  sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null 2>&1 || true
}
trap reset EXIT INT TERM
sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null 2>&1 || true
mkdir -p results
for pl in $PLS; do
  echo "### power limit $pl W (default $DEFAULT_PL W), default clocks"
  if ! sudo -n nvidia-smi -i "$DEV" -pl "$pl"; then echo "  cannot set $pl W -> skip"; continue; fi
  out=results/results_block_kernels_pl$pl.csv
  bout=results/results_block_pl$pl.csv
  rm -f "$out" "$bout"  # block_bench appends
  build/block_bench --device "$DEV" --mechs native --trials "$TRIALS" --lock 0 --out "$out" --bout "$bout"
done
reset
echo "Done -> results/results_block_kernels_pl*.csv, results/results_block_pl*.csv (limit back to $DEFAULT_PL W)"
