#!/usr/bin/env bash
# Transformer-layer energy: every kernel of one prefill pass and one decode step, at every SM count
# setting, at each SM clock. About 15 min per clock, ~90 min for the default list.
#   bash scripts/run_block.sh 2>&1 | tee block.log
#   SMOKE=1 bash scripts/run_block.sh 2>&1 | tee smoke.log     # ~3 min sanity run at the default clock only
# Needs passwordless sudo nvidia-smi for the clock locks (clocks are reset on exit).
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${DEV:-0}
TRIALS=${TRIALS:-3}
CLOCKS=${CLOCKS:-default 2100 1800 1500 1200 900}
KS=${KS:-96,64,48,32}
EXTRA=${EXTRA:-}
OUT=${OUT:-results_block_kernels.csv}
BOUT=${BOUT:-results_block.csv}
if [[ "${SMOKE:-0}" == "1" ]]; then
  CLOCKS=default; TRIALS=1; OUT=smoke_kernels.csv; BOUT=smoke_block.csv
  EXTRA="--window 0.2 --bwindow 0.5 --warmup 0.5 --idle 1"
fi
[[ -x build/block_bench ]] || make ARCHS=${ARCHS:-120} || exit 1
trap 'sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null 2>&1 || true' EXIT INT TERM
nvidia-smi -i "$DEV" --query-gpu=name,driver_version,power.limit,clocks.max.sm,clocks.max.mem --format=csv
for c in $CLOCKS; do
  if [[ "$c" == "default" ]]; then
    echo "### default clocks"; sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null 2>&1 || true; lock=0
  else
    echo "### SM clock locked at $c MHz"
    if ! sudo -n nvidia-smi -i "$DEV" -lgc "$c,$c"; then echo "  cannot lock $c -> skip"; continue; fi
    lock=$c
  fi
  build/block_bench --device "$DEV" --ks "$KS" --trials "$TRIALS" --lock $lock --out "$OUT" --bout "$BOUT" $EXTRA
done
sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null 2>&1
if [[ "${SMOKE:-0}" == "1" ]]; then
  tar czf smoke_block.tgz smoke_kernels.csv smoke_block.csv smoke.log 2>/dev/null; echo "Done -> smoke_block.tgz"
else
  tar czf results_block.tgz "$OUT" "$BOUT" block.log 2>/dev/null; echo "Done -> results_block.tgz"
fi
