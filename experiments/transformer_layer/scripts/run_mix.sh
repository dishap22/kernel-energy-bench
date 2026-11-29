#!/usr/bin/env bash
# Co-location at FIXED work mixes: 10/25/50/75/90% prefill (share of serial time), each setting does the
# same prefill + decode layers and is compared with a MEASURED taking-turns run. ~6 min per clock, ~20 min.
#   bash scripts/run_mix.sh 2>&1 | tee mix.log
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${DEV:-0}
TRIALS=${TRIALS:-3}
CLOCKS=${CLOCKS:-default 1500 1200}
SPLITS=${SPLITS:-16,24,32,48,64}
MIXES=${MIXES:-0.1,0.25,0.5,0.75,0.9}
OUT=${OUT:-results_mix.csv}
make ARCHS=${ARCHS:-120} || exit 1
trap 'sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null 2>&1 || true' EXIT INT TERM
for c in $CLOCKS; do
  if [[ "$c" == "default" ]]; then
    echo "### default clocks"; sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null 2>&1 || true; lock=0
  else
    echo "### SM clock locked at $c MHz"
    if ! sudo -n nvidia-smi -i "$DEV" -lgc "$c,$c"; then echo "  cannot lock $c -> skip"; continue; fi
    lock=$c
  fi
  # the same work at every clock: layer counts fixed from the default-clock layer times (19.4 ms / 1.73 ms)
  build/block_bench --device "$DEV" --phases "" --coloc 2 --splits "$SPLITS" --mixes "$MIXES" --trials "$TRIALS" \
    --lock $lock --tp_ref 0.0194 --td_ref 0.00173 --mout "$OUT" --cout mix_alone.csv --out /dev/null --bout /dev/null
done
sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null 2>&1
tar czf results_mix.tgz "$OUT" mix_alone.csv mix.log 2>/dev/null; echo "Done -> results_mix.tgz"
