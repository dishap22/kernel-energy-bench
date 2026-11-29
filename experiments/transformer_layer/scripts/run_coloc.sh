#!/usr/bin/env bash
# Prefill + decode at the same time on disjoint SMs (green-context pairs), vs one after the other.
# ~4 min per clock, ~25 min for the default list.
#   bash scripts/run_coloc.sh 2>&1 | tee coloc.log
#   SMOKE=1 bash scripts/run_coloc.sh 2>&1 | tee coloc_smoke.log    # ~2 min, default clock only
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${DEV:-0}
TRIALS=${TRIALS:-3}
CLOCKS=${CLOCKS:-default 2100 1800 1500 1200 900}
SPLITS=${SPLITS:-16,24,32,48,64,96}
OUT=${OUT:-results_coloc.csv}
EXTRA=${EXTRA:-}
if [[ "${SMOKE:-0}" == "1" ]]; then
  CLOCKS=default; TRIALS=1; SPLITS=32,64; OUT=smoke_coloc.csv; EXTRA="--cwindow 1 --idle 1"
fi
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
  build/block_bench --device "$DEV" --phases "" --coloc 1 --splits "$SPLITS" --trials "$TRIALS" --lock $lock \
    --cout "$OUT" --out /dev/null --bout /dev/null $EXTRA
done
sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null 2>&1
if [[ "${SMOKE:-0}" == "1" ]]; then tar czf smoke_coloc.tgz smoke_coloc.csv coloc_smoke.log 2>/dev/null; echo "Done -> smoke_coloc.tgz"
else tar czf results_coloc.tgz "$OUT" coloc.log 2>/dev/null; echo "Done -> results_coloc.tgz"; fi
