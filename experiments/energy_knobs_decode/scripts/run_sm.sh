#!/usr/bin/env bash
# SM-count sweep (software DVFS) for copy / softmax / layernorm, at the default clock and at locked clocks.
#   bash scripts/run_sm.sh                        # default clock, then 1500 and 900 MHz locks (needs sudo for locks)
#   CLOCKS="default" bash scripts/run_sm.sh       # no sudo needed
#   M=16384 N=4096 TRIALS=5 SMS=8,16,32,64,all bash scripts/run_sm.sh
set -uo pipefail
cd "$(dirname "$0")/.."
BIN=${BIN:-build/smthrottle}
DEV=${DEV:-0}
M=${M:-16384}
N=${N:-4096}
TRIALS=${TRIALS:-5}
SMS=${SMS:-8,16,24,32,48,64,80,96,112,128,all}
OPS=${OPS:-copy,softmax,layernorm}
CLOCKS=${CLOCKS:-default 1500 900}
OUT=${OUT:-results_sm.csv}

trap 'sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null 2>&1 || true' EXIT INT TERM
for c in $CLOCKS; do
  if [[ "$c" == "default" ]]; then
    echo "### default clocks"
    sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null 2>&1 || true
    lock=0
  else
    echo "### SM clock locked at $c MHz"
    if ! sudo -n nvidia-smi -i "$DEV" -lgc "$c,$c"; then echo "  cannot lock clocks (sudo?) -> skipping $c"; continue; fi
    lock=$c
  fi
  $BIN --device "$DEV" --M "$M" --N "$N" --ops "$OPS" --sms "$SMS" --trials "$TRIALS" --lock "$lock" --out "$OUT"
done
echo "Done -> $OUT"
