#!/usr/bin/env bash
# Decode-attention ladder + SM-count sweep, at the default clock and at locked clocks.
#   bash scripts/run_decode.sh                    # ~20 min; locks need passwordless or cached sudo
#   CLOCKS="default" bash scripts/run_decode.sh   # no sudo
set -uo pipefail
cd "$(dirname "$0")/.."
BIN=${BIN:-build/decode_bench}
DEV=${DEV:-0}
TRIALS=${TRIALS:-5}
CLOCKS=${CLOCKS:-default 1500 900}
OUT=${OUT:-results_decode.csv}
SHAPE="--B 16 --Hq 32 --Hkv 8 --D 128"   # Llama-style GQA (g = 4), batch 16

trap 'sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null 2>&1 || true' EXIT INT TERM
for c in $CLOCKS; do
  if [[ "$c" == "default" ]]; then
    echo "### default clocks"; sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null 2>&1 || true; lock=0
  else
    echo "### SM clock locked at $c MHz"
    if ! sudo -n nvidia-smi -i "$DEV" -lgc "$c,$c"; then echo "  cannot lock clocks (sudo?) -> skipping $c"; continue; fi
    lock=$c
  fi
  if [[ "$c" == "default" ]]; then
    echo "## ladder D0-D4, GQA g=4"
    $BIN --device "$DEV" $SHAPE --Ls 1024,4096,16384,32768 --variants all --trials "$TRIALS" --lock $lock --out "$OUT"
    echo "## MHA (g=1) for comparison"
    $BIN --device "$DEV" --B 16 --Hq 32 --Hkv 32 --D 128 --Ls 4096,16384 --variants all --trials "$TRIALS" --lock $lock --out "$OUT"
    echo "## batch 1 (where split-KV matters)"
    $BIN --device "$DEV" --B 1 --Hq 32 --Hkv 8 --D 128 --Ls 4096,32768 --variants 2,3,4 --trials "$TRIALS" --lock $lock --out "$OUT"
  else
    echo "## ladder, best rungs only"
    $BIN --device "$DEV" $SHAPE --Ls 4096,16384 --variants 2,4 --trials "$TRIALS" --lock $lock --out "$OUT"
  fi
  echo "## SM-count sweep, D4 at L=16384 (0 = native launch)"
  $BIN --device "$DEV" $SHAPE --Ls 16384 --variants 4 --sms 0,8,16,24,32,48,64,96,all --trials "$TRIALS" --lock $lock --out "$OUT"
done
echo "Done -> $OUT"
