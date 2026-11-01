#!/usr/bin/env bash
# Fine clock curve for the memory-bound side (~20 min): where exactly is the cheapest clock,
# and is it the same for decode and for softmax/LayerNorm? Uses the existing binaries only.
#   bash scripts/run_extra.sh 2>&1 | tee extra.log
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${DEV:-0}
TRIALS=${TRIALS:-5}
CLOCKS=${CLOCKS:-default 2100 1800 1500 1350 1200 1050 900 750 600}
trap 'sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null 2>&1 || true' EXIT INT TERM
for c in $CLOCKS; do
  if [[ "$c" == "default" ]]; then
    echo "### default clocks"; sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null 2>&1 || true; lock=0
  else
    echo "### SM clock locked at $c MHz"
    if ! sudo -n nvidia-smi -i "$DEV" -lgc "$c,$c"; then echo "  cannot lock $c -> skip"; continue; fi
    lock=$c
  fi
  build/decode_bench --device "$DEV" --B 16 --Hq 32 --Hkv 8 --D 128 --Ls 4096,16384 --variants 4 --sms 0 \
    --trials "$TRIALS" --lock $lock --out results_extra_decode.csv | tail -4
  build/decode_bench --device "$DEV" --B 1 --Hq 32 --Hkv 8 --D 128 --Ls 32768 --variants 4 --sms 0 \
    --trials "$TRIALS" --lock $lock --out results_extra_decode.csv | tail -3
  build/smthrottle --device "$DEV" --ops softmax,layernorm,add_layernorm --sms 32,64 --native 1 \
    --trials "$TRIALS" --lock $lock --out results_extra_rows.csv | tail -11
done
sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null 2>&1
tar czf results_extra.tgz results_extra_decode.csv results_extra_rows.csv extra.log 2>/dev/null
echo "Done -> results_extra.tgz"
