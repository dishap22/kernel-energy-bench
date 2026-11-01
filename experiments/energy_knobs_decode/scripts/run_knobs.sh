#!/usr/bin/env bash
# Energy knobs that work for every kernel without rewriting it, measured on the kernels we already have:
#   1. power limit (nvidia-smi -pl): the firmware picks the clock under the cap, per kernel, automatically
#   2. SM clock lock at 900 MHz (the best memory-bound setting from the softmax/LayerNorm sweeps)
#   3. memory clock lock (nvidia-smi -lmc), if the board allows it: compute-bound attention barely uses
#      DRAM, so a lower memory clock could hand power to the SMs under the 350 W cap
#   4. how long a clock change takes (decides whether we can switch clocks per phase, e.g.
#      900 MHz for LayerNorm/softmax and default for attention)
# Workloads: row ops (softmax, layernorm, add, fused add+layernorm; fp16, native launch) from this
# harness, attention A9 + torch flash at S=4096 from ~/attention.
# Needs passwordless sudo nvidia-smi. Everything is reset on exit.
#   bash scripts/run_knobs.sh 2>&1 | tee knobs.log
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${DEV:-0}
ATT=${ATT:-$HOME/attention}
PY=${PY:-$HOME/kernel-energy-bench/.venv/bin/python}
PLS=${PLS:-300 250 200 150}
OPS=${OPS:-softmax,layernorm,add,add_layernorm}
TRIALS=${TRIALS:-5}
OUTDIR=${OUTDIR:-knobs}
mkdir -p "$OUTDIR"

q() { nvidia-smi -i "$DEV" --query-gpu="$1" --format=csv,noheader,nounits | head -1 | tr -d ' '; }
PL_DEFAULT=$(q power.default_limit); PL_MIN=$(q power.min_limit); PL_MAX=$(q power.max_limit)
reset_all() {
  sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null 2>&1 || true
  sudo -n nvidia-smi -i "$DEV" -rmc >/dev/null 2>&1 || true
  sudo -n nvidia-smi -i "$DEV" -pl "${PL_DEFAULT%.*}" >/dev/null 2>&1 || true
}
trap reset_all EXIT INT TERM

echo "### board info"
echo "power limit default=$PL_DEFAULT min=$PL_MIN max=$PL_MAX W"
nvidia-smi -i "$DEV" --query-supported-clocks=memory --format=csv,noheader,nounits | sort -un | tr '\n' ' '; echo " <- supported memory clocks (MHz)"
nvidia-smi -i "$DEV" -q -d CLOCK | grep -A4 -i "max clocks\|default applications" || true

run_set() {  # $1 = tag
  local tag=$1
  echo "### [$tag] row ops"
  build/smthrottle --device "$DEV" --ops "$OPS" --sms "" --native 1 --trials "$TRIALS" --out "$OUTDIR/rows_$tag.csv" | tail -8
  if [[ -x "$ATT/build/attention_bench" ]]; then
    echo "### [$tag] attention A9"
    (cd "$ATT" && build/attention_bench --device "$DEV" --Ns 4096 --B 4 --H 32 --D 64 --causal 0 --variants 9 \
       --blocks 128 --trials 3 --out "$OLDPWD/$OUTDIR/attn_$tag.csv" | tail -4)
    if [[ -x "$PY" ]]; then
      echo "### [$tag] torch flash"
      (cd "$ATT" && CUDA_VISIBLE_DEVICES=$DEV $PY scripts/bench_torch.py --Ns 4096 --B 4 --H 32 --D 64 --causal 0 \
         --baselines torch_flash_fp16 --trials 3 --out "$OLDPWD/$OUTDIR/attn_torch_$tag.csv" | tail -3)
    fi
  else
    echo "  (no $ATT/build/attention_bench, skipping attention)"
  fi
}

reset_all
run_set default

for pl in $PLS; do
  if (( pl < ${PL_MIN%.*} )); then echo "### skip power limit $pl W (< min $PL_MIN)"; continue; fi
  echo "### power limit $pl W"
  if sudo -n nvidia-smi -i "$DEV" -pl "$pl" >/dev/null; then run_set "pl$pl"; else echo "  cannot set power limit"; fi
done
sudo -n nvidia-smi -i "$DEV" -pl "${PL_DEFAULT%.*}" >/dev/null 2>&1

echo "### SM clock 900 MHz"
if sudo -n nvidia-smi -i "$DEV" -lgc 900,900 >/dev/null; then run_set lock900; fi
sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null 2>&1

MEMS=$(nvidia-smi -i "$DEV" --query-supported-clocks=memory --format=csv,noheader,nounits | sort -un)
MAXMEM=$(echo "$MEMS" | tail -1)
for m in $MEMS; do
  [[ "$m" == "$MAXMEM" || "$m" -lt 1000 ]] && continue
  echo "### memory clock $m MHz"
  if sudo -n nvidia-smi -i "$DEV" -lmc "$m,$m" >/dev/null 2>&1; then run_set "mem$m"; else echo "  memory clock lock not allowed on this board"; fi
  sudo -n nvidia-smi -i "$DEV" -rmc >/dev/null 2>&1
done

echo "### clock switch latency (nvidia-smi round trip, includes process start)"
t0=$(date +%s%N)
for i in 1 2 3 4 5; do sudo -n nvidia-smi -i "$DEV" -lgc 900,900 >/dev/null; sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null; done
t1=$(date +%s%N)
echo "avg per switch: $(( (t1 - t0) / 10000000 )) ms"

echo "Done -> $OUTDIR/ (rows_*.csv, attn_*.csv, attn_torch_*.csv; the tag in the file name is the setting)"
