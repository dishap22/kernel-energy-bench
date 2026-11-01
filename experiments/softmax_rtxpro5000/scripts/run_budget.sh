#!/usr/bin/env bash
# Slot-aware sweep for time-limited server slots. Runs (N, regime) chunks in priority order, appends each
# finished chunk to $OUT, SKIPS chunks already in $OUT, and stops starting new chunks when the remaining
# budget can't fit another one. Safe to re-run in the next slot: it resumes where it left off.
#
#   BUDGET_MIN=95 OUT=results_pro5000.csv ./scripts/run_budget.sh 2>&1 | tee -a logs/sweep_$(date +%m%d_%H%M).log
#
# Env knobs: BUDGET_MIN NS REGIMES BLOCKS VARIANTS TRIALS WINDOW WARMUP TARGET_MB DIST DEV OUT EXTRA
set -uo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/softmax_bench}
OUT=${OUT:-results.csv}
DEV=${DEV:-0}
BUDGET_MIN=${BUDGET_MIN:-95}          # minutes this run may use (slot length minus ~25 min margin)
NS=${NS:-1024,32768,4096,256,16384}   # priority order
REGIMES=${REGIMES:-dram,l2}
BLOCKS=${BLOCKS:-256}
VARIANTS=${VARIANTS:-all}
TRIALS=${TRIALS:-5}
WINDOW=${WINDOW:-2.0}
WARMUP=${WARMUP:-2.0}
TARGET_MB=${TARGET_MB:-512}           # must be >= ~4x the L2 size printed by the binary
DIST=${DIST:-normal}
EXTRA=${EXTRA:-}

mkdir -p logs
IFS=',' read -ra NL <<< "$NS"
IFS=',' read -ra RL <<< "$REGIMES"
IFS=',' read -ra BL <<< "$BLOCKS"
if [[ "$VARIANTS" == "all" ]]; then NV=9; else IFS=',' read -ra VL <<< "$VARIANTS"; NV=${#VL[@]}; fi
FIRSTB=${BL[0]}

# rough chunk-time estimate: candidates x trials x (cooldown + warmup + window + overhead) + setup
est=$(awk -v nv="$NV" -v nb="${#BL[@]}" -v t="$TRIALS" -v w="$WINDOW" -v u="$WARMUP" \
      'BEGIN{printf "%d", nv*nb*t*(0.5+u+w+0.3)+90}')
last=$est
start=$(date +%s)
budget=$((BUDGET_MIN*60))

chunk_done() {  # regime N dist block
  [[ -f "$OUT" ]] && awk -F, -v r="$1" -v n="$2" -v d="$3" -v b="$4" \
    'NR>1 && $5==r && $11==n && $6==d && $9==b {f=1} END{exit !f}' "$OUT"
}

echo "budget ${BUDGET_MIN} min, initial chunk estimate ${est}s, out=$OUT"
ran=0; skipped=0; left=()
for N in "${NL[@]}"; do
  for R in "${RL[@]}"; do
    if chunk_done "$R" "$N" "$DIST" "$FIRSTB"; then echo "[skip] $R N=$N already in $OUT"; skipped=$((skipped+1)); continue; fi
    now=$(date +%s); el=$((now-start))
    if (( el + last*12/10 > budget )); then echo "[stop] not enough budget for $R N=$N (elapsed ${el}s, est ${last}s)"; left+=("$R:N=$N"); continue; fi
    echo "[run ] $R N=$N  (elapsed $((el/60)) min)"
    t0=$(date +%s)
    "$BIN" --device "$DEV" --regime "$R" --Ns "$N" --blocks "$BLOCKS" --variants "$VARIANTS" --dist "$DIST" \
           --trials "$TRIALS" --window "$WINDOW" --warmup "$WARMUP" --target_mb "$TARGET_MB" \
           --out "$OUT" $EXTRA
    rc=$?
    last=$(( $(date +%s) - t0 ))
    if (( rc != 0 )); then echo "[FAIL] $R N=$N exit code $rc"; left+=("$R:N=$N"); else ran=$((ran+1)); fi
    echo "[done] $R N=$N in ${last}s"
  done
done
echo
echo "summary: ran $ran, skipped $skipped, not run: ${left[*]:-none}"
echo "elapsed $(( ($(date +%s)-start)/60 )) min. Re-run the same command in your next slot to resume."
