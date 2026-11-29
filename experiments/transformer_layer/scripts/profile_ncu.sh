#!/usr/bin/env bash
# Nsight Compute counters for every kernel of the layer (prefill and decode), native setting, for the energy
# model (scripts/energy_model.py in the repo root). Each step runs once inside a profiler range, behind a
# marker kernel; merge_ncu.py sums the kernels of each step (cuBLAS can launch more than one) into one row.
# Run SEPARATELY from energy runs: ncu replays kernels, so never measure energy under it.
#   bash scripts/profile_ncu.sh 2>&1 | tee profile.log        # ~10 min on the L40S
# Clocks are left alone (--clock-control none, like the row-op profiles), and the clock each kernel ran at is
# recorded (sm_mhz), since the time model needs it.
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=${BIN:-build/block_bench}
DEV=${DEV:-0}
OUT=${OUT:-results/ncu_metrics.csv}
PY=${PY:-python3}
[[ -x "$BIN" ]] || make ARCHS=89

WANT="dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,lts__t_sector_hit_rate.pct,\
l1tex__data_pipe_lsu_wavefronts_mem_shared.sum,smsp__inst_executed.sum,smsp__thread_inst_executed.sum,\
smsp__inst_executed_pipe_fma.sum,smsp__inst_executed_pipe_xu.sum,smsp__inst_executed_pipe_lsu.sum,\
sm__sass_thread_inst_executed_op_ffma_pred_on.sum,sm__sass_thread_inst_executed_op_hfma_pred_on.sum,\
sm__inst_executed_pipe_tensor_op_hmma.sum,sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,\
lts__throughput.avg.pct_of_peak_sustained_elapsed,smsp__issue_active.avg.pct_of_peak_sustained_active,\
smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,\
sm__warps_active.avg.pct_of_peak_sustained_active,gpc__cycles_elapsed.avg.per_second,gpu__time_duration.sum"
# keep only the metrics this GPU/ncu knows (names differ across generations; ncu aborts on unknown ones)
AVAIL=$(ncu --query-metrics 2>/dev/null | awk '{print $1}' || true)
METRICS=$(python3 -c "
import sys
avail=set(sys.stdin.read().split())
if 'gpu__time_duration' not in avail: avail=set()  # could not parse the list -> ask for all
print(','.join(m for m in sys.argv[1].split(',') if not avail or m.split('.')[0] in avail))" "$WANT" <<< "$AVAIL")
echo "metrics: $METRICS"

mkdir -p results
sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null 2>&1 || true   # default clocks, in case a sweep left a lock
if ! ncu --csv --page raw --print-units base --profile-from-start off --cache-control none --clock-control none \
    --metrics "$METRICS" --log-file results/ncu_raw.csv \
    "$BIN" --device "$DEV" --profile 1 --mechs native --manifest results/profile_manifest.csv; then
  echo "ncu or block_bench failed. end of results/ncu_raw.csv (ncu writes its messages there):"
  tail -30 results/ncu_raw.csv
  exit 1
fi

$PY scripts/merge_ncu.py --raw results/ncu_raw.csv --manifest results/profile_manifest.csv --out "$OUT"
