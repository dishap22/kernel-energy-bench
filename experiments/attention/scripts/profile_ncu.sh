#!/usr/bin/env bash
# Nsight Compute counters per attention call (bytes, L2 traffic, smem, instructions, tensor pipe).
# Run SEPARATELY from energy runs: ncu replays kernels, so never measure energy under it.
# Unfused rungs launch 3 kernels per call; merge_ncu.py sums them back into one row per call.
#   ./scripts/profile_ncu.sh
#   NS=1024 VARIANTS=6,7,8 CAUSAL=1 ./scripts/profile_ncu.sh
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=${BIN:-build/attention_bench}
NS=${NS:-1024,4096}
D=${D:-64}
SHAPE="--B ${B:-4} --H ${H:-32} --D $D --causal ${CAUSAL:-0}"
VARIANTS=${VARIANTS:-all}
TAG=${TAG:-}
OUT=${OUT:-ncu_metrics${TAG}.csv}
PY=${PY:-python3}

WANT="dram__bytes_read.sum,dram__bytes_write.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum,\
lts__t_bytes.sum,lts__t_sector_hit_rate.pct,l1tex__data_pipe_lsu_wavefronts_mem_shared.sum,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum,smsp__inst_executed.sum,smsp__thread_inst_executed.sum,\
smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,smsp__inst_executed_pipe_xu.sum,\
sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,gpu__time_duration.sum"
# keep only the metrics this GPU/ncu knows (names differ across generations; ncu aborts on unknown ones)
AVAIL=$(ncu --query-metrics 2>/dev/null | awk '{print $1}' || true)
METRICS=$(python3 -c "
import sys
avail=set(sys.stdin.read().split())
if 'gpu__time_duration' not in avail: avail=set()  # could not parse the list -> ask for all
print(','.join(m for m in sys.argv[1].split(',') if not avail or m.split('.')[0] in avail))" "$WANT" <<< "$AVAIL")
echo "metrics: $METRICS"

ncu --csv --page raw --print-units base --cache-control all --metrics "$METRICS" --log-file "ncu_raw${TAG}.csv" \
    "$BIN" --profile 1 --Ns "$NS" $SHAPE --variants "$VARIANTS" --blocks 128 --manifest "profile_manifest${TAG}.csv"

$PY scripts/merge_ncu.py --raw "ncu_raw${TAG}.csv" --manifest "profile_manifest${TAG}.csv" --out "$OUT"
echo "wrote $OUT"
