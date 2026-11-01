#!/usr/bin/env bash
# Nsight Compute profiling (traffic / L2 hit / throughput) for every variant.
# Run SEPARATELY from energy runs: ncu replays kernels, so never measure energy under it.
#   ./scripts/profile_ncu.sh dram     # DRAM-bound workloads (default)
#   ./scripts/profile_ncu.sh l2       # L2-resident workloads (disables cache flushing between passes)
set -euo pipefail
cd "$(dirname "$0")/.."

REGIME=${1:-dram}
BIN=${BIN:-build/softmax_bench}
NS=${NS:-256,1024,4096,16384,32768}
BLOCKS=${BLOCKS:-256}
TAG=${TAG:-}   # e.g. TAG=_61 so different GPUs don't overwrite each other
OUT=${OUT:-ncu_metrics_${REGIME}${TAG}.csv}

# 'ncu' flushes L2 before each replay pass by default; keep it for DRAM runs, disable for L2 runs.
CACHE=all; [[ "$REGIME" == "l2" ]] && CACHE=none

# DRAM byte counters are named differently across GPUs. Default = Blackwell (RTX PRO 5000, RTX 50xx).
# Older GPUs (Turing/Pascal): DRAM_METRICS=dram__bytes_read.sum,dram__bytes_write.sum ./scripts/profile_ncu.sh dram
# If a column comes out empty, check: ncu --query-metrics | grep -i dram__
DRAM_METRICS=${DRAM_METRICS:-dram__bytes_op_read.sum,dram__bytes_op_write.sum}
METRICS=$DRAM_METRICS,lts__t_sector_hit_rate.pct,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__warps_active.avg.pct_of_peak_sustained_active,smsp__inst_executed.sum,gpu__time_duration.sum

ncu --csv --page raw --print-units base --cache-control "$CACHE" \
    --metrics "$METRICS" --log-file "ncu_raw_${REGIME}${TAG}.csv" \
    "$BIN" --profile 1 --target_mb ${TARGET_MB:-512} --regime "$REGIME" --Ns "$NS" --blocks "$BLOCKS" \
           --manifest "profile_manifest_${REGIME}${TAG}.csv" --check 0

python3 scripts/merge_ncu.py --raw "ncu_raw_${REGIME}${TAG}.csv" \
    --manifest "profile_manifest_${REGIME}${TAG}.csv" --regime "$REGIME" --out "$OUT"
echo "wrote $OUT"
