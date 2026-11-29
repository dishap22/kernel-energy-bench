#!/usr/bin/env bash
# Nsight Compute counters per convolution call and per kernel (bytes, L1/L2 traffic, smem, FP32 instruction
# mix, FMA/tensor pipe use, occupancy, waves, stall reasons) for our ladder, the forced cuDNN algorithms
# (if built with CUDNN=1) and the torch baselines.
# Run SEPARATELY from energy runs: ncu replays kernels, so never measure energy under it.
#   ./scripts/profile_ncu.sh
#   SHAPES=64x56 VARIANTS=2,3 TORCH=0 ./scripts/profile_ncu.sh
#   CACHE=all TAG=_cold ./scripts/profile_ncu.sh   # flush caches before every kernel (cold-L2 byte counts)
# CACHE defaults to none (as scripts/profile.py at the repo root): at batch 32 every layer's input fits in the
# L40S's 96 MB L2, and the energy runs replay calls back to back, so warm-L2 byte counts match what was measured.
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=${BIN:-build/conv_bench}
SHAPES=${SHAPES:-64x56,128x28,256x14,512x7}
NB=${NB:-32}
VARIANTS=${VARIANTS:-all}
CACHE=${CACHE:-none}
TAG=${TAG:-}
PY=${PY:-python3}
TORCH=${TORCH:-1}

WANT="dram__bytes_read.sum,dram__bytes_write.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum,\
lts__t_bytes.sum,lts__t_sector_hit_rate.pct,l1tex__t_bytes.sum,l1tex__t_sector_hit_rate.pct,\
l1tex__data_pipe_lsu_wavefronts_mem_shared.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum,\
smsp__inst_executed.sum,smsp__thread_inst_executed.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,\
smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,\
smsp__inst_executed_pipe_lsu.sum,smsp__inst_executed_pipe_xu.sum,\
sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active,\
sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,\
lts__throughput.avg.pct_of_peak_sustained_elapsed,gpc__cycles_elapsed.avg.per_second,\
sm__warps_active.avg.pct_of_peak_sustained_active,launch__waves_per_multiprocessor,launch__registers_per_thread,\
launch__shared_mem_per_block_static,\
smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio,gpu__time_duration.sum"
# keep only the metrics this GPU/ncu knows (names differ across generations; ncu aborts on unknown ones)
AVAIL=$(ncu --query-metrics 2>/dev/null | awk '{print $1}' || true)
METRICS=$(python3 -c "
import sys
avail=set(sys.stdin.read().split())
if 'gpu__time_duration' not in avail: avail=set()  # could not parse the list -> ask for all
print(','.join(m for m in sys.argv[1].split(',') if not avail or m.split('.')[0] in avail))" "$WANT" <<< "$AVAIL")
echo "metrics: $METRICS"

ncu --csv --page raw --print-units base --cache-control "$CACHE" --clock-control none --metrics "$METRICS" \
    --log-file "ncu_raw${TAG}.csv" \
    "$BIN" --profile 1 --shapes "$SHAPES" --N "$NB" --variants "$VARIANTS" --manifest "profile_manifest${TAG}.csv"
python3 scripts/merge_ncu.py --raw "ncu_raw${TAG}.csv" --manifest "profile_manifest${TAG}.csv" \
    --out "ncu_metrics${TAG}.csv" --kernels_out "ncu_kernels${TAG}.csv"

if [[ $TORCH == 1 ]] && $PY -c "import torch" 2>/dev/null; then
  # only the measured call of each (shape, baseline) is profiled: cudnn.benchmark's timing runs stay outside
  ncu --csv --page raw --print-units base --cache-control "$CACHE" --clock-control none --metrics "$METRICS" \
      --profile-from-start off --log-file "ncu_raw_torch${TAG}.csv" \
      "$PY" scripts/bench_torch.py --profile 1 --shapes "$SHAPES" --N "$NB" --manifest "profile_manifest_torch${TAG}.csv"
  python3 scripts/merge_ncu.py --raw "ncu_raw_torch${TAG}.csv" --manifest "profile_manifest_torch${TAG}.csv" \
      --out "ncu_metrics_torch${TAG}.csv" --kernels_out "ncu_kernels_torch${TAG}.csv"
fi
echo "wrote ncu_metrics${TAG}.csv ncu_kernels${TAG}.csv (+ _torch)"
