#!/usr/bin/env bash
# Nsight Compute profiles of each model's prefill and decode, at serve_energy.py's three mixes, for the energy
# model's end-to-end test (experiments/moe_model/predict_serve.py, run on any machine afterwards).
# Run from anywhere, in tmux, with nothing else on the GPU (no sudo needed; clocks are left at default):
#   export PATH=/usr/local/cuda-13.1/bin:$PATH
#   SMOKE=1 bash experiments/moe_model/profile_phases.sh      # one profile (Granite, chat decode): checks it works, and its time
#   bash experiments/moe_model/profile_phases.sh 2>&1 | tee experiments/moe_model/results/profile_phases.log
#   MODELS="allenai/OLMoE-1B-7B-0924" JOBS="decode:chat decode:gen" bash experiments/moe_model/profile_phases.sh
# Resumable: a profile whose compact csv exists is skipped (FORCE=1 redoes it).
# Output: experiments/moe_model/results/profiles/<model>_<phase>_<mix>.csv (small, for git); ncu's raw csvs go
# to experiments/moe_model/data/ncu/ (not in git).
set -uo pipefail
cd "$(dirname "$0")/../.."
HERE=experiments/moe_model
PY=${PY:-.venv/bin/python}
[[ -x "$PY" ]] || PY=python3
MODELS=${MODELS:-"ibm-granite/granite-3.0-1b-a400m-base allenai/OLMoE-1B-7B-0924"}
JOBS=${JOBS:-"decode:chat decode:gen prefill:chat prefill:gen decode:prompt prefill:prompt"}
if [[ -n "${SMOKE:-}" ]]; then MODELS="ibm-granite/granite-3.0-1b-a400m-base"; JOBS="decode:chat"; fi
command -v ncu >/dev/null || { echo "ncu not on PATH: export PATH=/usr/local/cuda-13.1/bin:\$PATH"; exit 1; }

WANT="dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared.sum,\
smsp__inst_executed.sum,smsp__inst_executed_pipe_fma.sum,smsp__inst_executed_pipe_xu.sum,\
sm__ops_path_tensor_src_bf16_dst_fp32_sparsity_off.sum,sm__ops_path_tensor_src_fp16_dst_fp32_sparsity_off.sum,\
sm__ops_path_tensor_src_fp16_dst_fp16_sparsity_off.sum,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,\
lts__throughput.avg.pct_of_peak_sustained_elapsed,gpc__cycles_elapsed.avg.per_second,gpu__time_duration.sum"
# keep only the metrics this GPU/ncu knows (ncu aborts on unknown ones)
AVAIL=$(ncu --query-metrics 2>/dev/null | awk '{print $1}' || true)
METRICS=$(python3 -c "
import sys
avail=set(sys.stdin.read().split())
if 'gpu__time_duration' not in avail: avail=set()  # could not parse the list -> ask for all
print(','.join(m for m in sys.argv[1].split(',') if not avail or m.split('.')[0] in avail))" "$WANT" <<< "$AVAIL")
echo "metrics: $METRICS"

mkdir -p "$HERE/results/profiles" "$HERE/data/ncu"
sudo -n nvidia-smi -rgc >/dev/null 2>&1 || true   # default clocks, in case a sweep left a lock
failed=0
for m in $MODELS; do
  s=${m##*/}
  for job in $JOBS; do
    phase=${job%%:*}; mix=${job##*:}
    out=$HERE/results/profiles/${s}_${phase}_${mix}.csv
    raw=$HERE/data/ncu/${s}_${phase}_${mix}.csv
    if [[ -f "$out" && -z "${FORCE:-}" ]]; then echo "skip $out (exists)"; continue; fi
    echo "######## $s $phase $mix  ($(date +%H:%M))"
    t0=$(date +%s)
    if ! ncu --csv --page raw --print-units base --profile-from-start off --cache-control none \
        --clock-control none --target-processes all --metrics "$METRICS" --log-file "$raw" \
        "$PY" "$HERE/profile_phases.py" run --model "$m" --phase "$phase" --mix "$mix"; then
      echo "######## FAILED: ncu or the model run. end of $raw (ncu writes its messages there):"
      tail -20 "$raw"
      failed=1
      continue
    fi
    "$PY" "$HERE/profile_phases.py" compact --raw "$raw" --out "$out" || failed=1
    echo "  took $(( $(date +%s) - t0 )) s"
  done
done
echo "######## all done ($(date +%H:%M)), failed=$failed. results: ls $HERE/results/profiles"
