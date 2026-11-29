#!/bin/sh
# Eval 3 final runs. ONE script for both GPUs (L40S with root, RTX PRO 5000 without). Resumable.
#
#   sh run_final.sh probe                     # 1-2 min: what this machine allows
#   nohup sh run_final.sh > run.out 2>&1 &    # the real run; safe to log out.  tail -f out/run.log
#   sh run_final.sh list                      # which stages are done
#   sh run_final.sh                           # next slot: finished stages are skipped
#
# Send back final_results_<gpu>.tgz (next to this script, rewritten after every stage). The Nsight
# reports (big, open them in Nsight Compute) go into ncu_reports_<gpu>.tgz; their CSV exports are in the first file.
#
# Knobs: DEV=0  BUDGET_MIN=170  STAGES="attn10 decode8"  PY=/path/python-with-torch  SOAK=0  TAILS="1200 1500"
#        LLAMA=/path/to/llama_l0 (real-weights stage; downloaded automatically if the machine has internet)
# Root-only stages (clock locks) skip themselves when the machine does not allow clock locking.
TOP=$(cd "$(dirname "$0")" && pwd)
cd "$TOP" || exit 1
DEV=${DEV:-0}
OUT=$TOP/out
BUDGET_MIN=${BUDGET_MIN:-170}
SOAK=${SOAK:-1}
mkdir -p "$OUT/probe"
START=$(date +%s)
LOG=$OUT/run.log

A=$TOP/attention/build/attention_bench
SMT=$TOP/smthrottle/build/smthrottle
DEC=$TOP/smthrottle/build/decode_bench
BLK=$TOP/block/build/block_bench
SFX=$TOP/softmax/build/softmax_bench
CLK=$TOP/build/clk_switch
NEWA=9,10,11,12,13,14        # A9 and the five A10 rungs

ts() { date '+%Y/%m/%d %H:%M:%S'; }
say() { echo "$(ts) $*" | tee -a "$LOG"; }
trun() { _f=$1; shift; echo "$(ts) \$ $*" >> "$OUT/$_f.log"
         { "$@" 2>&1; echo "exit=$?"; } | while IFS= read -r _l; do echo "$(ts) $_l"; done | tee -a "$OUT/$_f.log"
         _rc=$(tail -1 "$OUT/$_f.log" | sed -n 's/.*exit=\([0-9]*\)$/\1/p'); return "${_rc:-1}"; }
q() { nvidia-smi -i "$DEV" --query-gpu="$1" --format=csv,noheader,nounits 2>/dev/null | head -1 | sed 's/^ *//;s/ *$//'; }
GPUTAG=$(q name | sed 's/NVIDIA //;s/[^A-Za-z0-9][^A-Za-z0-9]*/_/g;s/_$//'); GPUTAG=${GPUTAG:-gpu}
PACK=$TOP/final_results_$GPUTAG.tgz
pack() { (cd "$TOP" && tar czf "$PACK" --exclude='*.ncu-rep' out 2>/dev/null
          ls out/ncu_full/*.ncu-rep >/dev/null 2>&1 && tar czf "ncu_reports_$GPUTAG.tgz" out/ncu_full/*.ncu-rep 2>/dev/null); }
has() { [ -f "$OUT/probe/$1" ]; }
admin() { $(cat "$OUT/probe/admin_cmd") -i "$DEV" "$@"; }
lock() { admin -lgc "$1,$1" >/dev/null 2>&1; }
unlock() { has CAN_LOCK && admin -rgc >/dev/null 2>&1; return 0; }
is_l40s() { case "$GPUTAG" in *L40S*) return 0;; esac; return 1; }

# ---------------------------------------------------------------- toolchain
find_cuda() {
  for d in "$(dirname "$(command -v nvcc 2>/dev/null)" 2>/dev/null)" /usr/local/cuda/bin $(ls -d /usr/local/cuda-1*/bin 2>/dev/null | sort -rV); do
    [ -n "$d" ] && [ -x "$d/nvcc" ] && { CUDA_BIN=$d; return 0; }
  done
  CUDA_BIN=""; return 1
}
find_cuda && PATH=$CUDA_BIN:$PATH && export PATH
CUDA_HOME=${CUDA_BIN%/bin}
cc=$(q compute_cap); ARCH=${ARCH:-$(echo "$cc" | tr -d '.')}; [ -n "$ARCH" ] || ARCH=89
find_ncu() {
  for n in "$(command -v ncu 2>/dev/null)" "$CUDA_BIN/ncu" $(ls -d /opt/nvidia/nsight-compute/*/ncu /usr/local/NVIDIA-Nsight-Compute*/ncu 2>/dev/null); do
    [ -n "$n" ] && [ -x "$n" ] && { echo "$n"; return 0; }
  done; return 1
}
find_py() {
  for p in "${PY:-}" "$TOP/.venv/bin/python" "$HOME/.venv/bin/python" "$HOME/kernel-energy-bench/.venv/bin/python" \
           "$HOME/pro5000/.venv/bin/python" $(ls -d "$HOME"/*/.venv/bin/python 2>/dev/null) python3; do
    [ -n "$p" ] || continue
    CUDA_VISIBLE_DEVICES=$DEV "$p" -c "import torch; x=torch.ones(4,device='cuda'); assert float((x+1).sum())==8" >/dev/null 2>&1 \
      && { echo "$p"; return 0; }
  done; return 1
}
PY=$(cat "$OUT/probe/py" 2>/dev/null)
[ -f "$OUT/probe/admin_cmd" ] && ADMIN_SMI="$(cat "$OUT/probe/admin_cmd") -i $DEV" && export ADMIN_SMI

# ---------------------------------------------------------------- GPU trace every second
FIELDS="timestamp,temperature.gpu,power.draw,clocks.sm,clocks.mem,clocks_throttle_reasons.active,utilization.gpu,memory.used"
nvidia-smi -i "$DEV" --query-gpu=$FIELDS --format=csv,noheader >/dev/null 2>&1 || FIELDS="timestamp,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu"
start_trace() {
  [ -s "$OUT/gpu_trace.csv" ] || echo "$FIELDS" > "$OUT/gpu_trace.csv"
  nvidia-smi -i "$DEV" --query-gpu=$FIELDS --format=csv,noheader,nounits -lms 1000 >> "$OUT/gpu_trace.csv" 2>/dev/null &
  TRACE_PID=$!
}
cleanup() {
  touch "$OUT/.stop_heat"
  [ -n "${HEAT_PID:-}" ] && { pkill -P "$HEAT_PID" 2>/dev/null; kill "$HEAT_PID" 2>/dev/null; }
  [ -n "${TRACE_PID:-}" ] && kill "$TRACE_PID" 2>/dev/null
  unlock
  pack
}
trap cleanup EXIT
trap 'say "interrupted"; exit 130' INT TERM HUP

# ---------------------------------------------------------------- heat soak (A9, power-capped) until temperature is flat
soak() {  # $1 min s, $2 max s
  [ "$SOAK" = 1 ] && [ -x "$A" ] || return 0
  rm -f "$OUT/.stop_heat"
  ( while [ ! -f "$OUT/.stop_heat" ]; do
      "$A" --device "$DEV" --variants 9 --Ns 4096 --B 4 --H 32 --D 64 --blocks 128 --trials 1 --window 20 \
           --warmup 0.5 --idle 0.2 --cooldown 0 --out /dev/null >/dev/null 2>&1 || break
    done ) &
  HEAT_PID=$!
  sk0=$(date +%s); hist=""; T0=$(q temperature.gpu)
  while :; do
    sleep 15
    el=$(( $(date +%s) - sk0 )); tc=$(q temperature.gpu); tc=${tc:-0}; hist="$hist $tc"
    old=$(echo $hist | awk '{ if (NF >= 5) print $(NF-4) }')
    if [ "$el" -ge "$1" ] && [ -n "$old" ] && [ $((tc - old)) -le 1 ]; then why="stable"; break; fi
    if [ "$el" -ge "$2" ]; then why="time cap"; break; fi
  done
  touch "$OUT/.stop_heat"; pkill -P "$HEAT_PID" 2>/dev/null; kill "$HEAT_PID" 2>/dev/null; wait "$HEAT_PID" 2>/dev/null; HEAT_PID=""
  echo "$(ts) soak ${el}s: ${T0} -> ${tc} C, $why, power $(q power.draw) W, sm $(q clocks.sm) MHz" | tee -a "$OUT/soak.log" "$LOG"
}

busy_check() {
  n=$(nvidia-smi -i "$DEV" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
  if [ "$n" -gt 0 ]; then
    say "WARNING: $n other process(es) on the GPU; waiting up to 10 min"
    w=0; while [ "$n" -gt 0 ] && [ $w -lt 600 ]; do sleep 30; w=$((w+30)); n=$(nvidia-smi -i "$DEV" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .); done
    [ "$n" -gt 0 ] && { say "WARNING: GPU still shared; this stage's energy is suspect"; echo "$(ts) $STAGE shared" >> "$OUT/shared_gpu.txt"; }
  fi
}

lock_clocks() {  # CLOCKS env, else the usual list capped at this board's max
  if [ -n "${CLOCKS:-}" ]; then echo "$CLOCKS"; return; fi
  mx=$(cat "$OUT/probe/max_sm" 2>/dev/null); mx=${mx:-2100}
  for c in 2100 1800 1500 1200 900; do [ "$c" -le "$mx" ] && printf '%s ' "$c"; done
}

# best A10 rung (lowest energy, passed checks) at the layer's attention shape: D=128, S=2048, causal
best_a10() {
  f=$OUT/attn10/results_d128.csv
  b=$(awk -F, 'NR>1 && $6>=10 && $11==2048 && $12==128 && $40==1 && $36==1 { if (best=="" || $23<e) { e=$23; best=$6 } } END { print best }' "$f" 2>/dev/null)
  echo "${b:-9}"
}

# ================================================================ stages
st_probe() {
  P=$OUT/probe
  {
    echo "date: $(ts)   user: $(id -un) (uid $(id -u))   host: $(hostname)"
    uname -sr
    command -v sbatch >/dev/null && echo "SLURM present (sbatch)"
    nvidia-smi -L
    nvidia-smi -i "$DEV" --query-gpu=name,driver_version,compute_cap,pstate,power.limit,power.default_limit,clocks.max.sm,clocks.max.mem,temperature.gpu --format=csv
    echo "nvcc: ${CUDA_BIN:-NOT FOUND}"; [ -n "$CUDA_BIN" ] && nvcc --version | tail -2
    echo "target arch: sm_$ARCH"
    n=$(find_ncu) && { echo "ncu: $n"; "$n" --version | tail -1; } || echo "ncu: NOT FOUND"
    grep -i RmProfilingAdminOnly /proc/driver/nvidia/params 2>/dev/null | sed 's/^/driver param: /'
    p=$(find_py) && { echo "python with CUDA torch: $p"; echo "$p" > "$P/py"
      CUDA_VISIBLE_DEVICES=$DEV "$p" -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,torch.cuda.get_device_name(0))"; } \
      || echo "python with CUDA torch: NOT FOUND (torch baselines skipped; set PY=...)"
    echo "--- admin rights (each test is undone right away)"
    rm -f "$P/CAN_LOCK" "$P/admin_cmd"
    if [ "$(id -u)" = 0 ]; then cands="nvidia-smi"; else cands="sudo"; fi
    for c in $cands; do
      [ "$c" = sudo ] && c="sudo -n nvidia-smi"
      if $c -i "$DEV" -lgc 1500,1500 >/dev/null 2>&1; then $c -i "$DEV" -rgc >/dev/null 2>&1; echo "$c" > "$P/admin_cmd"; touch "$P/CAN_LOCK"; break; fi
    done
    [ -f "$P/admin_cmd" ] || echo "sudo -n nvidia-smi" > "$P/admin_cmd"
    has CAN_LOCK && echo "CLOCK LOCK: YES (via '$(cat "$P/admin_cmd")')" || echo "CLOCK LOCK: no -> root stages are skipped"
    echo "$(q clocks.max.sm)" > "$P/max_sm"
    echo "--- other GPU processes"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
    echo "--- free disk here: $(df -h . | tail -1)"
  } 2>&1 | tee "$P/probe.txt"
  nvidia-smi -q -i "$DEV" > "$P/nvidia-smi-q.txt" 2>&1
  [ -s "$P/probe.txt" ]
}

st_build() {
  [ -n "$CUDA_BIN" ] || { say "no nvcc found: put your CUDA bin folder on PATH and rerun"; return 1; }
  find "$TOP" -type f \( -name "*.sh" -o -name "*.py" \) -exec sed -i 's/\r$//' {} + 2>/dev/null
  for d in attention smthrottle block softmax; do
    trun build make -C "$TOP/$d" ARCHS="$ARCH" NVCC=nvcc
  done
  mkdir -p "$TOP/build"
  trun build nvcc -O2 -std=c++17 -arch=sm_$ARCH -o "$CLK" "$TOP/tools/clk_switch.cu" -I"$CUDA_HOME/include" \
       -L"$CUDA_HOME/lib64/stubs" -lnvidia-ml
  ok=0
  for b in "$A" "$DEC" "$BLK"; do [ -x "$b" ] && ok=$((ok+1)) || say "build: $b missing (see out/build.log)"; done
  "$A" --list > "$OUT/probe/attention_variants.txt" 2>&1
  [ $ok -eq 3 ]
}

st_check() {  # correctness of every new rung before any energy run (normal + peaked inputs, full + causal, D 64/128)
  O=$OUT/check; mkdir -p "$O"
  for D in 64 128; do for c in 0 1; do for dist in normal peaked; do
    trun check "$A" --device "$DEV" --B 4 --H 32 --D $D --check_only 1 --Ns 1024,2048 --causal $c --dist $dist \
      --variants 8,$NEWA --out "$O/attn_check.csv"
  done; done; done
  bad=$(awk -F, 'NR>1 && $36!=1' "$O/attn_check.csv" | wc -l)
  say "attention checks: $bad failing rows (should be 0; failing rungs are left out of the layer stage)"
  [ -s "$O/attn_check.csv" ]
}

st_attn10() {  # A10a-e vs A9 (+A6, A8) and torch flash / cuDNN, same session
  O=$OUT/attn10; mkdir -p "$O"; S="--device $DEV --H 32 --blocks 128 --trials 3"; soak 60 240
  trun attn10 "$A" $S --B 4 --D 64 --Ns 1024,2048,4096,8192 --causal 0 --variants 6,8,$NEWA --out "$O/results.csv"
  trun attn10 "$A" $S --B 4 --D 64 --Ns 4096 --causal 1 --variants 8,$NEWA --out "$O/results.csv"
  trun attn10 "$A" $S --B 4 --D 128 --Ns 2048,4096 --causal 1 --variants $NEWA --out "$O/results_d128.csv"
  trun attn10 "$A" $S --B 4 --D 128 --Ns 4096 --causal 0 --variants $NEWA --out "$O/results_d128.csv"
  trun attn10 "$A" $S --B 4 --D 64 --Ns 4096 --causal 0 --dist peaked --variants 9,10,11,12,13,14 --out "$O/results_peaked.csv"
  if [ -n "$PY" ]; then
    cd "$TOP/attention"; T="env CUDA_VISIBLE_DEVICES=$DEV $PY scripts/bench_torch.py --H 32 --B 4 --trials 3"
    trun attn10 $T --D 64 --Ns 1024,2048,4096,8192 --causal 0 --baselines torch_flash_fp16,torch_cudnn_fp16 --out "$O/results_torch.csv"
    trun attn10 $T --D 64 --Ns 4096 --causal 1 --baselines torch_flash_fp16,torch_cudnn_fp16 --out "$O/results_torch.csv"
    trun attn10 $T --D 128 --Ns 2048,4096 --causal 1 --baselines torch_flash_fp16,torch_cudnn_fp16 --out "$O/results_torch_d128.csv"
    trun attn10 $T --D 128 --Ns 4096 --causal 0 --baselines torch_flash_fp16,torch_cudnn_fp16 --out "$O/results_torch_d128.csv"
    trun attn10 $T --D 64 --Ns 4096 --causal 0 --dist peaked --baselines torch_flash_fp16 --out "$O/results_torch_peaked.csv"
    cd "$TOP"
  fi
  say "best A10 rung at the layer shape (D=128, S=2048, causal): $(best_a10)"
  [ -s "$OUT/attn10/results.csv" ]
}

st_decode8() {  # D4 vs D5 (fp8 KV) vs D6 (more loads in flight) vs D7, GQA + the layer's MHA shape, fewer SMs
  O=$OUT/decode8; mkdir -p "$O"; soak 60 240; SH="--B 16 --Hq 32 --Hkv 8 --D 128"
  trun decode8 "$DEC" --device "$DEV" $SH --Ls 4096,16384,32768 --variants 4,5,6,7 --trials 5 --lock 0 --out "$O/results_decode.csv"
  trun decode8 "$DEC" --device "$DEV" --B 16 --Hq 32 --Hkv 32 --D 128 --Ls 4096 --variants 4,5,6,7 --trials 5 --lock 0 --out "$O/results_decode_mha.csv"
  trun decode8 "$DEC" --device "$DEV" $SH --Ls 16384 --variants 4,5,6,7 --sms 16,24,32,48,all --trials 5 --lock 0 --out "$O/results_decode_sms.csv"
  [ -s "$O/results_decode.csv" ]
}

st_layer_fused() {  # whole layer: unfused vs fused prefill (4 kernels removed), decode with D4 vs D6
  O=$OUT/layer_fused; mkdir -p "$O"; soak 60 240
  best=$(best_a10)
  trun layer_fused "$BLK" --device "$DEV" --phases prefill,prefill_fused,decode --mechs none --ks "" --fattn 9 --dvar 4 \
    --trials 3 --lock 0 --out "$O/results_kernels_a9_d4.csv" --bout "$O/results_layer_a9_d4.csv"
  trun layer_fused "$BLK" --device "$DEV" --phases prefill,prefill_fused,decode --mechs none --ks "" --fattn "$best" --dvar 6 \
    --trials 3 --lock 0 --out "$O/results_kernels_best_d6.csv" --bout "$O/results_layer_best_d6.csv"
  echo "fattn=$best" > "$O/best_a10.txt"
  [ -s "$O/results_layer_a9_d4.csv" ]
}

st_coloc_new() {  # co-location again in this session, decode D4 vs D6 (the fix for the starved co-located decode)
  O=$OUT/coloc_new; mkdir -p "$O"; soak 60 240
  for dv in 4 6; do
    trun coloc_new "$BLK" --device "$DEV" --phases "" --coloc 1 --splits 24,32,48 --dvar $dv --trials 3 --lock 0 \
      --cout "$O/results_coloc_d$dv.csv" --out /dev/null --bout /dev/null
  done
  trun coloc_new "$BLK" --device "$DEV" --phases "" --coloc 2 --splits 32 --mixes 0.25,0.5,0.75 --dvar 6 --trials 3 --lock 0 \
    --mout "$O/results_mix_d6.csv" --cout "$O/mix_alone_d6.csv" --out /dev/null --bout /dev/null
  [ -s "$O/results_coloc_d4.csv" ]
}

st_dyn_split() {  # dynamic split: a trace of changing prefill/decode mixes; per segment the cheapest split vs any fixed one
  O=$OUT/dyn_split; mkdir -p "$O"; soak 60 240
  trun dyn_split "$BLK" --device "$DEV" --phases "" --coloc 3 --splits 32,64 --mixes 0.1,0.25,0.5,0.75,0.9 \
    --trace "${TRACE:-0.75,0.25,0.5,0.1,0.9,0.5}" --dvar 6 --trials 3 --lock 0 --tout "$O/results_trace.csv" \
    --mout "$O/results_mix_calib.csv" --cout "$O/alone.csv" --out /dev/null --bout /dev/null
  [ -s "$O/results_trace.csv" ]
}

get_llama() {  # real Llama-2-7B layer 0 (~370 MB download, HTTP range requests; or copy a llama_l0/ folder here)
  W=${LLAMA:-$TOP/llama_l0}
  [ -s "$W/down.bin" ] && [ -s "$W/emb.bin" ] && { echo "$W"; return 0; }
  python3 "$TOP/tools/get_llama_layer.py" --out "$W" >> "$OUT/layer_real.log" 2>&1 && [ -s "$W/emb.bin" ] && { echo "$W"; return 0; }
  return 1
}

st_layer_real() {  # whole layer + co-location with REAL Llama-2-7B weights and token embeddings (random before)
  W=$(get_llama) || { say "layer_real: could not download the weights (no internet?). Run 'python3 tools/get_llama_layer.py' on a machine with internet and copy llama_l0/ next to run_final.sh (or set LLAMA=dir), then RETRY=1"; return 1; }
  O=$OUT/layer_real; mkdir -p "$O"; soak 60 240; best=$(best_a10)
  cp "$W/meta.txt" "$O/" 2>/dev/null
  for wt in real random; do
    WA=""; [ $wt = real ] && WA="--weights $W"
    trun layer_real "$BLK" --device "$DEV" --phases prefill,prefill_fused,decode --mechs none --ks "" --fattn "$best" --dvar 6 \
      $WA --trials 3 --lock 0 --out "$O/results_kernels_$wt.csv" --bout "$O/results_layer_$wt.csv"
  done
  trun layer_real "$BLK" --device "$DEV" --phases "" --coloc 2 --splits 32 --mixes 0.25,0.5,0.75 --dvar 6 --weights "$W" \
    --trials 3 --lock 0 --mout "$O/results_mix_real.csv" --cout "$O/mix_alone_real.csv" --out /dev/null --bout /dev/null
  [ -s "$O/results_layer_real.csv" ]
}

st_pair_coloc() {  # co-locate a different pair: causal attention (compute-bound) + softmax rows (memory-bound)
  O=$OUT/pair_coloc; mkdir -p "$O"; soak 60 240; best=$(best_a10)
  trun pair_coloc "$BLK" --device "$DEV" --phases "" --pair 1 --fattn "$best" --coloc 1 --splits 16,32,48 --trials 3 --lock 0 \
    --cout "$O/results_pair.csv" --out /dev/null --bout /dev/null
  trun pair_coloc "$BLK" --device "$DEV" --phases "" --pair 1 --fattn "$best" --coloc 2 --splits 32 --mixes 0.25,0.5,0.75 \
    --trials 3 --lock 0 --mout "$O/results_pair_mix.csv" --cout "$O/pair_alone.csv" --out /dev/null --bout /dev/null
  [ -s "$O/results_pair.csv" ]
}

st_coloc_tail() {  # ROOT: lower the clock for the decode-only tail once prefill is done
  has CAN_LOCK || { say "coloc_tail: no clock lock on this machine, skipped"; return 1; }
  O=$OUT/coloc_tail; mkdir -p "$O"; soak 60 240
  for T in ${TAILS:-1200 1500}; do
    trun coloc_tail "$BLK" --device "$DEV" --phases "" --coloc 2 --splits 32 --mixes 0.25,0.5,0.75 --dvar 4 --tail_mhz "$T" \
      --trials 3 --lock 0 --mout "$O/results_mix_tail$T.csv" --cout "$O/mix_alone_tail$T.csv" --out /dev/null --bout /dev/null
  done
  unlock; [ -s "$O/results_mix_tail1200.csv" ] || ls "$O"/results_mix_tail*.csv >/dev/null 2>&1
}

st_ncu_full() {  # Nsight Compute FULL set (stall reasons, source counters): attention A8-A10e + torch flash, decode
  n=$(find_ncu) || { say "ncu not found, skipped"; return 1; }
  O=$OUT/ncu_full; mkdir -p "$O"; PATH=$(dirname "$n"):$PATH; export PATH
  NC="ncu --set full --import-source yes --cache-control all -f"
  ncux() { ncu -i "$1.ncu-rep" --page raw --csv --print-units base > "$1_raw.csv" 2>/dev/null
          ncu -i "$1.ncu-rep" --page details --csv --print-units base > "$1_details.csv" 2>/dev/null; }
  trun ncu_full $NC -k regex:k_mma -o "$O/attn_d64_s4096" "$A" --device "$DEV" --profile 1 --Ns 4096 --B 4 --H 32 --D 64 --causal 0 \
    --variants 8,$NEWA --blocks 128 --manifest "$O/manifest_d64.csv"; ncux "$O/attn_d64_s4096"
  trun ncu_full $NC -k regex:k_mma -o "$O/attn_d128_s2048_causal" "$A" --device "$DEV" --profile 1 --Ns 2048 --B 4 --H 32 --D 128 --causal 1 \
    --variants $NEWA --blocks 128 --manifest "$O/manifest_d128.csv"; ncux "$O/attn_d128_s2048_causal"
  if [ -n "$PY" ]; then
    cd "$TOP/attention"
    for cfg in "64 4096 0" "128 2048 1"; do
      set -- $cfg
      trun ncu_full env CUDA_VISIBLE_DEVICES=$DEV $NC -k regex:flash --launch-skip 3 --launch-count 1 -o "$O/torch_flash_d$1_s$2_c$3" \
        "$PY" scripts/bench_torch.py --Ns $2 --B 4 --H 32 --D $1 --causal $3 --baselines torch_flash_fp16 --trials 1 --window 0.2 \
        --warmup 0.2 --idle 0.1 --cooldown 0 --out /dev/null; ncux "$O/torch_flash_d$1_s$2_c$3"
    done
    cd "$TOP"
  fi
  for v in 4 5 6; do for k in 0 32; do
    trun ncu_full $NC -k regex:k_dec --launch-skip 2 --launch-count 2 -o "$O/decode_D${v}_sms$k" "$DEC" --device "$DEV" \
      --B 16 --Hq 32 --Hkv 8 --D 128 --Ls 16384 --variants $v --sms $k --trials 1 --window 0.05 --warmup 0 --idle 0.1 --cooldown 0 --out /dev/null
    ncux "$O/decode_D${v}_sms$k"
  done; done
  if has CAN_LOCK && lock 1095; then  # the co-located decode ran at ~1094 MHz (shared, power-capped clock)
    for v in 4 6; do
      trun ncu_full $NC --clock-control none -k regex:k_dec --launch-skip 2 --launch-count 2 -o "$O/decode_D${v}_sms32_1095MHz" "$DEC" --device "$DEV" \
        --B 16 --Hq 32 --Hkv 8 --D 128 --Ls 16384 --variants $v --sms 32 --trials 1 --window 0.05 --warmup 0 --idle 0.1 --cooldown 0 --out /dev/null
      ncux "$O/decode_D${v}_sms32_1095MHz"
    done
    unlock
  fi
  ls "$O"/*.ncu-rep >/dev/null 2>&1
}

st_clk_switch() {  # ROOT: how long a clock change takes to bite (decides whether per-phase / per-kernel DVFS is practical)
  has CAN_LOCK && [ -x "$CLK" ] || { say "clk_switch: no clock lock (or tool not built), skipped"; return 1; }
  O=$OUT/clk_switch; mkdir -p "$O"
  mx=$(cat "$OUT/probe/max_sm"); hi=2100; [ "${mx:-2100}" -lt 2100 ] && hi=$mx
  trun clk_switch "$CLK" --device "$DEV" --hi "$hi" --lo 1200 --n 6 --out "$O/clk_switch.csv" --trace "$O/clk_trace.csv"
  trun clk_switch "$CLK" --device "$DEV" --hi 1500 --lo 900 --n 4 --out "$O/clk_switch_small.csv" --trace "$O/clk_trace_small.csv"
  unlock; [ -s "$O/clk_switch.csv" ]
}

st_layer_clk() {  # ROOT: fused layer + D6 decode at locked clocks (one lock = decode -24% on L40S before)
  has CAN_LOCK || { say "layer_clk: no clock lock, skipped"; return 1; }
  O=$OUT/layer_clk; mkdir -p "$O"; best=$(best_a10)
  for c in ${LAYER_CLOCKS:-1500 1200}; do
    lock "$c" || { say "cannot lock $c"; continue; }
    trun layer_clk "$BLK" --device "$DEV" --phases prefill,prefill_fused,decode --mechs none --ks "" --fattn "$best" --dvar 6 \
      --trials 3 --lock "$c" --out "$O/results_kernels.csv" --bout "$O/results_layer.csv"
  done
  unlock; [ -s "$O/results_layer.csv" ]
}

st_decode_clk() {  # ROOT: D4-D7 clock curve, all SMs and 32 SMs
  has CAN_LOCK || { say "decode_clk: no clock lock, skipped"; return 1; }
  O=$OUT/decode_clk; mkdir -p "$O"
  for c in $(lock_clocks); do
    lock "$c" || continue
    trun decode_clk "$DEC" --device "$DEV" --B 16 --Hq 32 --Hkv 8 --D 128 --Ls 16384 --variants 4,5,6,7 --sms 0,32 --trials 3 \
      --lock "$c" --out "$O/results_decode_clk.csv"
  done
  unlock; [ -s "$O/results_decode_clk.csv" ]
}

st_softmax_blk() {  # profile finding: block <= 256 -> 1.42x DRAM traffic at long rows; try 512 / 1024
  O=$OUT/softmax_blk; mkdir -p "$O"; soak 30 120
  trun softmax_blk "$SFX" --device "$DEV" --regime dram --target_mb 128 --Ns 4096,16384,32768 --blocks 256,512,1024 \
    --variants S3_block_shfl,S4_block_vec4,S8_fp16_io --trials 3 --out "$O/results.csv"
  [ -s "$O/results.csv" ]
}

# name:est_min in priority order (root stages skip themselves without clock control)
PLAN="probe:2 build:10 check:4 attn10:15 decode8:12 layer_fused:10 coloc_new:15 dyn_split:12 layer_real:15 pair_coloc:8 coloc_tail:16 ncu_full:20 clk_switch:3 layer_clk:12 decode_clk:12 softmax_blk:8"

run_stage() {
  STAGE=$1
  [ -f "$OUT/.done_$1" ] && { say "skip $1 (done earlier)"; return 0; }
  el=$(( ($(date +%s) - START) / 60 ))
  if [ $((el + $2)) -gt "$BUDGET_MIN" ]; then
    say "STOP before $1 (~$2 min): $el of $BUDGET_MIN min used. Next slot: run 'sh run_final.sh' again to continue."; return 2
  fi
  [ "$1" != probe ] && [ "$1" != build ] && busy_check
  say "=== $1 (~$2 min) temp $(q temperature.gpu) C"
  STG_T0=$(date +%s)
  if "st_$1"; then touch "$OUT/.done_$1"; say "=== $1 done in $(( ($(date +%s) - STG_T0) / 60 )) min"
  else say "=== $1 not completed (see out/$1.log)"; touch "$OUT/.tried_$1"; fi
  unlock; pack; return 0
}

case "${1:-all}" in
  list) for s in $PLAN; do n=${s%%:*}; if [ -f "$OUT/.done_$n" ]; then echo "done     $n"; elif [ -f "$OUT/.tried_$n" ]; then echo "skipped  $n (ran, did not complete or not possible here)"; else echo "todo     $n (~${s#*:} min)"; fi; done; trap - EXIT; exit 0 ;;
  probe) start_trace; st_probe && touch "$OUT/.done_probe"; exit 0 ;;
esac

start_trace
say "start: budget $BUDGET_MIN min, sm_$ARCH, $(q name)"
for s in $PLAN; do
  n=${s%%:*}
  if [ -n "${STAGES:-}" ]; then case " $STAGES probe build " in *" $n "*) ;; *) continue;; esac; fi
  # a stage that ran but could not complete (e.g. root-only on a no-root machine) is not retried every slot
  [ -f "$OUT/.tried_$n" ] && [ -z "${RETRY:-}" ] && { say "skip $n (tried before; RETRY=1 to try again)"; continue; }
  run_stage "$n" "${s#*:}" || break
  if [ "$n" = build ] && [ ! -f "$OUT/.done_build" ]; then say "build failed, stopping (send the tgz anyway)"; break; fi
  if [ "$n" = build ] && [ ! -f "$OUT/.soaked" ]; then soak 120 600; touch "$OUT/.soaked"; fi
  PY=$(cat "$OUT/probe/py" 2>/dev/null)
  [ -f "$OUT/probe/admin_cmd" ] && ADMIN_SMI="$(cat "$OUT/probe/admin_cmd") -i $DEV" && export ADMIN_SMI
done
say "finished. Send back: $PACK"
