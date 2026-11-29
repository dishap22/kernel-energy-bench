#!/bin/sh
# Our part (attention ladder, decode incl. fp8, whole layer, co-location, attention+softmax pair,
# everything stacked, softmax block sizes, clock sweeps)
# measured with Disha's kernel-energy-bench, unchanged: keb.cli / keb.runner do every measurement
# (fp64 check, calibration, CUDA graphs, heat soak, 10 s windows, 2 s warm-up, 3 shuffled repeats,
# sampler flags, keb's CSV columns). keb_ours/run.py only adds our workloads to keb's WORKLOADS in memory.
#
#   sh keb_ours/run_keb.sh check      # ~3 min: builds libours.so, 1 quick window per workload
#   sh keb_ours/run_keb.sh            # the real run. Stop it any time (slot over, Ctrl-C): every finished step
#                                     # is kept and packed; the same command next slot continues from there
#   sh keb_ours/run_keb.sh list       # which stages are done
#   sh keb_ours/run_keb.sh pack       # (re)make the results tgz from whatever has finished
#
# Knobs: KEB=~/kernel-energy-bench  PY=$KEB/.venv/bin/python  STAGES="attn_d64 decode"  DEV=0
# Send back keb_results_<gpu>.tgz (next to this folder, rewritten after every stage). The raw Nsight reports
# (big; for the GUI) go into keb_reports_<gpu>.tgz: optional.
HERE=$(cd "$(dirname "$0")" && pwd); TOP=$(dirname "$HERE")
KEB=${KEB:-$HOME/kernel-energy-bench}
PY=${PY:-$KEB/.venv/bin/python}
DEV=${DEV:-0}
BUDGET_MIN=${BUDGET_MIN:-100000}   # no time limit: just stop it when the slot ends
OUT=$TOP/out_keb; mkdir -p "$OUT"
LOG=$OUT/run.log
START=$(date +%s)
export CUDA_VISIBLE_DEVICES=$DEV
export OURS_WEIGHTS=${OURS_WEIGHTS:-$TOP/llama_l0}

ts() { date '+%Y/%m/%d %H:%M:%S'; }
say() { echo "$(ts) $*" | tee -a "$LOG"; }
q() { nvidia-smi -i "$DEV" --query-gpu="$1" --format=csv,noheader,nounits 2>/dev/null | head -1 | sed 's/^ *//;s/ *$//'; }
GPUTAG=$(q name | sed 's/NVIDIA //;s/[^A-Za-z0-9][^A-Za-z0-9]*/_/g;s/_$//'); GPUTAG=${GPUTAG:-gpu}
PACK=$TOP/keb_results_$GPUTAG.tgz
pack() { (cd "$TOP" && tar czf "$PACK" --exclude='*.ncu-rep' --exclude='*.nsys-rep' --exclude='*.sqlite' out_keb 2>/dev/null
          ls out_keb/ncu/*/*.ncu-rep out_keb/nsys/*.nsys-rep >/dev/null 2>&1 &&
          tar czf "keb_reports_$GPUTAG.tgz" $(ls out_keb/ncu/*/*.ncu-rep out_keb/nsys/*.nsys-rep 2>/dev/null) 2>/dev/null); return 0; }
find_tool() {  # $1 = ncu | nsys
  for n in "$(command -v "$1" 2>/dev/null)" /usr/local/cuda/bin/$1 $(ls -d /usr/local/cuda*/bin/$1 /opt/nvidia/nsight-compute/*/$1 \
           /opt/nvidia/nsight-systems/*/bin/$1 /usr/local/cuda*/nsight-systems-*/bin/$1 /usr/local/NVIDIA-Nsight-Compute*/$1 2>/dev/null); do
    [ -n "$n" ] && [ -x "$n" ] && { echo "$n"; return 0; }
  done; return 1
}
can_lock() { sudo -n nvidia-smi -L >/dev/null 2>&1; }
unlock() { can_lock && sudo -n nvidia-smi -i "$DEV" -rgc >/dev/null 2>&1; return 0; }
# stopped at any moment (slot over, Ctrl-C, tmux killed): put the clocks back and pack what is done
trap 'pack' EXIT
trap 'say "stopped: finished steps are saved; run the same command next slot to continue"; unlock; exit 130' INT TERM HUP

# one STEP = one run of keb's command line. $1 = csv name, the rest = keb's options.
# a finished step is never rerun; a step cut off halfway keeps its rows (renamed *.interrupted_<time>.csv)
# and runs again from its start next time. every step takes 2-15 min, so a sudden stop loses at most that.
k() {
  _n=$1; shift
  STEP=$((STEP + 1)); _id=${STAGE}_$STEP; _csv=$OUT/${_id}_$_n.csv
  if [ -f "$OUT/.done_step_$_id" ]; then echo "$(ts) skip step $_id ($_n, done earlier)"; return 0; fi
  [ -f "$_csv" ] && mv "$_csv" "${_csv%.csv}.interrupted_$(date +%m%d%H%M).csv"
  echo "$(ts) \$ run.py $*" >> "$OUT/$STAGE.log"
  say "--- step $_id: $_n $*"
  { (cd "$KEB" && "$PY" "$HERE/run.py" "$@" --out "$_csv") 2>&1; echo $? > "$OUT/.rc"; } | tee -a "$OUT/$STAGE.log"
  if [ "$(cat "$OUT/.rc")" = 0 ]; then touch "$OUT/.done_step_$_id"; pack
  else say "FAILED: run.py $* (exit $(cat "$OUT/.rc"))"; FAILED=1; fi
  return 0
}
CLOCKS=default,2100,1800,1500,1200,900
case "$GPUTAG" in *5000*) CLOCKS=default,2100,1800,1500,1200,900 ;; esac

# ---------------------------------------------------------------- stages (keb's defaults unless said)
A10="A9*,A10*,torch*"
st_attn_d64() {      # every rung at S=4096; A9/A10 + torch at the other lengths
  k attn_d64 attn_d64 --shapes 4x4096
  for shp in 4x1024 4x2048 4x8192; do k attn_d64 attn_d64 --shapes $shp --variants "$A10"; done
}
st_attn_causal() {   # causal D64 at 4096; D128 causal at 2048/4096 (the layer's shape); D128 full at 4096
  k attn_d64_causal attn_d64_causal --shapes 4x4096 --variants "A8*,$A10"
  for shp in 4x2048 4x4096; do k attn_d128_causal attn_d128_causal --shapes $shp --variants "A8*,$A10"; done
  k attn_d128 attn_d128 --shapes 4x4096 --variants "A8*,$A10"
}
st_decode() {        # every decode rung at 16 x 16384; D4-D7 (+32 SMs) and torch at 4096 / 32768; MHA at 4096
  k decode_gqa decode_gqa --shapes 16x16384
  for shp in 16x4096 16x32768; do k decode_gqa decode_gqa --shapes $shp --variants "D4*,D5*,D6*,D7*,torch*"; done
  k decode_mha decode_mha --shapes 16x4096 --variants "D4_gqa,D5_fp8_kv,D6_unroll2,D7_fp8_unroll2,torch*"
}
st_layer() {         # whole layer, random and real Llama-2-7B weights. --no-graph: cuBLAS calls inside
  for w in layer_prefill layer_prefill_llama layer_decode layer_decode_llama; do
    case $w in *llama) [ -f "$OURS_WEIGHTS/emb.bin" ] || { say "no real weights in $OURS_WEIGHTS: $w skipped"; continue; } ;; esac
    k $w $w --no-graph
  done
}
st_coloc() {         # prefill + decode layers co-located on split SMs vs taking turns (D6 decode)
  for shp in 1x4 1x12 1x35; do k coloc coloc --no-graph --shapes $shp --variants "*_D6,serial_D4"; done
  [ -f "$OURS_WEIGHTS/emb.bin" ] && k coloc_llama coloc_llama --no-graph --shapes 1x12 --variants "*_D6"
  for shp in 1x1 1x3 1x8; do k coloc_pair coloc_pair --no-graph --shapes $shp; done
}
st_coloc_stacked() { # everything at once: fused prefill (A10d) + fp8 decode (D7), taking turns vs co-located.
                     # compare with coloc serial_D4 (plain A9 layer + D4, taking turns) at the same MxN = same work
  for shp in 1x4 1x12 1x35; do k coloc_stacked coloc_stacked --no-graph --shapes $shp; done
}
st_softmax_blk() {   # the keb softmax workload and kernels, block sizes 256 / 512 / 1024 (no code of ours)
  [ -f "$KEB/build/libkeb_softmax.so" ] || (cd "$KEB" && "$PY" -m scripts.build_kernels) >> "$OUT/$STAGE.log" 2>&1
  for shp in 16384x4096 2048x32768; do  # one step per shape
    STEP=$((STEP + 1)); _id=${STAGE}_$STEP; _csv=$OUT/${_id}_softmax_blk.csv
    [ -f "$OUT/.done_step_$_id" ] && continue
    [ -f "$_csv" ] && mv "$_csv" "${_csv%.csv}.interrupted_$(date +%m%d%H%M).csv"
    say "--- step $_id: the keb softmax $shp"
    { (cd "$KEB" && "$PY" -m scripts.run softmax --variants "S3*,S4*,S8*,torch_fp16" --blocks 256,512,1024 \
       --shapes $shp --out "$_csv") 2>&1; echo $? > "$OUT/.rc"; } | tee -a "$OUT/$STAGE.log"
    if [ "$(cat "$OUT/.rc")" = 0 ]; then touch "$OUT/.done_step_$_id"; pack; else FAILED=1; fi
  done
}
st_decode_clk() {    # keb's --sm-clocks sweep (sudo -n nvidia-smi), 5 s windows
  can_lock || { say "no sudo nvidia-smi here: clock sweeps skipped"; return 1; }
  k decode_clk decode_gqa --shapes 16x16384 --variants "D4_gqa,D5_fp8_kv,D6_unroll2,D7_fp8_unroll2,torch*" \
    --sm-clocks "$CLOCKS" --window 5 --soak 60
}
st_layer_clk() {
  can_lock || { say "no sudo nvidia-smi here: clock sweeps skipped"; return 1; }
  k layer_clk layer_decode --no-graph --sm-clocks default,1800,1500,1200 --window 5 --soak 60
  k layer_clk layer_prefill --no-graph --variants unfused_A9 --sm-clocks default,1800,1500,1200 --window 5 --soak 60
}
st_attn_clk() {      # is the A10d / flash / cuDNN order the same at every clock? (power-cap story)
  can_lock || { say "no sudo nvidia-smi here: clock sweeps skipped"; return 1; }
  k attn_clk attn_d128_causal --shapes 4x4096 --variants "A9*,A10d*,torch*" \
    --sm-clocks default,2100,1800,1500,1200 --window 5 --soak 60
}
st_coloc_clk() {     # co-location plus a clock lock: do the two savings add up?
  can_lock || { say "no sudo nvidia-smi here: clock sweeps skipped"; return 1; }
  k coloc_clk coloc --no-graph --shapes 1x12 --variants "serial_D6,split_d3?_D6" \
    --sm-clocks default,1800,1500,1200 --window 5 --soak 60
}
st_ncu() {           # Nsight Compute through keb's profiler code: why each rung costs what it costs
  NCU=$(find_tool ncu) || { say "no ncu found: profiles skipped"; return 1; }
  { (cd "$KEB" && "$PY" "$HERE/profile_ours.py" --ncu "$NCU" --out "$OUT/ncu") 2>&1; echo $? > "$OUT/.rc"; } | tee -a "$OUT/$STAGE.log"
  [ "$(cat "$OUT/.rc")" = 0 ] || FAILED=1
}
st_timeline() {      # Nsight Systems: kernels of both sides over time + DRAM / SM / tensor activity (1 s per config)
  NSYS=$(find_tool nsys) || { say "no nsys found: timeline skipped"; return 1; }
  mkdir -p "$OUT/nsys"
  for spec in "coloc 1x12 serial_D6,split_d3?_D6" "coloc_stacked 1x12 serial_D7,split_d3?_D7" "coloc_pair 1x3 serial,split_d3?"; do
    set -f; set -- $spec; set +f; w=$1; shp=$2; var=$3; r=$OUT/nsys/$w
    [ -f "$OUT/nsys/${w}_csv/kernels.csv" ] && continue
    for gm in "--gpu-metrics-devices=all" "--gpu-metrics-device=all" ""; do
      echo "$(ts) nsys $gm $w" >> "$OUT/$STAGE.log"
      (cd "$KEB" && OURS_NVTX=1 "$NSYS" profile --trace=cuda,nvtx $gm --sample=none --cpuctxsw=none -o "$r" --force-overwrite true \
         "$PY" "$HERE/run.py" $w --no-graph --shapes $shp --variants "$var" --window 1 --warmup 0.3 --repeats 2 --soak 0 \
         --out "$OUT/nsys/$w.csv") >> "$OUT/$STAGE.log" 2>&1 && [ -f "$r.nsys-rep" ] && break
    done
    [ -f "$r.nsys-rep" ] || { say "nsys failed for $w (see out_keb/timeline.log)"; FAILED=1; continue; }
    "$NSYS" export --type sqlite --force-overwrite true --output "$r.sqlite" "$r.nsys-rep" >> "$OUT/$STAGE.log" 2>&1
    python3 "$HERE/nsys_summary.py" "$r.sqlite" "$OUT/nsys/${w}_csv" 2>&1 | tee -a "$OUT/$STAGE.log"
    rm -f "$r.sqlite"; pack
  done
}
PLAN="attn_d64:28 attn_causal:30 decode:30 layer:18 coloc:40 coloc_stacked:18 ncu:70 timeline:8 softmax_blk:22 decode_clk:16 layer_clk:16 attn_clk:12 coloc_clk:9"

# ---------------------------------------------------------------- setup
setup() {
  [ -x "$PY" ] || { echo "no python at $PY (set PY=... or KEB=...)"; exit 1; }
  [ -d "$KEB/keb" ] || { echo "Disha's repo not at $KEB (set KEB=...)"; exit 1; }
  find "$HERE" -type f \( -name "*.sh" -o -name "*.py" \) -exec sed -i 's/\r$//' {} + 2>/dev/null
  if [ ! -f "$HERE/build/libours.so" ] || [ "$TOP/block/src/keb_api.cu" -nt "$HERE/build/libours.so" ] \
     || [ "$TOP/block/src/main.cu" -nt "$HERE/build/libours.so" ]; then
    say "building libours.so (~4 min)"
    sh "$HERE/build.sh" > "$OUT/build.log" 2>&1 || { tail -20 "$OUT/build.log"; say "build failed (out_keb/build.log)"; exit 1; }
  fi
  if [ ! -f "$OURS_WEIGHTS/emb.bin" ]; then
    say "real Llama-2-7B layer not found, downloading ~370 MB to $OURS_WEIGHTS"
    python3 "$TOP/tools/get_llama_layer.py" --out "$OURS_WEIGHTS" >> "$LOG" 2>&1 || say "download failed: the *_llama workloads are skipped"
  fi
  (cd "$KEB" && git rev-parse --short HEAD 2>/dev/null; git status --short 2>/dev/null | head -5) > "$OUT/keb_version.txt"
  say "kernel-energy-bench: $KEB at $(head -1 "$OUT/keb_version.txt") ($(sed -n '2,$p' "$OUT/keb_version.txt" | wc -l) local changes)"
}

case "${1:-all}" in
  list)
    trap - EXIT
    for s in $PLAN; do n=${s%%:*}; st=$(ls "$OUT"/.done_step_${n}_* 2>/dev/null | wc -l)
      [ -f "$OUT/.done_$n" ] && echo "done     $n" || echo "todo     $n (~${s#*:} min, $st steps already done)"; done; exit 0 ;;
  pack) pack; echo "packed $PACK"; trap - EXIT; exit 0 ;;
  check)
    setup; STAGE=check; STEP=0; rm -f "$OUT"/.done_step_check_*
    for w in attn_d64 attn_d128_causal decode_gqa decode_mha layer_prefill layer_decode coloc coloc_pair coloc_stacked; do
      sh_=""; case $w in attn*) sh_="--shapes 4x2048";; decode*) sh_="--shapes 16x4096";; coloc|coloc_stacked) sh_="--shapes 1x4";; coloc_pair) sh_="--shapes 1x1";; esac
      g=""; case $w in layer*|coloc*) g="--no-graph";; esac
      k check_$w $w $sh_ $g --window 0.5 --warmup 0.2 --repeats 1 --soak 0
    done
    NCU=$(find_tool ncu) && { (cd "$KEB" && "$PY" "$HERE/profile_ours.py" --ncu "$NCU" --only smoke --out "$OUT/ncu_check") 2>&1 | tail -4 | tee -a "$OUT/check.log"; } || say "no ncu found"
    NSYS=$(find_tool nsys) && say "nsys: $NSYS ($("$NSYS" --version 2>&1 | head -1))" || say "no nsys found: the timeline stage will be skipped"
    say "check done: look for FAIL lines above (out_keb/check.log); 'skip' lines for A0-A2 at big S are expected"
    grep -h ",failed," "$OUT"/check_*_check_*.csv 2>/dev/null | cut -d, -f8,13 | sort | uniq -c
    exit 0 ;;
esac

setup
unlock  # in case an earlier slot was cut off during a clock sweep
say "start: $(q name)"
for s in $PLAN; do
  n=${s%%:*}; STAGE=$n
  if [ -n "${STAGES:-}" ]; then case " $STAGES " in *" $n "*) ;; *) continue;; esac; fi
  [ -f "$OUT/.done_$n" ] && { say "skip $n (done earlier)"; continue; }
  el=$(( ($(date +%s) - START) / 60 ))
  if [ $((el + 5)) -gt "$BUDGET_MIN" ]; then say "STOP before $n: $el of $BUDGET_MIN min used. Next slot: run it again to continue."; break; fi
  say "=== $n (~${s#*:} min) temp $(q temperature.gpu) C"
  t0=$(date +%s)
  FAILED=0; STEP=0
  if "st_$n" && [ $FAILED = 0 ]; then touch "$OUT/.done_$n"; say "=== $n done in $(( ($(date +%s) - t0) / 60 )) min"; else say "=== $n not completed"; fi
  pack
done
say "finished. Send back: $PACK"
