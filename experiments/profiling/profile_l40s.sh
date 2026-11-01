#!/usr/bin/env bash
# Nsight Compute profiling of the softmax ladder on the L40S, one launch per (shape, variant).
# NOT an energy run: ncu replays each kernel ~40 times, so never trust time/energy from here.
#
#   KEB_REPO=~/kernel-energy-bench ./profile_l40s.sh            # phase A then B
#   PHASES=A ./profile_l40s.sh                                  # only phase A (no sudo needed)
#   QUICK=1 ./profile_l40s.sh                                   # 2 shapes x 3 variants, ~2 min smoke test
#
# Single-GPU assumption: the app sees only GPU $GPU (CUDA_VISIBLE_DEVICES).
# Phase A: every variant at all 8 shapes of the DRAM and L2 runs, default (unlocked) clocks.
# Phase B: the pairs behind claims D3/D4/D5/D6 with the SM clock locked (needs sudo -n nvidia-smi).
# Writes reports/<phase>/<shape>__<variant>.ncu-rep and a .csv next to each, then summary.csv.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export KEB_REPO="${KEB_REPO:-$HOME/kernel-energy-bench}"
PY="${PY:-$KEB_REPO/.venv/bin/python}"
GPU="${GPU:-0}"
OUT="${OUT:-$HERE/reports}"
PHASES="${PHASES:-A B}"
NCU="${NCU:-ncu}"

DRAM_SHAPES="65536x1024 16384x4096 4096x16384 2048x32768"
L2_SHAPES="4096x1024 1024x4096 256x16384 128x32768"
ALL="torch torch_fp16 S0_naive S1_online S2_block_smem S3_block_shfl S4_block_vec4 S5_warp_per_row S6_smem_cache S7_fastmath S8_fp16_io"
B_SHAPES="16384x4096 128x32768"
B_VARIANTS="torch torch_fp16 S2_block_smem S3_block_shfl S7_fastmath S8_fp16_io"
B_CLOCKS="${B_CLOCKS:-2100 900}"
if [[ -n "${QUICK:-}" ]]; then
  DRAM_SHAPES="16384x4096"; L2_SHAPES="128x32768"; ALL="torch_fp16 S3_block_shfl S8_fp16_io"
  B_SHAPES="128x32768"; B_VARIANTS="torch_fp16 S8_fp16_io"; B_CLOCKS="900"
fi

# explicit metrics on top of --set full, so the summary columns exist on any ncu version
METRICS=dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,lts__t_sector_hit_rate.pct,\
smsp__inst_executed.sum,sm__warps_active.avg.pct_of_peak_sustained_active,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,\
lts__throughput.avg.pct_of_peak_sustained_elapsed,\
gpu__time_duration.sum,launch__grid_size,launch__block_size,sm__cycles_elapsed.avg.per_second

[[ -x "$PY" ]] || { echo "no python at $PY (set PY= or KEB_REPO=)"; exit 1; }
[[ -f "$KEB_REPO/build/libkeb_softmax.so" ]] || { echo "build the kernels first: cd $KEB_REPO && uv run python -m scripts.build_kernels"; exit 1; }
if nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$GPU" | grep -q .; then
  echo "WARNING: another process is using GPU $GPU:"; nvidia-smi --query-compute-apps=pid,process_name --format=csv -i "$GPU"
fi

profile() {  # phase shape variant
  local dir="$OUT/$1" rep="$OUT/$1/$2__$3"
  mkdir -p "$dir"
  if [[ -f "$rep.csv" ]]; then echo "  have $1 $2 $3"; return; fi
  echo "  ncu $1 $2 $3"
  # --cache-control none: don't flush L2 between replay passes (L2 shapes must stay in L2)
  # --clock-control none: profile at the clock the GPU actually runs (base clock is ncu's default)
  if "$NCU" --set full --metrics "$METRICS" --cache-control none --clock-control none \
        --profile-from-start off -f -o "$rep" \
        env CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$HERE/ncu_one.py" --variant "$3" --shape "$2" \
        > "$rep.log" 2>&1 && [[ -f "$rep.ncu-rep" ]]; then
    "$NCU" --import "$rep.ncu-rep" --page raw --csv --print-units base > "$rep.csv"
  else
    echo "    skipped/failed: $(grep -v '^==PROF==' "$rep.log" | tail -1)"
  fi
}

BUS=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$GPU")
reset_gpu() { sudo -n nvidia-smi -i "$BUS" -rgc >/dev/null && echo "SM clock unlocked on $BUS"; }

for phase in $PHASES; do
  case $phase in
  A)
    echo "== phase A: all variants, default clocks"
    for s in $DRAM_SHAPES $L2_SHAPES; do for v in $ALL; do profile A "$s" "$v"; done; done
    ;;
  B)
    sudo -n nvidia-smi -i "$BUS" -q -d CLOCK >/dev/null 2>&1 || { echo "phase B needs passwordless sudo for nvidia-smi; skipping"; continue; }
    trap 'reset_gpu; exit 130' INT TERM HUP
    for clk in $B_CLOCKS; do
      echo "== phase B: SM clock locked at $clk MHz"
      sudo -n nvidia-smi -i "$BUS" -lgc "$clk,$clk" >/dev/null || { echo "lock failed"; continue; }
      for s in $B_SHAPES; do for v in $B_VARIANTS; do profile "B$clk" "$s" "$v"; done; done
    done
    reset_gpu; trap - INT TERM HUP
    ;;
  esac
done

"$PY" "$HERE/summarize_ncu.py" "$OUT" > "$OUT/summary.txt" && echo "wrote $OUT/summary.csv and $OUT/summary.txt"
