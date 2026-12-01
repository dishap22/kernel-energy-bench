#!/usr/bin/env bash
# SM clocks below 900 MHz (feedback after eval 3). In every earlier sweep, 21 kernels used the least energy at
# 900 MHz, the lowest clock tried, so their real minimum was never found. This measures them again at
# default, 900, 750, 600, 450, 300 and 210 MHz (210 is the L40S minimum). default and 900 are repeated so the
# new clocks are compared with an anchor from the same session: drift between sessions is a few %, as big as
# the steps being looked for.
#
# Run from the repo root on the L40S, inside tmux. Needs passwordless `sudo nvidia-smi` and committed code
# (every row records the commit that made it):
#   bash scripts/run_low_clocks.sh check    # ~3 min: do the locks hold at 210 MHz? saves nothing in results/
#   bash scripts/run_low_clocks.sh          # the real run, ~2.5 h. Stop it any time; the same command continues
#   bash scripts/run_low_clocks.sh report   # the tables, from whatever has finished
#
#   step                     kernels                                              run by
#   softmax_clocks_low       softmax 16384x4096: S2-S8, torch                     scripts/run_all.py
#   layernorm_clocks_low     LayerNorm 16384x4096: L1-L3, torch, torch_fp16       scripts/run_all.py
#   moe_clocks_e8_low        MoE routing 8388608x8: R1, R2, R4, R5, R6            scripts/run_all.py
#   decode_clocks_low        decode attention 16x16384: D4, D6, torch SDPA        experiments/keb_integration/run.py
#   layer_decode_clocks_low  decode layer 16x4096: D4, D6, also at 1200 MHz       experiments/keb_integration/run.py
#                            (the earlier keb layer sweep stopped at 1200)
#
# Each step writes results/<gpu>/<step>.partial.csv and renames it to <step>.csv when it finishes; finished
# steps are skipped. keb puts the clocks back however a step ends; after a kill -9: sudo nvidia-smi -rgc
# Knobs: PY (default .venv/bin/python, else `uv run python`). keb always measures GPU 0.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -z "${PY:-}" ]]; then
  if [[ -x .venv/bin/python ]]; then PY=.venv/bin/python; else PY="uv run python"; fi
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0

reset_clocks() { sudo -n nvidia-smi -i 0 -rgc >/dev/null 2>&1 || true; }

preflight() {
  sudo -n nvidia-smi -L >/dev/null 2>&1 || { echo "needs passwordless sudo nvidia-smi (sudo -n -l should list it)"; exit 1; }
  local lo hi
  lo=$(nvidia-smi -i 0 --query-supported-clocks=graphics --format=csv,noheader,nounits | sort -n | head -1)
  hi=$(nvidia-smi -i 0 --query-supported-clocks=graphics --format=csv,noheader,nounits | sort -n | tail -1)
  echo "GPU: $(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)   supported SM clocks: $lo-$hi MHz"
  if ! ls build/libkeb_softmax.so build/libkeb_layernorm.so build/libkeb_moe.so >/dev/null 2>&1; then
    echo "building the keb kernels"; $PY -m scripts.build_kernels
  fi
  if [[ ! -f experiments/keb_integration/build/libours.so ]]; then
    echo "building experiments/keb_integration/build/libours.so (decode and layer kernels, ~4 min)"
    mkdir -p experiments/keb_integration/build
    BLOCK="$PWD/experiments/transformer_layer" sh experiments/keb_integration/build.sh \
      > experiments/keb_integration/build/build.log 2>&1 \
      || { tail -20 experiments/keb_integration/build/build.log; echo "build failed"; exit 1; }
  fi
}

OURS=experiments/keb_integration/run.py
# decode_gqa also has D4_gqa/sms32 etc. (the kernel on 32 SMs), and keb's --variants matches a name on the part
# before the "/", so plain "D4_gqa" would pick those too. The 32-SM variants were never cheapest at 900 MHz.
# [a] and [2] are fnmatch character classes: they match only the all-SM D4_gqa and D6_unroll2.
DECODE_VARIANTS='D4_gq[a],D6_unroll[2],torch_sdpa_fp16'

case "${1:-run}" in
  check)
    preflight
    trap reset_clocks EXIT
    d=$(mktemp -d /tmp/keb_low_clocks_check.XXXXXX)
    quick=(--window 1 --warmup 0.5 --repeats 1 --soak 0)
    $PY -m scripts.run softmax --shapes 16384x4096 --variants S8_fp16_io,torch --sm-clocks 900,210 "${quick[@]}" \
      --out "$d/softmax_check.csv"
    $PY $OURS decode_gqa --shapes 16x16384 --variants "$DECODE_VARIANTS" --sm-clocks 900,210 "${quick[@]}" \
      --out "$d/decode_check.csv"
    $PY $OURS layer_decode --no-graph --variants D6_unroll2 --sm-clocks 210 "${quick[@]}" --out "$d/layer_check.csv"
    $PY -m scripts.low_clocks_report "$d"/*.csv
    echo
    echo "check done (files in $d, not part of the results). Look for 'lock did not hold' or 'memory clock' above."
    ;;

  report)
    $PY -m scripts.low_clocks_report
    ;;

  run)
    if [[ -n "$(git status --porcelain --untracked-files=no)" && -z "${ALLOW_DIRTY:-}" ]]; then
      echo "uncommitted changes: commit them first so the rows record the code that ran (ALLOW_DIRTY=1 to test)"
      exit 1
    fi
    preflight
    trap reset_clocks EXIT
    LOW=$($PY -c "from scripts.run_all import LOW_CLOCKS; print(LOW_CLOCKS)")  # one list, kept in run_all.py
    out=results/$($PY -c "import re; from keb.energy import GpuEnergyMeter; print(re.sub(r'[^A-Za-z0-9]+', '_', GpuEnergyMeter().name))")
    mkdir -p "$out"
    # the memory clocks the board allows (9001 and 405 MHz on the L40S), as evidence for "no memory-clock knob"
    [[ -f $out/supported_clocks.txt ]] || nvidia-smi -i 0 -q -d SUPPORTED_CLOCKS > "$out/supported_clocks.txt"

    $PY -m scripts.run_all ${ALLOW_DIRTY:+--allow-dirty} softmax_clocks_low layernorm_clocks_low moe_clocks_e8_low

    ours() {  # $1 = step name, the rest = options for keb's command line (through experiments/keb_integration/run.py)
      local name=$1; shift
      if [[ -f $out/$name.csv ]]; then echo "skip $name: already done"; return 0; fi
      rm -f "$out/$name.partial.csv"
      echo; echo "######## $name: run.py $*"
      $PY $OURS "$@" --out "$out/$name.partial.csv"
      mv "$out/$name.partial.csv" "$out/$name.csv"
    }
    # window and heat soak as in the earlier keb decode / layer sweeps (experiments/keb_integration/run_keb.sh)
    ours decode_clocks_low decode_gqa --shapes 16x16384 --variants "$DECODE_VARIANTS" \
      --sm-clocks "$LOW" --window 5 --soak 60
    ours layer_decode_clocks_low layer_decode --no-graph --variants D4_gqa,D6_unroll2 \
      --sm-clocks "default,1200,${LOW#default,}" --window 5 --soak 60

    echo; $PY -m scripts.low_clocks_report
    echo; echo "All done. The new csvs are $out/*_clocks*_low.csv and $out/supported_clocks.txt"
    ;;

  *) echo "usage: bash scripts/run_low_clocks.sh [check|run|report]"; exit 2 ;;
esac
