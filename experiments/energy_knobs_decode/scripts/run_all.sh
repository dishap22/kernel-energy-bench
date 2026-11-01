#!/usr/bin/env bash
# Everything in this folder, most actionable first (~1 h total):
#   1. energy knobs (power limit, 900 MHz, memory clock, fused add+LayerNorm)   ~12 min
#   2. SM-count sweep for copy/softmax/layernorm                                ~15 min
#   3. decode attention ladder                                                  ~30 min
cd "$(dirname "$0")/.."
bash scripts/run_knobs.sh 2>&1 | tee knobs.log
bash scripts/run_sm.sh 2>&1 | tee sm.log
bash scripts/run_decode.sh 2>&1 | tee decode.log
tar czf results_all.tgz knobs knobs.log results_sm.csv sm.log results_decode.csv decode.log 2>/dev/null
echo "Done -> results_all.tgz (send this one file)"
