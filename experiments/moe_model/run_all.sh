#!/usr/bin/env bash
# everything in this folder, in order, for each model. ~1.5-2 h per model on the L40S (OLMoE: plus a 14 GB
# download). run in tmux from anywhere, after the smoke test:
#   bash experiments/moe_model/run_all.sh                                          # Granite 1B-A400M
#   MODELS="ibm-granite/granite-3.0-1b-a400m-base allenai/OLMoE-1B-7B-0924" bash experiments/moe_model/run_all.sh
# one log per step and model in experiments/moe_model/results/. a failed step is reported and the next one
# runs (except the ladder, which needs the dump). clocks are reset by each script on exit.
set -u
cd "$(dirname "$0")/../.."
MODELS=${MODELS:-ibm-granite/granite-3.0-1b-a400m-base}
L=experiments/moe_model/results
mkdir -p "$L"
run() {
  local name=$1; shift
  echo "######## $name  ($(date +%H:%M))"
  if uv run python "$@" 2>&1 | tee "$L/$name.log"; [[ ${PIPESTATUS[0]} -ne 0 ]]; then
    echo "######## $name FAILED, see $L/$name.log"
    return 1
  fi
}
for m in $MODELS; do
  s=${m##*/}  # short name for the logs
  run "serve_$s" experiments/moe_model/serve_energy.py --model "$m"
  run "routing_$s" experiments/moe_model/routing_share.py --model "$m"
  run "dump_$s" experiments/moe_model/real_logits.py dump --model "$m" &&
    run "ladder_$s" experiments/moe_model/real_logits.py ladder --model "$m"
done
sudo -n nvidia-smi -rgc >/dev/null 2>&1 || true
echo "######## all done ($(date +%H:%M)). results: ls $L"
