#!/usr/bin/env bash
# everything in this folder, in order, ~1.5-2 h on the L40S. run in tmux from anywhere, after the smoke test:
#   bash experiments/moe_model/run_all.sh
# one log per step in experiments/moe_model/results/. a failed step is reported and the next one runs
# (except the ladder, which needs the dump). clocks are reset by each script on exit.
set -u
cd "$(dirname "$0")/../.."
mkdir -p experiments/moe_model/results
L=experiments/moe_model/results
run() {
  local name=$1; shift
  echo "######## $name  ($(date +%H:%M))"
  if uv run python "$@" 2>&1 | tee "$L/$name.log"; [[ ${PIPESTATUS[0]} -ne 0 ]]; then
    echo "######## $name FAILED, see $L/$name.log"
    return 1
  fi
}
run serve experiments/moe_model/serve_energy.py
run routing experiments/moe_model/routing_share.py
run dump experiments/moe_model/real_logits.py dump && run ladder experiments/moe_model/real_logits.py ladder
sudo -n nvidia-smi -rgc >/dev/null 2>&1 || true
echo "######## all done ($(date +%H:%M)). results: ls $L"
