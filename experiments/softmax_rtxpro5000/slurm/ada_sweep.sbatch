#!/bin/bash
# Full softmax pipeline on one Ada GPU (1080 Ti -> sm_61, 2080 Ti -> sm_75, auto-detected).
#   cd softmax_energy && mkdir -p logs
#   sbatch slurm/ada_sweep.sbatch                          # whichever GPU you get (see 'nvidia-smi -L' in the log)
#   sbatch --nodelist=gnode43 slurm/ada_sweep.sbatch       # pin a specific node (pends if busy)
# Account: 'research' (course project). Keep the 1 GPU : 10 CPU ratio the guide asks for.
#SBATCH -A research
#SBATCH -p long
#SBATCH -c 10
#SBATCH --gres=gpu:1
#SBATCH --mem-per-cpu=2G
#SBATCH --time=04:00:00
#SBATCH -o logs/ada_%j.out

module load u18/cuda/11.6
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

echo "node: $(hostname)  job: $SLURM_JOB_ID"
nvidia-smi -L
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$GPU" in
  *1080*) ARCH=61 ;;
  *2080*) ARCH=75 ;;
  *) echo "unexpected GPU '$GPU' - edit this script"; exit 1 ;;
esac
echo "GPU: $GPU -> sm_$ARCH"

make ARCHS="$ARCH" BUILD="build_$ARCH" || exit 1
export BIN="build_$ARCH/softmax_bench"
OUT="results_${ARCH}.csv"

nvidia-smi --query-gpu=name,clocks.sm,clocks.mem,power.limit,temperature.gpu --format=csv

echo "### correctness (normal + wide)"
$BIN --check_only 1 --target_mb 32 --Ns 1024,32768 --blocks 256 --out "check_normal_${ARCH}.csv"
$BIN --check_only 1 --target_mb 32 --Ns 1024 --blocks 256 --dist wide --out "check_wide_${ARCH}.csv"

echo "### sensor validation"
VAL_OUT="validate_${ARCH}.csv" ./scripts/run_validate.sh

echo "### main sweep (resumable; 1 block size)"
BUDGET_MIN=150 OUT="$OUT" ./scripts/run_budget.sh

echo "### block-size sweep on the block-based kernels"
BLOCKS=128,512 VARIANTS=S2_block_smem,S3_block_shfl,S4_block_vec4,S5_warp_per_row \
  BUDGET_MIN=50 OUT="$OUT" ./scripts/run_budget.sh

echo "### Nsight Compute (may fail with ERR_NVGPUCTRPERM if counters are restricted)"
for r in dram l2; do TAG="_$ARCH" ./scripts/profile_ncu.sh "$r" || echo "profiling $r failed (see above)"; done

echo "done: $OUT validate_${ARCH}.csv ncu_metrics_*_${ARCH}.csv"
