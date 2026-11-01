# Softmax: energy vs performance, kernel by kernel

Nine CUDA softmax kernels (S0 naive -> S8 fp16 I/O), each changing one thing, with energy (NVML), time,
DRAM traffic (Nsight Compute) and FP64 error measured for every step, across row lengths and
DRAM-bound vs L2-resident workloads. Part of the team03 CS3406 project (softmax part).

## Key results so far (RTX PRO 5000 Blackwell, see `results/pro5000/`)
- The GPU runs at its ~300 W power cap for almost every optimised kernel, so energy ~= 300 W x time:
  the fastest correct kernel is also the lowest-energy one (7/10 configs; the other 3 within noise).
- Optimised kernels use ~6x less energy than the naive baseline; measured DRAM traffic matches the
  pass count (naive 2.0x, online 1.5x, block kernels ~1.0x the minimum until rows overflow L2 at N=32768).
- DRAM-bound energy is explained by bytes + time (R^2 0.92); L2-resident energy also needs instruction count.
- Accurate `expf` executes 2.6x more instructions on large-magnitude inputs (+25% energy); fast-math does not.
- fp16 storage uses 41-69% of the fp32 energy but reaches 1e-2 error, and fails at long rows.


Kernel ladder S0-S8, FP64 correctness, NVML energy, Nsight Compute profiling, DRAM-bound vs L2-resident sweeps.

## Quick start
```bash
make                          # sm_61 (1080 Ti) + sm_75 (2080 Ti). Needs CUDA toolkit + NVML header (ships with it)
make ARCHS="120"              # RTX PRO 5000 / RTX 50xx (CUDA >= 12.8)
build/softmax_bench --list    # variants
QUICK=1 ./scripts/run_sweep.sh   # ~10 min smoke test
./scripts/run_sweep.sh           # full sweep -> results.csv, check_normal.csv, check_wide.csv
./scripts/profile_ncu.sh dram && ./scripts/profile_ncu.sh l2    # traffic / L2 hit / throughput (run separately!)
python3 scripts/plot.py results.csv                               # -> plots/
python3 scripts/model_fit.py results.csv ncu_metrics_dram.csv ncu_metrics_l2.csv   # energy ~ bytes + time
```
Ada (IIIT SLURM cluster): see the Ada section below. Other arch: `make ARCHS="86"` etc.

## The ladder (one change per step)
| id | variant | what changes | notes |
|---|---|---|---|
| S0 | naive | thread/row, 3 passes | 4N traffic (3 reads + 1 write) |
| S1 | online | fused max+norm, 2 passes | 3N traffic |
| S2 | block_smem | block/row, coalesced strided loads, smem tree reduction of **(max,norm) pairs** | pair reduction is what keeps online softmax correct across threads |
| S3 | block_shfl | warp `__shfl_xor_sync` all-reduce, one smem hop | no per-step `__syncthreads` |
| S4 | block_vec4 | S3 + `float4` loads/stores | needs N % 4 == 0 |
| S5 | warp_per_row | one warp per row, no smem/sync | meant for short rows (small N) |
| S6 | smem_cache | S3 + row cached in smem -> single global read | 2N traffic (the floor); N <= ~12000 |
| S7 | fastmath | S3 + `__expf` + reciprocal multiply | approximate; error reported |
| S8 | fp16_io | fp16 storage, fp32 accumulate, `__expf`, half2 | needs N % 2 == 0; error includes input quantisation |

Traffic floor = 2 x M x N x sizeof(elem) (read once, write once). Report measured DRAM bytes as a multiple of it.

## Measurement protocol (what the harness does)
- **Energy**: NVML total-energy counter if the GPU has it (Volta+, so the 2080 Ti); otherwise integrates NVML power samples (5 ms) - the Pascal 1080 Ti has no counter. Method is recorded in the CSV (`energy_method`).
- Each measurement = warm-up, then back-to-back launches filling `--window` seconds (default 2 s), so many launches are averaged per energy reading. Launches are batched in CUDA graphs (`--graph 1`) to remove launch overhead for tiny kernels.
- `--trials` repeated windows per variant, **variant order shuffled each trial**, `--cooldown` between windows, mean and std reported.
- **Idle power** measured at start; `energy_net_mJ = energy - idle_W x time`. Use net energy for the "energy ~ traffic + time" model, otherwise energy ~ time falls out trivially.
- SM clock and temperature logged per window (`sm_mhz`, `temp_c`). Lock clocks yourself if you can (`sudo nvidia-smi -lgc <mhz>`), else check these columns before trusting small differences.
- **Workload sizing**: `--regime dram` = `--target_mb` (128 MB) input, far above L2. `--regime l2` = input is `--l2_frac` x L2 (in+out = half of L2), so repeated launches hit L2. NB: at large N the L2 regime has very few rows (M small) -> low parallelism; that is inherent.
- **Correctness**: every (variant, block) vs FP64 softmax of the original FP32 input: max/mean abs error, max rel error (elements >= 1e-3/N only), max |row sum - 1|, NaN/Inf flag. `--dist wide` (N(0,1) x 30) stresses the max-subtraction.

## Extensions added in v2
| what | how |
|---|---|
| **Sensor validation** (counter vs sampled power, window-length invariance) | `./scripts/run_validate.sh` -> `validate.csv`. On Turing both methods run side by side (want ratio ~ 1.00, flat vs window). On Pascal it checks window invariance of the sampled method. Run this FIRST and quote it in the report. |
| **Data-dependence sweep** | `--dist normal\|wide\|zeros\|const\|sorted_asc\|sorted_desc`; `./scripts/run_dist_sweep.sh`. `sorted_asc` makes every element a new running max (worst case for the online-softmax rescale branch); `sorted_desc` never rescales. |
| **3-term energy model** | `scripts/model_fit.py` now fits `E ~ bytes + time + instructions` when the ncu CSV has `inst_executed` (it does). Prints pJ/byte, effective static W, pJ per warp-instruction, and per-variant residuals. |
| **Winner map** | `python3 scripts/winner_map.py results.csv --max_rel 1e-5` -> where fastest != most energy-efficient (+ EDP winner, penalties). Use `--max_rel` to compare only variants with the same accuracy class: S8 (fp16 I/O) halves the bytes and wins trivially otherwise. |

## Ada cluster (1080 Ti = sm_61, 2080 Ti = sm_75)
```bash
scp softmax_energy.zip <user>@ada-gw1.iiit.ac.in:      # campus LAN or IIIT VPN
ssh <user>@ada-gw1.iiit.ac.in
unzip -q softmax_energy.zip && cd softmax_energy && mkdir -p logs
sbatch slurm/ada_sweep.sbatch                           # whichever GPU you get; auto-detects arch
sbatch --nodelist=gnode43 slurm/ada_sweep.sbatch        # pin a 2080 Ti node (gnodes 43-92); gnodes 01-40 are 1080 Ti
```
Each job writes `results_<arch>.csv`, `validate_<arch>.csv`, `check_*_<arch>.csv`, `ncu_metrics_*_<arch>.csv`, `logs/ada_<jobid>.out`. Interactive debugging: `srun --pty -p short -A research --gres=gpu:1 -c 10 --mem-per-cpu=2G bash -l` then `module load u18/cuda/11.6`.

## Time-limited server slots
`BUDGET_MIN=95 OUT=results_<gpu>.csv ./scripts/run_budget.sh 2>&1 | tee -a logs/sweep.log` runs one (N, regime) chunk at a time, appends each finished chunk to the CSV, skips chunks already there, and stops starting chunks when the budget can't fit another. Re-run the same command next slot to resume. Keep one CSV per GPU.

## Laptop / noisy-machine notes (from the first RTX 5080 Laptop validation run)
- NVML power-sample integration read **low for short windows right after a load change** (sampled/counter ratio ~0.6 at 0.25 s rising to ~0.96 at 4 s), while it matched the counter (~1.00) when the GPU was already at steady power. Hence `--warmup` (default 2 s): the GPU runs the same kernel for 2 s before each window so the lagging sensor settles. **Always** validate the sampled method on the GPU you rely on it for (Pascal has no counter: check that energy per launch is flat vs window length).
- The hardware counter moves in coarse steps (~5-6 J seen), so use windows >= 2 s and >= 5 trials.
- `sm_mhz`, `mem_mhz`, `temp_c` and `throttle_mask` (OR over trials; 0x4 SW power cap, 0x8 HW slowdown, 0x20 SW thermal, 0x40 HW thermal, 0x80 power brake) are logged in results.csv and validate.csv. If a row has a non-zero throttle mask or clocks differ between variants, don't compare it.
- Watch it live in a second terminal: `nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv -l 1 > gpu_log.csv`

## Output: results.csv columns
`gpu, sm, l2_kb, energy_method, regime, dist, variant_id, variant, block, M, N, elem_bytes, bytes_floor, trials, launches_per_window, graph, time_us(+std), energy_mJ(+std) [per launch], energy_net_mJ, power_W, idle_W, sm_mhz, temp_c, eff_bw_GBps, nJ_per_byte, max_abs_err, mean_abs_err, max_rel_err, max_sum_dev, nan_found`

## Gotchas / honest caveats
- Course server: no `unzip` (use `python3 -m zipfile -e x.zip .` then `chmod +x scripts/*`), no pandas (analyse on your laptop), and an SSH drop may NOT kill your job: check `pgrep -af softmax_bench` before restarting.
- Recompute net energy with one cold idle value: `python3 scripts/fix_net.py results_*.csv`.
- **Never measure energy under ncu** (kernel replay). `profile_ncu.sh` is separate and uses `--profile 1` (no timing/energy).
- NVML power on Pascal updates slowly (~10-100 Hz): don't shorten `--window` below ~2 s there.
- Small differences (e.g. S2 vs S3 energy) can be inside the noise. Look at the std columns / error bars in the Pareto plot before claiming an effect.
- DRAM byte counter names differ by GPU. `profile_ncu.sh` defaults to the Blackwell names (`dram__bytes_op_read/write.sum`); on Turing/Pascal run it with `DRAM_METRICS=dram__bytes_read.sum,dram__bytes_write.sum`. `merge_ncu.py` accepts either.
- Build was syntax-checked with clang CUDA for sm_61/sm_75 and the device code assembled with ptxas, but **not executed on a GPU** by the author of this package; run `--check_only 1` first and eyeball the error table.
- `make` links NVML via the toolkit stub; run on a node with the real driver. No NVML? `make NVML=0` (time-only).
