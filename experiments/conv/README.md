# Convolution: energy vs performance, kernel by kernel

Five CUDA 3×3-convolution kernels (C0 naive direct → C4 Winograd F(2×2, 3×3)), each changing one thing,
measured with the same protocol as the attention and softmax ladders: NVML energy, time, FP64 correctness,
Nsight Compute counters. PyTorch/cuDNN baselines (K0 = `cudnn.benchmark = True`) and, optionally, cuDNN with
each algorithm forced are measured the same way. Follows the Eval plan "2. Convolution": ResNet-50 3×3
layers 56×56×64, 28×28×128, 14×14×256, 7×7×512, batch 32, stride 1, pad 1, FP32 on every rung.

**Status (18 Nov 2026):** first full run on the L40S done on 2 Nov 2026 (all rungs pass the FP64 check on all four layers
and all three inputs). That run had three problems, now fixed, so **re-run before using its energy numbers**:
(1) the GPU sat at its 350 W power cap on nearly every row (throttle_mask 4), so energy just tracked time;
use `LOCK_CLOCK` (below). (2) Each process measured its own idle power (51–103 W), so `energy_net_mJ` was not
comparable across files; the scripts now measure idle once and pass `--idle_W` to every run.
(3) the `CUDNN=1` build failed at link time, so no forced-cuDNN rows; fixed in the Makefile.

## Why convolution
- **It is compute-bound.** Each input value is reused across 9 filter taps and all K output channels.
  At batch 32, every layer does the same 7.4 GFLOP on 15–52 MB of compulsory traffic, i.e. 140–490 FLOP per
  byte. The L40S ridge on FP32 CUDA cores is about 106 FLOP/byte (91.6 TFLOP/s ÷ 864 GB/s).
- **Its optimisation axis is the algorithm**, which no other workload covers. The same convolution can be
  done directly, as a GEMM over an explicit or implicit im2col matrix, or with Winograd. These use
  different numbers of FLOPs and bytes.
- C2, C3 and C4 all use **one SGEMM kernel**. The only thing that changes between them is where the B tile
  comes from (buffer, on-the-fly gather, or Winograd-transformed inputs), so the energy differences belong
  to the algorithm, not to GEMM tuning.

## Quick start
```bash
make                          # build/conv_bench for sm_89 + sm_120 (CUDA >= 12.8)
make ARCHS="89"               # L40S only, faster
make ARCHS="89" CUDNN=1 PY=~/kernel-energy-bench/.venv/bin/python   # + forced cuDNN algorithms (torch's cuDNN)
make emu                      # no GPU needed: every kernel on the CPU vs FP64 (~15 s)
build/conv_bench --list
build/conv_bench --check_only 1                                       # correctness first (all 4 layers)
QUICK=1 PY=~/kernel-energy-bench/.venv/bin/python bash scripts/run_sweep.sh   # ~5 min smoke test
PY=~/kernel-energy-bench/.venv/bin/python bash scripts/run_sweep.sh           # full: ~1 h on an L40S
PY=~/kernel-energy-bench/.venv/bin/python bash scripts/profile_ncu.sh         # counters (separate run, never with energy)
bash scripts/run_clocks.sh                                   # locked-clock sweep (passwordless sudo nvidia-smi)
LOCK_CLOCK=1200 PY=... bash scripts/run_sweep.sh           # whole sweep at a locked SM clock: no power-cap throttling
build/conv_bench --idle_only 1 --settle 10                   # print idle power; pass it to runs with --idle_W <W>
python3 scripts/plot.py results.csv results_torch.csv        # -> plots/
python3 scripts/plot.py results_dist.csv --dist_plot 1       # -> plots/energy_vs_dist.png
```
On the course server the shell is `sh`, so run the scripts with `bash`, and use the kernel-energy-bench
venv's python for anything that needs torch.

## The ladder (one change per step; Kx = step in the Eval plan)
| id | plan | variant | what changes | regime | what it should show |
|---|---|---|---|---|---|
| — | K0 | `torch_cudnn_fp32` | `F.conv2d`, `cudnn.benchmark = True`, TF32 off | compute | reference point (cuDNN picks its own algorithm; `ncu_metrics_torch.csv` shows which kernels) |
| C0 | K1 | naive_direct | thread per output, loops over C×3×3, every read from global | memory (L1/L2, no reuse) | cost with no data reuse at all |
| C1 | K2 | tiled_direct | 8×8 output tile + halo and the filter slice in smem (8 input channels per stage), 8 output channels per thread | **compute** | reuse cuts L2/DRAM traffic. How much energy does it save compared with the time saved? |
| C2 | K3 | im2col_gemm | unfold into a `[9C][N·H·W]` buffer (9× the input), then the tiled SGEMM (64×128×16 tile, 4×8 per thread) | mixed | faster inner loop, many extra bytes. Does it come out ahead on energy? (`--phases 1`: im2col and GEMM rows) |
| C3 | K4 | implicit_gemm | the **same SGEMM**, B tile gathered from x with the im2col index math, no buffer | compute | C2 vs C3 differ only by the buffer, so this isolates the energy cost of that traffic |
| C4 | K5 | winograd | F(2×2,3×3): filter transform, input transform, 16 batched SGEMMs (the same kernel), output transform | mixed | the main question: 2.25× fewer GEMM FLOPs but more data movement. Does energy fall with the FLOPs or with the time? |
| — | extra | `cudnn_*` (CUDNN=1) | cuDNN with each algorithm forced: implicit GEMM, implicit precomp GEMM, GEMM, direct, FFT, FFT tiling, Winograd, Winograd nonfused; FP32 with `CUDNN_FMA_MATH` (no tensor cores) | — | production version of each algorithm, same harness. Algorithms cuDNN refuses for a shape are skipped |
| — | extra | `torch_cudnn_fp32_nhwc` | K0 with channels_last tensors | compute | layout cost: cuDNN's fastest kernels are NHWC |
| — | extra | `torch_unfold_gemm_fp32` | `F.unfold` + matmul | mixed | PyTorch's own im2col + cuBLAS: a production C2 |
| — | extra | `torch_cudnn_tf32` | TF32 tensor cores allowed | compute (tensor) | **changes precision** (tolerance 1e-2), so it is not a ladder point. It shows what the tensor cores would buy |

Block sizes: C0 takes `--blocks` (64/128/256/512, default sweep 128,256). All other rungs use 256 threads.
Plan step K5 is a stretch goal and the workload is complete at K4. C4 is already written and emulator-checked.

## Back-of-envelope (L40S, batch 32, fp32)
| layer | x / y | w | im2col buffer | Winograd tiles T | Winograd V + M | GEMM FLOPs, C4 / direct |
|---|---|---|---|---|---|---|
| 56×56×64 | 25.7 MB each | 0.15 MB | 231 MB | 25 088 | 205 MB | 3.29 G / 7.40 G = 1/2.25 |
| 28×28×128 | 12.8 MB | 0.59 MB | 116 MB | 6 272 | 103 MB | 1/2.25 |
| 14×14×256 | 6.4 MB | 2.4 MB | 58 MB | 1 568 | 51 MB | 1/2.25 |
| 7×7×512 | 3.2 MB | 9.4 MB | 29 MB | 512 | 34 MB | 4.29 G / 7.40 G = 1/1.72 (7×7 pads to 8×8 tiles) |

- **Everything compulsory fits in the 96 MB L2** at batch 32. Back-to-back replays therefore read x and w
  from L2, not DRAM. The extra buffers (im2col, Winograd V/M) at the first two layers do not fit, so the
  DRAM traffic that C2 and C4 add is real. To make the inputs DRAM-resident too, run with `NB=128`.
- C2 at 56×56 writes and re-reads 231 MB, ≈ 0.5 ms of DRAM time alone, while the GEMM itself should take
  ~0.2 ms. Expect C2 to lose to C3 badly on the early layers and to come close on the last one.
- 7×7×512: our SGEMM grid is only 13 × 8 = 104 blocks for 142 SMs (`waves_per_sm` in ncu), so C2/C3 leave SMs
  idle. Idle SMs still draw static power, so this layer shows energy rising when the GPU isn't filled.

## Experiments this enables (what to put in the report)
1. **Reuse (K1 → K2).** C0 → C1: `l2_x`, `l1_B` and `lsu_warp_inst` fall, `fma_active_pct` rises.
   Compare the energy ratio with the time ratio.
2. **The buffer (K3 vs K4).** C2 − C3 energy ≈ cost of 2 × 9 × |x| bytes of extra traffic. Divide by the
   extra `dram_total_B` (ncu) to get pJ per DRAM byte, and compare it with the softmax / LayerNorm fit (~190 pJ/B).
   The `--phases 1` rows split C2 into im2col (memory-bound) and GEMM (compute-bound) energy directly.
3. **Algorithm (K4 → K5).** `winograd_vs_gemm.png`: ratios of executed FLOPs, time and net energy for C4/C3.
   `pJ_per_alg_flop_net` asks whether a Winograd FLOP costs more than a GEMM FLOP, since transforms are mostly
   data movement. `hw_flops_per_useful` (ncu FADD/FMUL/FFMA counts) checks the FLOP accounting on hardware.
   The 7×7 layer shows a smaller FLOP saving (1.72× instead of 2.25×).
4. **Fastest = cheapest?** `pareto_<layer>.png` per layer, including the forced cuDNN algorithms. Does the
   algorithm cuDNN's benchmark picks (fastest) also use the least energy?
5. **Clock sweep** (`run_clocks.sh`): compute-bound rungs should have a high energy-optimal clock. The
   memory-bound phases (im2col, Winograd transforms) should be cheapest at low clocks, as softmax was. With
   `--phases 1` both show up inside one algorithm.
6. **Input data** (`results_dist.csv`, `energy_vs_dist.png`): identical work on `normal`, `relu` (half
   exact zeros, as after a ReLU) and `zeros` inputs. Any energy difference is data-dependent switching
   power, which time-only benchmarks never see. This matters for CNNs, whose activations are mostly post-ReLU.

## The power cap
The L40S power limit is 350 W, which is also its maximum (`nvidia-smi -q -d POWER`: "Max Power Limit"), so it
cannot be raised. At default boost clocks (up to 2520 MHz) the compute-bound rungs draw ≥ 350 W, the GPU lowers
its clock (throttle_mask bit 0x4 = SW power cap), and energy ≈ 350 W × time: energy and time can't differ.
Lock the SM clock below the point where any kernel reaches the cap: `LOCK_CLOCK=1200` (in the Nov 2 clock sweep,
no row throttled at 1200 MHz; at 1500 MHz C2's GEMM still did). Check `throttle_mask` = 0 on every row afterwards.
The idle power is measured after the clock is locked, since a locked clock also raises idle power.

## Measurement protocol
Same as the attention harness (`src/energy.cuh` and `src/common.cuh` are copies). Idle power is measured
once per sweep by the scripts (`--idle_only`) and passed to every run (`--idle_W`), ours and torch's. Each measurement is a 2 s warm-up, then a ~2 s window of back-to-back CUDA-graph batches. There are 5
trials with the variant order shuffled. `energy_net_mJ = energy − idle_W × time`. Slow variants get smaller
graph batches (≈ 20 ms each). SM clock, memory clock, temperature and throttle mask are logged per row.
`flops` are the *useful* FLOPs of a direct convolution (`2·N·K·H·W·C·9`), the same for every variant, so
`pJ_per_flop_net` compares algorithms. `alg_flops` are the FLOPs the algorithm actually executes
(Winograd: GEMM + transforms), and `pJ_per_alg_flop_net` uses them.
**Phase rows** (`--phases 1`, `phase` ≠ `all`) time one kernel of C2 or C4 alone, replayed back to back.
Before each one, a whole call is run so its inputs in the workspace are valid. These rows keep the
whole-call `flops`, so their `pJ_per_flop_net` values add up to the whole call's.
**Correctness:** FP64 convolution of the same fp32 inputs, for images 0 and N−1, every output channel and
pixel, so padded borders and partial tiles are always checked. x ~ N(0,1) and w ~ N(0,1)/√(9C), so y ~ N(0,1).
Pass = every element within `tol + tol·|ref|`. `tol` = 1e-4 for the direct and GEMM rungs; **1e-3 for Winograd
and FFT** (ours and cuDNN's), because their transforms amplify rounding (plan: "give K5 a looser tolerance
and state it"). K0 also gets 1e-3, because cuDNN may pick Winograd/FFT. TF32 gets 1e-2.

## Output: results.csv columns
`gpu, sm, l2_kb, energy_method, dist, variant_id, variant, phase, block, N, C, H, W, K, elem_bytes, flops,
alg_flops, bytes_min (x, w read + y written once), bytes_ws (im2col buffer / Winograd U+V+M / cuDNN workspace),
kernels, trials, launches_per_window, graph, time_us(+std), energy_mJ(+std) per call, energy_net_mJ, power_W,
idle_W, sm_mhz, temp_c, tflops, alg_tflops, gflop_per_J, pJ_per_flop_net, pJ_per_alg_flop_net, max_abs_err,
mean_abs_err, max_rel_err, tol, pass, nan_found, mem_mhz, throttle_mask, plan_step`. `results_torch.csv` has the
same columns (variant_id = −1, `alg_flops` = useful FLOPs because cuDNN's algorithm isn't known there).

`ncu_metrics.csv` (from `profile_ncu.sh`, one row per call, summed over its kernels) has the attention set:
DRAM/L2 bytes, `dram_x`/`l2_x`, `flop_per_dram_byte`, smem wavefronts and bank conflicts, warp/thread
instructions, FFMA and XU counts, tensor-pipe %, SM/DRAM throughput %, warps active, registers, time.
**Added for convolution:**
- `l1_B`, `l1_hit_pct`: C0 lives in L1/L2, so DRAM alone hides its traffic.
- FADD and FMUL counts, giving `flops_ncu` (FP32 FLOPs executed) and `hw_flops_per_useful`. This is about 1
  for the direct and GEMM rungs and below 1 for Winograd.
- `lsu_warp_inst`: load/store instructions, which reuse removes.
- `fma_active_pct`: FP32 pipe use, the compute-bound signal on CUDA cores.
- `waves_per_sm` and `smem_per_block`: grid fill, which matters for the 7×7 layer.
- Stall reasons (long scoreboard = memory, barrier, MIO throttle = smem, math pipe), time-weighted.
- `n_kernels` and `kernel_names`: which kernels cuDNN ran for each forced algorithm, and for K0, which one
  `cudnn.benchmark` picked.

`ncu_kernels.csv` has the same counters **per kernel**: im2col vs GEMM, Winograd's four kernels, cuDNN's
internal kernels, with each kernel's `time_share`. `ncu_*_torch.csv` hold the same data for the torch baselines.
ncu runs with `--cache-control none --clock-control none` (as `scripts/profile.py` at the repo root), so byte
counts are warm-L2 like the energy runs. Use `CACHE=all TAG=_cold` for cold-cache counts.

## Files
| file | what |
|---|---|
| `src/kernels.cu` | the 5 rungs, the shared SGEMM, the optional cuDNN wrapper, dispatch (`launch_conv`) |
| `src/main.cu` | harness: correctness, energy/time, phase rows, ncu profile mode (marker kernels), CSV |
| `src/emu.cuh` | GPU build: CUDA headers. `-DEMU`: CPU stand-in for CUDA (threads, barriers, shuffles). A trimmed copy of attention's, without the fp16/mma/WMMA parts |
| `emu/test_emu.cpp` | runs every rung on the CPU vs FP64 (`make emu`) |
| `scripts/bench_torch.py` | K0 cuDNN + NHWC / unfold+GEMM / TF32 baselines, same protocol, NVML via ctypes; `--profile 1` for ncu |
| `scripts/run_sweep.sh`, `run_clocks.sh`, `profile_ncu.sh`, `merge_ncu.py`, `plot.py` | as named |

## Caveats
- **Not run on a GPU yet.** The CPU emulator checks indexing, padding, tiling, the Winograd transforms and
  barrier placement. It cannot catch timing races or say anything about speed. The SGEMM is a plain
  (not double-buffered) 64×128 tile. Expect roughly 30–50% of FP32 peak, well below cuDNN, and that is fine:
  the ladder compares algorithms through one kernel.
- Our Winograd is non-fused (U, V, M go through global memory), like cuDNN's `WINOGRAD_NONFUSED`. A fused
  version would cut most of its traffic and would be the natural K5 follow-up.
- The filter transform runs on every call (the weights are an input). It is ≤ 17 MB of output and shows up
  as its own phase row, so it can be left out of the comparison if you treat weights as pre-transformed
  (the usual inference setting).
- `CUDNN=1` uses the legacy `cudnnConvolutionForward` API, which still exists in cuDNN 9. If the graph
  capture of a cuDNN algorithm fails, that variant falls back to plain launches (`graph` = 0 in its row).
- The kernels are not plugged into kernel-energy-bench (that would need a new workload there). Both use the
  same NVML counter, but keep comparisons within one harness.
- Never measure energy under ncu (kernel replay).
