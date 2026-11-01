# Attention prefill: energy vs performance, kernel by kernel

Ten CUDA attention-prefill kernels (A0 naive unfused → A9 FlashAttention-2 style on tensor cores),
each changing one thing, measured with the same protocol as the softmax ladder: NVML energy, time,
FP64 correctness, Nsight Compute counters. PyTorch baselines (eager naive = plan step K0, SDPA math /
memory-efficient / flash / cuDNN) are measured the same way. Follows the Eval plan "1. Attention prefill":
fp16 in/out with fp32 accumulate on every rung, B = 1–8, H = 32, S = 512–8k, D = 64/128, optional causal.

**Status (29 Oct 2026): not yet run on a GPU.** Compiles with CUDA 13 for sm_89 (L40S) and sm_120
(RTX PRO 5000) with no errors; every kernel was **executed on a CPU emulator** (`make emu`) and matches an
FP64 reference: 66/66 configs (D = 64/128, normal and peaked inputs, full and causal).
`bench_torch.py` was run on CPU torch with the GPU calls stubbed (checks and CSV only). Run
`--check_only 1` on the GPU first anyway.

## Why attention prefill
- **It changes regime along its own ladder.** Unfused attention writes the S×S score matrix to DRAM and
  is memory-bound, like softmax and LayerNorm. Fused attention reads Q, K, V once and does
  ~4·S²·D FLOPs per head on ~8·S·D bytes, i.e. **~S/2 FLOP per byte**. The L40S ridge point is
  ~210 FLOP/byte on fp16 tensor cores (~181 TFLOP/s ÷ 864 GB/s) and ~105 on fp32 CUDA cores,
  so fused prefill is compute-bound from S ≈ 512 up. Same output, different regime.
- **It reuses the softmax work.** FlashAttention is online softmax (S1, and the (max, norm) pair
  reduction of S2/S3) wrapped around two matmuls; A2's softmax pass is your S3/S8.
- What is *not* compute-bound: decode (one query vs a KV cache: memory-bound), and the unfused rungs.
  GQA/MQA prefill stays compute-bound with fewer K/V bytes (a possible later extension).

## Quick start
```bash
make                          # build/attention_bench for sm_89 + sm_120 (CUDA >= 12.8); ~4 min
make ARCHS="89"               # L40S only, faster
make emu                      # no GPU needed: every kernel on the CPU vs FP64 (~2 min)
build/attention_bench --list
build/attention_bench --check_only 1 --Ns 1024,4096                  # correctness first
build/attention_bench --check_only 1 --Ns 1024,4096 --causal 1
QUICK=1 PY=~/kernel-energy-bench/.venv/bin/python bash scripts/run_sweep.sh   # ~10 min smoke test
PY=~/kernel-energy-bench/.venv/bin/python bash scripts/run_sweep.sh           # full: ~2.5 h on an L40S
bash scripts/profile_ncu.sh                                  # counters (separate run, never with energy)
bash scripts/run_clocks.sh                                   # locked-clock sweep (passwordless sudo nvidia-smi)
python3 scripts/plot.py results.csv results_torch.csv        # -> plots/   (--causal 1 -> plots_causal/)
```
Full sweep too long for one slot? `CAUSALS=0` first, `CAUSALS=1` next slot (both append to the same CSVs).
On the course server the shell is `sh`: run scripts with `bash`, and use the kernel-energy-bench venv's
python for anything that needs torch.

## The ladder (one change per step; Kx = step in the Eval plan)
| id | plan | variant | what changes | regime | what it should show |
|---|---|---|---|---|---|
| — | K0 | `torch_naive_fp16` | eager `Q@Kᵀ → softmax → @V`, S×S in memory | memory | reference point |
| A0 | K1 | naive_unfused | our 3 kernels: thread per S element, thread per row 3-pass softmax (= S0), thread per O element | memory | cost of writing and re-reading S×S; nJ/byte comparable with softmax |
| A1 | | tiled_gemm | both matmuls smem-tiled, 4×4 register blocking | memory | same S bytes, far fewer instructions: compute efficiency at constant traffic |
| A2 | | unfused_best | softmax pass becomes block/row warp-shuffle online softmax (your S3 on fp16 = S8) | memory | best possible unfused (≈ `torch_math_fp16`); the softmax pass is pure bandwidth |
| A3 | K2 | fused_row | one kernel, thread per query row, K/V straight from global, online softmax per key | L2-bound | S×S round trip gone (~60× fewer DRAM bytes at S=4k) but K/V re-read through L2 by every row. Does energy fall as much as the bytes saved? |
| A4 | K3 | fused_tiled | FlashAttention-1: 32-key K/V tiles in smem, reused by all 64/128 queries of the block, one rescale per tile | **compute (CUDA cores)** | data reuse moves it to compute-bound: the regime change |
| A5 | K4 | wmma | tensor cores via WMMA for QKᵀ and PV; S, P and the O rescale staged in smem | **compute (tensor)** | energy per FLOP, tensor cores vs CUDA cores, same algorithm |
| A6 | | mma_regs | FlashAttention-2 dataflow: `mma.sync m16n8k16`, Q/S/P/O in registers, quad-shuffle softmax, P repacked in registers, V via `ldmatrix.trans` | compute | smem traffic and instructions drop again (the reference repo's 10× step) |
| A7 | | cp_async | A6 + double-buffered `cp.async` prefetch of the next K/V tile | compute | time down, power up: does energy follow time? |
| A8 | | exp2 | A7 + `scale·log2e` folded into one FFMA, `ex2.approx` instead of accurate `expf` | compute | fewer XU (SFU) instructions; same idea as S7, now in a compute-bound kernel |
| A9 | | exp2_sync | A6 + the A8 exp2 trick, without cp.async | compute | added after ncu on L40S: cp.async (A7/A8) raised L2 traffic 1.5x and cut tensor-pipe use 66%→60%, so this tests exp2 alone on the faster A6 base |
| — | K5 | `--causal 1` | any rung: tiles above the diagonal skipped (elements, in the untiled rungs) | same | ~half the work: does energy halve, or does fixed power keep it higher? |
| — | baseline | `torch_flash_fp16` | PyTorch SDPA flash backend | compute | the target for A6–A8 |

Also measured: `torch_math_fp16`, `torch_mem_eff_fp16`, `torch_cudnn_fp16` (if the torch build has them).
Block sizes: A3/A4 take `--blocks` (A3: 64/128/256, A4: 64/128 query rows per block); the others are fixed
(A0–A2: 256, A5–A8: 128 = 4 warps × 16 query rows). A5 needs sm_70+, A6–A8 sm_80+. D=128 for A5 and
A7/A8 uses >48 KB dynamic smem (opted in automatically). A0–A2 are skipped when their fp16 score matrix
exceeds `--ws_max_gb` (20 GB; S=8k at B=4, H=32 needs 17 GB, fine on a 48 GB card).

## Back-of-envelope for B=4, H=32, S=4096, D=64 (full attention)
- 550 GFLOP per call. Q+K+V+O = 268 MB in fp16 (the fused floor). S×S = 4.3 GB in fp16.
- A2 moves ≈ 4 × 4.3 = 17 GB (write S; read S and write P; read P), A0 ≈ 26 GB. That is ≈ 32 FLOP/byte:
  far below the ridge, so memory-bound. ≥ 20 ms on the L40S from bandwidth alone, and at ~190 pJ per DRAM
  byte (your softmax fit) ≈ 3 J of DRAM energy per call.
- Fused rungs: ≈ 2000 FLOP/byte. At S = 512 it is ≈ 256 FLOP/byte, just above the tensor-core ridge, so
  expect the short-S points to sit near the knee.

## Experiments this enables (what to put in the report)
1. **Fusion = bytes (K1 → K2).** A2 vs A3 (and torch naive vs flash): DRAM bytes from ncu vs energy.
   Does the softmax energy model (W·t + pJ/DRAM byte + pJ/L2 byte + pJ/instruction), fitted on softmax
   and LayerNorm only, predict attention's energy? A strong out-of-sample test.
2. **The regime change (K2 → K3).** A3 → A4: `sm_pct` up, `dram_bw_pct` down, `flop_per_dram_byte`
   (ncu) crosses the ridge.
3. **Tensor cores = instructions (K3 → K4 → A6).** Same bytes, far fewer instructions: pJ per FLOP and
   pJ per warp instruction.
4. **Fastest = cheapest?** In softmax the GPU sat at its power cap, so energy ≈ cap × time. Compute-bound
   rungs draw different power (tensor cores, cp.async): `pareto_N4096.png`.
5. **Clock sweep** (`run_clocks.sh`): softmax/LayerNorm (memory-bound) were cheapest at low clocks with
   flat time. Compute-bound A4–A8 and torch flash should slow down roughly in proportion, so their
   energy-optimal clock should be higher. Also a test of the clock predictor on compute-bound kernels.
6. **Causal (K5).** Same rungs with `--causal 1`: energy ratio causal/full vs the FLOP ratio (~0.5).

## Measurement protocol
Same as the softmax harness (`src/energy.cuh` is a copy): idle power first; per measurement a 2 s
warm-up then a ~2 s window of back-to-back CUDA-graph batches; 5 trials with variant order shuffled;
`energy_net_mJ = energy − idle_W × time`. Slow variants get smaller graph batches (≈ 20 ms each).
SM clock, memory clock, temperature and throttle mask are logged per row. FLOPs are *useful* FLOPs
(causal counts only keys j ≤ i), so pJ/FLOP is comparable between full and causal.
**Correctness:** FP64 attention of the fp32 values before fp16 rounding (input quantisation counts as
error, as in S8), on 64 sampled query rows of the first and last head; pass = every element within
`1e-2 + 1e-2·|ref|` (the reference repo's fp16 tolerance). `--dist peaked` multiplies Q by 4 (sharper
softmax, more online rescales). Expect the unfused rungs to show ~2× the error of the fused ones: they
round S and P to fp16 in memory, as torch's eager fp16 path does.

## Output: results.csv columns
`gpu, sm, l2_kb, energy_method, dist, variant_id, variant, block, B, H, N (= S), D, elem_bytes, flops,
bytes_min (Q,K,V read + O write once), bytes_S (ideal fp16 score-matrix traffic, unfused only), kernels,
trials, launches_per_window, graph, time_us(+std), energy_mJ(+std) per call, energy_net_mJ, power_W,
idle_W, sm_mhz, temp_c, tflops, gflop_per_J, pJ_per_flop_net, max_abs_err, mean_abs_err, max_rel_err,
pass, nan_found, mem_mhz, throttle_mask, causal, plan_step`. `results_torch.csv` has the same columns
(variant_id = −1). `ncu_metrics.csv` (from `profile_ncu.sh`), per call summed over its kernels:
DRAM/L2 bytes, `dram_x`/`l2_x` (multiples of bytes_min), `flop_per_dram_byte`, smem wavefronts and bank
conflicts, warp/thread instructions, FFMA and XU counts, tensor-pipe %, SM/DRAM throughput %,
registers, time.

## Files
| file | what |
|---|---|
| `src/kernels.cu` | the 9 rungs + dispatch (`launch_attention`) |
| `src/main.cu` | harness: correctness, energy/time, ncu profile mode, CSV |
| `src/emu.cuh` | GPU build: CUDA headers. `-DEMU`: CPU stand-in for CUDA (threads, barriers, shuffles, mma.sync, ldmatrix, wmma) |
| `emu/test_emu.cpp` | runs every rung on the CPU vs FP64 (`make emu`) |
| `scripts/bench_torch.py` | K0 eager naive + SDPA baselines, same protocol, NVML via ctypes |
| `scripts/run_sweep.sh`, `run_clocks.sh`, `profile_ncu.sh`, `merge_ncu.py`, `plot.py` | as named |

## Caveats
- **Not run on a GPU yet.** The CPU emulator checks indexing, fragment layouts, masking and barrier
  placement, and it catches layout bugs (tested by planting two). It cannot catch timing races (e.g. a
  missing `__syncwarp`, or `cp.async` waits: copies are synchronous in the emulator) or anything about speed.
- **D=128 spills** in A3/A4 (one thread holds q[128] and o[128]: 255 registers + ~140–840 B spill).
  A real cost of the thread-per-row design; say so if you show D=128. At D=64 nothing spills; A4 uses
  ~230 registers (low occupancy, by design of that rung).
- A0 at S=8k takes ~1 s per call; fine (graph batch of 1), but drop 8192 from `NS` if a slot is short.
- The kernels are not plugged into kernel-energy-bench (that would need a new 3-input workload in that
  repo, which we are not changing). Both use the same NVML counter, but keep comparisons within one harness.
- Never measure energy under ncu (kernel replay).
