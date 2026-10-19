# Softmax baseline on the NVIDIA L40S

Energy and time of every softmax variant (PyTorch baselines plus the CUDA
ladder S0–S8 in `csrc/softmax`) at default GPU settings.

**Data:** [`softmax_20261016-062140.csv`](softmax_20261016-062140.csv) (full run).
[`softmax_20261016-054045.csv`](softmax_20261016-054045.csv) is an earlier quick
trial (1 repeat, 2 s windows) and isn't used below.

## Summary

1. **At default settings, the fastest variant is also the most energy-efficient, at every shape.**
   This holds both overall (`torch_fp16`) and among fp32 variants (`torch`, or `S7_fastmath` at N = 4096).
2. **Energy tracks bytes moved.** Every variant running near full DRAM bandwidth costs
   **~0.43–0.46 nJ per byte** (read + write), whatever the row length or precision.
   So **fp16 uses 48–52% of the fp32 energy**, in line with moving half the bytes.
3. **Even memory-bound softmax hits the 350 W power cap.** 45% of measurements
   were capped. The GPU then cuts the SM clock (to ~1400–2400 MHz), but the
   capped variants run as fast as uncapped ones: the extra clock wasn't buying speed.
   The exception is `S8_fp16_io` at N = 1024, which slowed down when capped (mean SM clock 1366 MHz).
4. **Low power doesn't save energy if a kernel is slow.** S0 and S1 (one thread per row)
   draw 200–300 W instead of ~350 W but take 5–24× longer, so they use 4–14× more energy.
5. **On long rows (N ≥ 16384), the block-per-row kernels S2–S4 fall to ~545–618 GB/s**
   (vs ~775 for `torch`) and use 18–32% more energy. A likely cause is each row being
   read from DRAM twice once the rows in flight no longer fit in L2; to be confirmed with
   ncu DRAM-byte counters.

The only hint of speed and energy disagreeing: `S7_fastmath` is ~2% slower than
`S2_block_smem` on long rows but ~1–2% cheaper, which is about the size of the run-to-run spread.

## Setup

| | |
|---|---|
| GPU | NVIDIA L40S (Ada, sm_89), 96 MB L2, ~864 GB/s peak DRAM bandwidth (spec) |
| Settings | Default: power limit 350 W (unchanged throughout), max SM clock 2520 MHz, memory clock 9001 MHz |
| Software | Driver 610.57.04, PyTorch 2.13.0 (CUDA 13.0), kernels built with nvcc 13.1 |
| Code | Commit `6d1645c` (rows say `6d1645c-dirty` only because the results CSV itself was untracked; fixed since) |
| Shapes | 65536×1024, 16384×4096, 4096×16384, 2048×32768: each 64 Mi elements (256 MB in fp32), far above L2, so every call reads from DRAM |
| Kernels | Block size 256 for all CUDA variants |
| Protocol | Correctness check against FP64 first; heat-soak until temperature levels off; then per variant a 2 s warm-up and a 10 s measurement window, 3 repeats with the variants in a fresh random order each round |
| Command | `uv run python -m scripts.run_softmax` (defaults) |

Measurement windows started at 66–76 °C (median 74 °C). All 126 measurements
are valid (0 failed). `S6_smem_cache` was skipped at N = 16384 and 32768, where
a row no longer fits in its shared-memory buffer.

## Measurement checks

These ran on the same server before the full run.

| Check | Result |
|---|---|
| Energy counter update rate | ~100 ms, so each 10 s window has an error of about 1% at most |
| Energy linear in number of calls (`try_measure`, torch 8192×8192) | n vs 2n calls: ratio **2.045**. Time per call identical (707.3 µs); energy per call rose 2.2% as the GPU warmed from 36 to 49 °C (more leakage when hot). This is why the full run heat-soaks first. |
| Background sampler overhead (`check_sampler_overhead`) | Long kernel: time +0.02%, energy −0.36%. Short (3.8 µs) kernel: time +0.00%, energy +1.6% (3 s windows, within counter noise). No measurable effect. |
| Correctness (`check_softmax_kernels`, 4 shapes × 3 block sizes) | All 9 kernels correct. Worst relative error: fp32 variants ≤ 1.1e-5 (S0/S1 sum a whole row in one thread), fp16 `S8` 2.3e-3. S4, S6, S8 correctly refuse unsupported shapes. |

## Results

Medians of 3 repeats, fastest first.

- **nJ/byte** is energy per call ÷ minimum bytes (read input once + write output once).
- **GB/s** uses the same minimum bytes, so a kernel that reads data twice shows lower GB/s than the DRAM actually delivered.
- **Capped** is the share of samples during the window in which the power cap was active.
- **Energy spread** is (max − min) / median across the 3 repeats.

### 65536 × 1024

| Variant | Time (µs) | Energy (mJ) | Power (W) | GB/s | nJ/byte | Capped | SM clock (MHz) | Energy spread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| torch_fp16 | 341.7 | 119.4 | 349 | 785 | 0.445 | 100% | 2390 | 0.1% |
| S8_fp16_io/b256 | 386.3 | 135.4 | 350 | 695 | 0.504 | 100% | 1366 | 1.7% |
| torch | 692.6 | 229.2 | 328 | 775 | 0.427 | 0% | 2520 | 3.8% |
| S7_fastmath/b256 | 703.0 | 245.6 | 349 | 764 | 0.458 | 100% | 2365 | 0.1% |
| S2_block_smem/b256 | 703.1 | 245.8 | 350 | 764 | 0.458 | 100% | 2407 | 0.1% |
| S3_block_shfl/b256 | 703.3 | 245.9 | 350 | 763 | 0.458 | 100% | 2129 | 0.0% |
| S4_block_vec4/b256 | 706.3 | 247.6 | 351 | 760 | 0.461 | 100% | 2170 | 0.1% |
| S6_smem_cache/b256 | 711.6 | 248.8 | 350 | 754 | 0.463 | 100% | 2155 | 0.0% |
| S5_warp_per_row/b256 | 718.1 | 250.7 | 349 | 748 | 0.467 | 91% | 2498 | 1.0% |
| S1_online/b256 | 3385.0 | 1027.3 | 303 | 159 | 1.913 | 0% | 2520 | 1.1% |
| S0_naive/b256 | 4454.4 | 1304.2 | 293 | 121 | 2.429 | 0% | 2520 | 1.7% |

### 16384 × 4096

| Variant | Time (µs) | Energy (mJ) | Power (W) | GB/s | nJ/byte | Capped | SM clock (MHz) | Energy spread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| torch_fp16 | 334.1 | 117.7 | 352 | 803 | 0.438 | 100% | 2151 | 0.9% |
| S8_fp16_io/b256 | 345.3 | 120.5 | 349 | 777 | 0.449 | 100% | 2385 | 0.0% |
| S7_fastmath/b256 | 687.1 | 240.1 | 350 | 781 | 0.447 | 88% | 2504 | 1.0% |
| S4_block_vec4/b256 | 691.2 | 241.4 | 349 | 777 | 0.450 | 100% | 2427 | 0.1% |
| S2_block_smem/b256 | 691.3 | 241.5 | 349 | 777 | 0.450 | 100% | 2468 | 0.0% |
| S3_block_shfl/b256 | 691.8 | 241.9 | 350 | 776 | 0.451 | 100% | 2403 | 0.0% |
| S6_smem_cache/b256 | 700.6 | 244.8 | 349 | 766 | 0.456 | 100% | 2440 | 1.0% |
| torch | 709.1 | 245.7 | 347 | 757 | 0.458 | 0% | 2520 | 0.7% |
| S5_warp_per_row/b256 | 995.8 | 324.5 | 326 | 539 | 0.604 | 0% | 2520 | 0.6% |
| S1_online/b256 | 3324.9 | 939.0 | 282 | 161 | 1.749 | 0% | 2520 | 0.8% |
| S0_naive/b256 | 3947.2 | 1114.7 | 282 | 136 | 2.076 | 0% | 2520 | 1.6% |

### 4096 × 16384

| Variant | Time (µs) | Energy (mJ) | Power (W) | GB/s | nJ/byte | Capped | SM clock (MHz) | Energy spread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| torch_fp16 | 352.4 | 123.2 | 350 | 762 | 0.459 | 100% | 2459 | 0.1% |
| S8_fp16_io/b256 | 352.8 | 123.4 | 350 | 761 | 0.460 | 87% | 2500 | 0.0% |
| torch | 696.3 | 237.6 | 341 | 771 | 0.443 | 0% | 2520 | 1.1% |
| S2_block_smem/b256 | 868.3 | 281.7 | 325 | 618 | 0.525 | 0% | 2520 | 1.4% |
| S3_block_shfl/b256 | 871.2 | 285.3 | 327 | 616 | 0.531 | 0% | 2520 | 1.1% |
| S7_fastmath/b256 | 890.0 | 276.8 | 311 | 603 | 0.516 | 0% | 2520 | 2.5% |
| S4_block_vec4/b256 | 892.6 | 286.4 | 321 | 601 | 0.533 | 0% | 2520 | 0.8% |
| S5_warp_per_row/b256 | 1107.6 | 347.8 | 314 | 485 | 0.648 | 0% | 2520 | 2.4% |
| S1_online/b256 | 6909.7 | 1594.2 | 231 | 78 | 2.969 | 0% | 2520 | 1.6% |
| S0_naive/b256 | 8580.5 | 1952.9 | 228 | 63 | 3.638 | 0% | 2520 | 0.9% |

### 2048 × 32768

| Variant | Time (µs) | Energy (mJ) | Power (W) | GB/s | nJ/byte | Capped | SM clock (MHz) | Energy spread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| torch_fp16 | 346.3 | 120.8 | 349 | 775 | 0.450 | 100% | 2431 | 0.1% |
| S8_fp16_io/b256 | 425.4 | 141.3 | 331 | 631 | 0.526 | 0% | 2520 | 0.6% |
| torch | 691.0 | 240.8 | 348 | 777 | 0.449 | 96% | 2488 | 0.9% |
| S4_block_vec4/b256 | 982.7 | 316.8 | 322 | 546 | 0.590 | 0% | 2520 | 0.9% |
| S3_block_shfl/b256 | 988.5 | 316.7 | 320 | 543 | 0.590 | 0% | 2520 | 3.0% |
| S2_block_smem/b256 | 989.1 | 316.1 | 320 | 543 | 0.589 | 0% | 2520 | 2.5% |
| S7_fastmath/b256 | 1011.7 | 312.3 | 309 | 531 | 0.582 | 0% | 2520 | 1.8% |
| S5_warp_per_row/b256 | 1108.6 | 348.2 | 314 | 484 | 0.649 | 0% | 2520 | 1.8% |
| S1_online/b256 | 13133.4 | 2656.3 | 202 | 41 | 4.948 | 0% | 2520 | 0.2% |
| S0_naive/b256 | 16417.6 | 3272.9 | 199 | 33 | 6.096 | 0% | 2520 | 1.8% |

### fp16 vs fp32 (PyTorch)

| Shape | Energy ratio (fp16 / fp32) | Time ratio (fp16 / fp32) |
|---|---:|---:|
| 65536 × 1024 | 0.521 | 0.493 |
| 16384 × 4096 | 0.479 | 0.471 |
| 4096 × 16384 | 0.519 | 0.506 |
| 2048 × 32768 | 0.502 | 0.501 |

## Caveats

- **One GPU, default settings only.** At the 350 W cap, energy ≈ 350 W × time for capped
  variants, so their energy ranking has to follow their time ranking.
- **Temperature still varies by ~10 °C** between windows: slow, lower-power variants run
  cooler (68–72 °C) than fast, capped ones (74–76 °C). The shuffled order spreads drift but
  doesn't remove this.
- **3 repeats.** Spreads are mostly under 2%, so differences of 1–2% (e.g. S7 vs S2 on
  long rows) aren't conclusive.
- **Only the DRAM-bound regime** (256 MB per tensor). Data that fits in L2 may behave differently.
- **Each kernel ran at one block size (256)**, so block-size tuning isn't explored.
- **The quick trial run** suggested `torch` was slower but cheaper than S3 at N = 1024.
  The full run doesn't confirm that: `torch` is both faster (−1.5%) and cheaper (−6.8%).

## Next

- **Working sets that fit in the 96 MB L2**, where DRAM traffic no longer dominates.
  This is the most likely place for fastest ≠ most efficient. Watch for launch overhead
  (`GpuIdle` flag) at these short call times.
- **SM-clock and power-limit sweeps** (need admin permission), to measure how much energy
  lowering the clock saves before memory-bound kernels slow down.
- **ncu DRAM-byte counters** for S2–S4 vs `torch` on long rows, to confirm the double-read explanation.
- **LayerNorm**, with the same baseline treatment.
