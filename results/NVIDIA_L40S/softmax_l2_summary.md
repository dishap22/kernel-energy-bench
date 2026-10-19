# Softmax on L2-resident data, NVIDIA L40S

The same variants and protocol as the [DRAM baseline](softmax_summary.md), but
with inputs small enough to stay in the 96 MB L2 cache between calls. With
DRAM traffic removed, does energy still just track bytes moved, and is the
fastest variant still the most energy-efficient?

**Data:** [`softmax_l2.csv`](softmax_l2.csv) (full run).
[`softmax_l2_trial.csv`](softmax_l2_trial.csv) is a quick trial (1 repeat, 2 s
windows) and isn't used below.

## Summary

1. **The data really stays in L2.** The fastest fp32 variant at each shape reaches
   2170–3000 GB/s, 2.5–3.5× the ~864 GB/s the DRAM can deliver.
2. **Energy per byte drops to roughly a third.** `torch` (fp32) costs 0.12–0.18 nJ/byte,
   against 0.43–0.46 nJ/byte when the same row lengths came from DRAM.
3. **fp16 saves less than half.** In DRAM, fp16 used ~50% of the fp32 energy (half the
   bytes). In L2 the best fp16 variant uses 58–79% of the best fp32 variant's energy:
   with memory cheaper, the per-element math (same for both precisions) is a bigger share.
4. **The custom kernels now beat PyTorch.** At 1024 × 4096, `S7_fastmath` (fp32) is 26%
   faster and 25% cheaper than `torch`, and `S8_fp16_io` is 46% faster and 45% cheaper than
   `torch_fp16`. In the DRAM run, PyTorch was the best or tied everywhere.
5. **Almost every fast variant is power-capped (100% of samples at 350 W).** For those,
   energy = 350 W × time, so their energy order must follow their time order.
6. **One clear case of fastest ≠ cheapest.** At 128 × 32768, `S8_fp16_io` is 5.5% slower than
   `torch_fp16` but 4.9% cheaper. The three repeats don't overlap in either time or
   energy (below). S8 stays under the cap (315 W, full 2520 MHz clock) while `torch_fp16`
   is capped (349 W). This is the only shape where the fast variants escape the cap,
   and the only swap. `S7_fastmath` vs `torch` at the same shape is a near-miss:
   3.5% slower, same energy within noise.

Swaps seen in the trial (S2 vs S3, S7 vs `torch`) did not survive the full run.

### The swap, repeat by repeat (128 × 32768)

| Variant | Repeat | Time (µs) | Energy (mJ) | Power (W) | Capped |
|---|---:|---:|---:|---:|---:|
| torch_fp16 | 0 | 9.45 | 3.305 | 349.7 | 100% |
| torch_fp16 | 1 | 9.37 | 3.275 | 349.4 | 100% |
| torch_fp16 | 2 | 9.39 | 3.274 | 348.6 | 100% |
| S8_fp16_io/b256 | 0 | 9.91 | 3.109 | 313.7 | 0% |
| S8_fp16_io/b256 | 1 | 9.89 | 3.116 | 315.2 | 0% |
| S8_fp16_io/b256 | 2 | 9.91 | 3.124 | 315.3 | 0% |

**Why S8 is cheaper is not known yet.** Candidates, all checkable with ncu:
- fewer passes over the data (S8 reads each row twice: one fused max/sum pass, one write pass;
  PyTorch's kernel for this shape is unknown);
- fast-math `exp` (S8 uses the fast intrinsic);
- fewer busy SMs or threads (128 rows = 128 blocks of 256 threads on 142 SMs), which would lower
  power and keep it under the cap.

## Setup

| | |
|---|---|
| GPU | NVIDIA L40S, default settings: power limit 350 W (unchanged throughout), max SM clock 2520 MHz |
| Code | Commit `1bbe4ad`. Rows say `-dirty` because of the untracked-CSV false positive fixed in `a4dff66`; the kernels and harness are identical to the DRAM run |
| Shapes | 4096×1024, 1024×4096, 256×16384, 128×32768: each 4 Mi elements (16 MB in + 16 MB out in fp32), well inside the 96 MB L2. Same row lengths as the DRAM run, 16× fewer rows |
| Kernels | Block size 256 for all CUDA variants |
| Protocol | As the DRAM run: correctness check, heat soak, 2 s warm-up + 10 s window, 3 repeats in shuffled order |
| Command | `uv run python -m scripts.run_softmax --shapes 4096x1024,1024x4096,256x16384,128x32768 --out results/NVIDIA_L40S/softmax_l2.csv` |

All 126 measurements are valid; `S6_smem_cache` was skipped at N = 16384 and 32768 (row doesn't
fit its shared-memory buffer). No window was flagged `GpuIdle`, so even the shortest calls (~8 µs)
kept the GPU busy. Windows started at 58–76 °C (median 72 °C).

## Results

Medians of 3 repeats, fastest first. Columns as in the DRAM summary: **nJ/byte** and **GB/s** use the
minimum bytes (read once + write once), **Capped** is the share of samples with the power cap active,
**Spread** is (max − min) / median energy across repeats.

### 4096 × 1024

| Variant | Time (µs) | Energy (mJ) | Power (W) | GB/s | nJ/byte | Capped | SM clock (MHz) | Spread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| torch_fp16 | 8.94 | 3.087 | 345 | 1877 | 0.184 | 100% | 2280 | 0.3% |
| torch | 11.20 | 3.904 | 349 | 2996 | 0.116 | 100% | 2311 | 0.9% |
| S5_warp_per_row/b256 | 15.61 | 5.433 | 349 | 2149 | 0.162 | 100% | 2292 | 1.0% |
| S8_fp16_io/b256 | 16.66 | 5.831 | 351 | 1007 | 0.348 | 100% | 2195 | 1.8% |
| S2_block_smem/b256 | 16.98 | 5.958 | 351 | 1976 | 0.178 | 100% | 2141 | 0.7% |
| S7_fastmath/b256 | 17.05 | 5.956 | 350 | 1968 | 0.178 | 100% | 1967 | 0.9% |
| S4_block_vec4/b256 | 22.47 | 7.893 | 349 | 1493 | 0.235 | 100% | 1956 | 0.9% |
| S3_block_shfl/b256 | 23.68 | 8.282 | 350 | 1417 | 0.247 | 100% | 1943 | 0.9% |
| S6_smem_cache/b256 | 23.91 | 8.362 | 350 | 1403 | 0.249 | 100% | 1892 | 0.9% |
| S1_online/b256 | 417.03 | 64.743 | 155 | 80 | 1.930 | 0% | 2520 | 1.2% |
| S0_naive/b256 | 519.01 | 79.617 | 153 | 65 | 2.373 | 0% | 2520 | 0.8% |

### 1024 × 4096

| Variant | Time (µs) | Energy (mJ) | Power (W) | GB/s | nJ/byte | Capped | SM clock (MHz) | Spread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S8_fp16_io/b256 | 8.76 | 3.075 | 351 | 1916 | 0.183 | 100% | 2247 | 0.0% |
| S7_fastmath/b256 | 12.91 | 4.531 | 350 | 2598 | 0.135 | 100% | 2249 | 1.3% |
| S6_smem_cache/b256 | 14.02 | 4.889 | 349 | 2394 | 0.146 | 100% | 2095 | 2.2% |
| S4_block_vec4/b256 | 14.41 | 5.017 | 348 | 2329 | 0.150 | 100% | 2113 | 1.0% |
| S3_block_shfl/b256 | 15.66 | 5.483 | 350 | 2142 | 0.163 | 100% | 2130 | 1.0% |
| torch_fp16 | 16.14 | 5.622 | 349 | 1040 | 0.335 | 100% | 2437 | 0.0% |
| torch | 17.39 | 6.080 | 350 | 1929 | 0.181 | 100% | 2399 | 1.0% |
| S2_block_smem/b256 | 17.62 | 6.101 | 346 | 1904 | 0.182 | 100% | 2370 | 0.2% |
| S5_warp_per_row/b256 | 30.20 | 7.960 | 264 | 1111 | 0.237 | 0% | 2520 | 1.8% |
| S1_online/b256 | 1648.32 | 221.412 | 134 | 20 | 6.599 | 0% | 2520 | 0.8% |
| S0_naive/b256 | 2065.77 | 272.458 | 132 | 16 | 8.120 | 0% | 2520 | 1.0% |

### 256 × 16384

| Variant | Time (µs) | Energy (mJ) | Power (W) | GB/s | nJ/byte | Capped | SM clock (MHz) | Spread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S8_fp16_io/b256 | 8.15 | 2.828 | 349 | 2059 | 0.169 | 100% | 2460 | 2.0% |
| torch_fp16 | 10.33 | 3.624 | 350 | 1624 | 0.216 | 100% | 2380 | 1.0% |
| S7_fastmath/b256 | 13.18 | 4.609 | 349 | 2545 | 0.137 | 100% | 2404 | 1.1% |
| torch | 15.74 | 5.474 | 348 | 2131 | 0.163 | 100% | 2395 | 0.2% |
| S4_block_vec4/b256 | 15.75 | 5.486 | 350 | 2130 | 0.163 | 100% | 2382 | 1.0% |
| S3_block_shfl/b256 | 18.47 | 6.450 | 349 | 1817 | 0.192 | 100% | 2443 | 0.1% |
| S2_block_smem/b256 | 18.50 | 6.497 | 351 | 1813 | 0.194 | 100% | 2454 | 0.1% |
| S5_warp_per_row/b256 | 112.33 | 18.285 | 163 | 299 | 0.545 | 0% | 2520 | 5.9% |
| S1_online/b256 | 6551.78 | 832.189 | 127 | 5 | 24.801 | 0% | 2520 | 1.4% |
| S0_naive/b256 | 8238.00 | 1029.797 | 125 | 4 | 30.690 | 0% | 2520 | 4.4% |

### 128 × 32768

| Variant | Time (µs) | Energy (mJ) | Power (W) | GB/s | nJ/byte | Capped | SM clock (MHz) | Spread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| torch_fp16 | 9.39 | 3.275 | 349 | 1786 | 0.195 | 100% | 2374 | 1.0% |
| S8_fp16_io/b256 | 9.91 | 3.116 | 315 | 1693 | 0.186 | 0% | 2520 | 0.5% |
| torch | 15.45 | 5.372 | 349 | 2171 | 0.160 | 100% | 2344 | 1.1% |
| S7_fastmath/b256 | 15.99 | 5.393 | 337 | 2098 | 0.161 | 0% | 2520 | 2.6% |
| S4_block_vec4/b256 | 20.91 | 6.669 | 319 | 1604 | 0.199 | 0% | 2520 | 4.3% |
| S3_block_shfl/b256 | 30.61 | 8.166 | 266 | 1096 | 0.243 | 0% | 2520 | 4.7% |
| S2_block_smem/b256 | 30.80 | 8.124 | 264 | 1089 | 0.242 | 0% | 2520 | 3.9% |
| S5_warp_per_row/b256 | 222.09 | 31.851 | 143 | 151 | 0.949 | 0% | 2520 | 4.0% |
| S1_online/b256 | 6955.62 | 884.876 | 127 | 5 | 26.371 | 0% | 2520 | 0.6% |
| S0_naive/b256 | 8452.07 | 1048.284 | 124 | 4 | 31.241 | 0% | 2520 | 4.3% |

### L2 vs DRAM: energy per byte (PyTorch)

| Row length N | `torch` DRAM (nJ/B) | `torch` L2 (nJ/B) | L2 / DRAM |
|---:|---:|---:|---:|
| 1024 | 0.427 | 0.116 | 0.27 |
| 4096 | 0.458 | 0.181 | 0.40 |
| 16384 | 0.443 | 0.163 | 0.37 |
| 32768 | 0.449 | 0.160 | 0.36 |

### fp16 vs fp32: best variant of each

| Shape | Best fp16 | Best fp32 | Energy ratio (fp16 / fp32) | DRAM run (`torch`) |
|---|---|---|---:|---:|
| 4096 × 1024 | torch_fp16 | torch | 0.79 | 0.52 |
| 1024 × 4096 | S8_fp16_io | S7_fastmath | 0.68 | 0.48 |
| 256 × 16384 | S8_fp16_io | S7_fastmath | 0.61 | 0.52 |
| 128 × 32768 | S8_fp16_io | torch | 0.58 | 0.50 |

## Other observations

- **Long rows here have little parallelism.** 128 × 32768 is only 128 rows, so block-per-row kernels
  launch 128 blocks for 142 SMs. S2 and S3 take 18.5 µs at 256 rows but 30.7 µs at 128 rows for the
  same bytes, and their power drops to ~265 W. Differences at N ≥ 16384 mix cache effects with
  under-filled GPUs; compare variants within a shape, not across shapes.
- **S8 is slow on short rows** (16.7 µs at N = 1024, slower than fp32 `torch`, 1007 GB/s), as it was in
  the DRAM run. It moves half the bytes but takes as long as fp32 kernels, which suggests per-row
  overhead (the block-wide reduction) rather than bytes limits it there.
- **The GPU's floor at full clock is roughly 120–155 W.** S0 and S1 use only one thread per row
  (128–4096 threads), so the GPU is nearly idle, yet they draw 124–155 W. That's roughly the cost of
  keeping the GPU powered at 2520 MHz, a starting point for splitting static and dynamic energy.
- **Uncapped variants vary more between repeats** (up to ~6%) than capped ones (≤ 2.2%), since their
  power isn't pinned.

## Caveats

- **Default settings only.** The swap appears exactly where one variant escapes the cap. Whether S8 is
  intrinsically cheaper, or only because the cap throttles `torch_fp16`, needs runs with SM clocks
  locked below the cap (admin request pending).
- **3 repeats, one GPU.** The S8 vs `torch_fp16` gap (4.9%) is several times its spread (≤ 1%), but
  other differences under ~3% aren't conclusive.
- **Repeated calls on the same input.** Real models rarely run softmax on data that's still in L2, so
  this is the best case for the cache, not a typical one.
- **One block size (256)** for the CUDA kernels.

## Next

- **ncu on S8 vs `torch_fp16` at 128 × 32768**: kernel name, L2 bytes, achieved occupancy and SM
  activity, to decide between the explanations above.
- **Clock-locked rerun of 128 × 32768** once clock control is available, to see if the swap survives
  without the cap.
- **ncu DRAM bytes** for S2–S4 vs `torch` on long rows in the DRAM run (still open).
