## prefill (one layer)

Baseline P0 (default clock, all SMs): **6987.8 mJ, 19889 µs** per layer, 351 W, SM clock 1194 MHz.

### Whole layer, measured (total energy · time)

| config | default | 2100 MHz | 1800 MHz | 1500 MHz | 1200 MHz | 900 MHz |
|---|---|---|---|---|---|---|
| best_tol1.02 | 6878.1 mJ · 20042 µs | 6965.0 mJ · 19922 µs | 6876.6 mJ · 19743 µs | 6775.5 mJ · 19554 µs | 6735.2 mJ · 19420 µs | 6832.7 mJ · 24719 µs |
| best_tol1.10 | 6968.1 mJ · 20092 µs | 6861.5 mJ · 19903 µs | 6846.9 mJ · 19673 µs | 6722.7 mJ · 19474 µs | 6730.1 mJ · 19354 µs | 6927.9 mJ · 24718 µs |
| native | 6987.8 mJ · 19889 µs | 6912.1 mJ · 19931 µs | 6825.3 mJ · 19765 µs | 6817.5 mJ · 19484 µs | 6691.7 mJ · 19380 µs | 6957.1 mJ · 24758 µs |
| uniform_32 | 11663.6 mJ · 36987 µs | 9422.5 mJ · 43968 µs | 9819.4 mJ · 51019 µs | 10697.8 mJ · 60984 µs | 11834.3 mJ · 75968 µs | 13256.3 mJ · 101049 µs |
| uniform_48 | 9380.3 mJ · 26835 µs | 8075.3 mJ · 30085 µs | 8428.0 mJ · 34756 µs | 8852.4 mJ · 41334 µs | 9571.9 mJ · 51250 µs | 10595.9 mJ · 67970 µs |
| uniform_64 | 7791.2 mJ · 22198 µs | 7369.4 mJ · 22928 µs | 7630.6 mJ · 26404 µs | 7906.9 mJ · 31320 µs | 8444.5 mJ · 38672 µs | 9209.0 mJ · 51012 µs |
| uniform_96 | 6958.4 mJ · 20177 µs | 7076.4 mJ · 20283 µs | 6916.9 mJ · 20109 µs | 7086.7 mJ · 21812 µs | 7362.9 mJ · 26779 µs | 7866.3 mJ · 35094 µs |

Sum of per-kernel measurements at default clock: 7150.6 mJ, 20922 µs (whole layer measured: 6987.8 mJ, 19889 µs; the difference is launch gaps and caches shared between neighbouring kernels).

### Policies (lower energy is better; time relative to P0)

| policy | energy mJ | vs P0 | time µs | vs P0 | setting |
|---|---|---|---|---|---|
| P0 default | 6987.8 | +0.0% | 19889 | +0.0% |  |
| P1 best single clock (time ≤ 1.02x) | 6691.7 | -4.2% | 19380 | -2.6% | 1200 MHz |
| P1 best single clock (time ≤ 1.05x) | 6691.7 | -4.2% | 19380 | -2.6% | 1200 MHz |
| P1 best single clock (time ≤ 1.10x) | 6691.7 | -4.2% | 19380 | -2.6% | 1200 MHz |
| P1 best single clock (time ≤ any) | 6691.7 | -4.2% | 19380 | -2.6% | 1200 MHz |
| P3 default clock + per-kernel SMs (best_tol1.02) | 6878.1 | -1.6% | 20042 | +0.8% |  |
| P3 default clock + per-kernel SMs (best_tol1.10) | 6968.1 | -0.3% | 20092 | +1.0% |  |
|    default clock + one SM count for all (uniform_96) | 6958.4 | -0.4% | 20177 | +1.5% |  |
| P4 best clock + any SM setting (time ≤ 1.02x) | 6691.7 | -4.2% | 19380 | -2.6% | 1200 MHz, native |
| P4 best clock + any SM setting (time ≤ 1.05x) | 6691.7 | -4.2% | 19380 | -2.6% | 1200 MHz, native |
| P4 best clock + any SM setting (time ≤ 1.10x) | 6691.7 | -4.2% | 19380 | -2.6% | 1200 MHz, native |
| P4 best clock + any SM setting (time ≤ any) | 6691.7 | -4.2% | 19380 | -2.6% | 1200 MHz, native |
| P5 oracle per-kernel clock (each kernel ≤ 1.02x) | 6293.6 | -9.9% | 18540 | -6.8% | add_ln2 2100 MHz, add_out 900 MHz, attention_A9 1800 MHz, down_gemm 1200 MHz, gelu 900 MHz, ln1 1200 MHz, merge_heads 900 MHz, o_gemm 1500 MHz, qkv_gemm 1200 MHz, split_heads 900 MHz, up_gemm 1200 MHz |
| P5 oracle per-kernel clock (each kernel ≤ 1.10x) | 6279.7 | -10.1% | 18559 | -6.7% | add_ln2 900 MHz, add_out 900 MHz, attention_A9 1800 MHz, down_gemm 1200 MHz, gelu 900 MHz, ln1 900 MHz, merge_heads 900 MHz, o_gemm 1500 MHz, qkv_gemm 1200 MHz, split_heads 900 MHz, up_gemm 1200 MHz |
| P5 oracle per-kernel clock (each kernel ≤ any) | 6279.7 | -10.1% | 18559 | -6.7% | add_ln2 900 MHz, add_out 900 MHz, attention_A9 1800 MHz, down_gemm 1200 MHz, gelu 900 MHz, ln1 900 MHz, merge_heads 900 MHz, o_gemm 1500 MHz, qkv_gemm 1200 MHz, split_heads 900 MHz, up_gemm 1200 MHz |
| P5k oracle per-kernel clock + SMs (each kernel ≤ 1.02x) | 6264.6 | -10.3% | 18487 | -7.1% | add_ln2 900 MHz pad48, add_out 900 MHz pad32, attention_A9 1800 MHz, down_gemm 1200 MHz, gelu 900 MHz gctx64, ln1 1200 MHz, merge_heads 1200 MHz pad96, o_gemm 1500 MHz, qkv_gemm 1200 MHz, split_heads 900 MHz pad48, up_gemm 1200 MHz |
| P5k oracle per-kernel clock + SMs (each kernel ≤ 1.10x) | 6262.7 | -10.4% | 18493 | -7.0% | add_ln2 900 MHz pad48, add_out 900 MHz pad32, attention_A9 1800 MHz, down_gemm 1200 MHz, gelu 900 MHz gctx64, ln1 900 MHz, merge_heads 900 MHz pad96, o_gemm 1500 MHz, qkv_gemm 1200 MHz, split_heads 900 MHz pad48, up_gemm 1200 MHz |
| P5k oracle per-kernel clock + SMs (each kernel ≤ any) | 6262.7 | -10.4% | 18493 | -7.0% | add_ln2 900 MHz pad48, add_out 900 MHz pad32, attention_A9 1800 MHz, down_gemm 1200 MHz, gelu 900 MHz gctx64, ln1 900 MHz, merge_heads 900 MHz pad96, o_gemm 1500 MHz, qkv_gemm 1200 MHz, split_heads 900 MHz pad48, up_gemm 1200 MHz |

### Per kernel at default clock

| kernel | time µs | energy mJ | share of E | W | MHz | GB/s | TFLOP/s | best SM setting (≤1.02x time) | E vs native |
|---|---|---|---|---|---|---|---|---|---|
| ln1 | 158.4 | 50.774 | 1% | 321 | 2516 | 848 | – | native | +0.0% |
| qkv_gemm | 5613.1 | 1942.310 | 27% | 346 | 1172 | 66 | 147 | native | +0.0% |
| split_heads | 606.2 | 182.085 | 3% | 300 | 2514 | 664 | – | pad 64 | -17.2% |
| attention_A9 | 1231.1 | 432.812 | 6% | 352 | 1420 | 218 | 112 | native | +0.0% |
| merge_heads | 160.3 | 47.984 | 1% | 299 | 2520 | 837 | – | pad 64 | -1.7% |
| o_gemm | 1800.6 | 611.982 | 9% | 340 | 1695 | 93 | 153 | gctx 96 | -5.4% |
| add_ln2 | 395.1 | 112.895 | 2% | 286 | 2516 | 679 | – | gctx 32 | -11.6% |
| up_gemm | 4963.1 | 1738.230 | 24% | 350 | 1145 | 68 | 149 | native | +0.0% |
| gelu | 569.7 | 182.709 | 3% | 321 | 2487 | 633 | – | pad 32 | -21.0% |
| down_gemm | 5088.6 | 1748.740 | 24% | 344 | 1281 | 66 | 145 | gctx 96 | -5.7% |
| add_out | 335.4 | 100.059 | 1% | 298 | 2496 | 600 | – | gctx 48 | -32.8% |

### Per kernel: energy vs clock (native launch, total mJ; ✓ = cheapest)

| kernel | default | 2100 MHz | 1800 MHz | 1500 MHz | 1200 MHz | 900 MHz |
|---|---|---|---|---|---|---|
| ln1 | 50.774 · 158µs | 40.384 · 158µs | 39.138 · 160µs | 39.825 · 162µs | 37.742 · 161µs | 35.824 ✓ · 163µs |
| qkv_gemm | 1942.310 · 5613µs | 1942.620 · 5623µs | 1913.760 · 5524µs | 1881.540 · 5421µs | 1858.790 ✓ · 5386µs | 1883.800 · 6720µs |
| split_heads | 182.085 · 606µs | 129.038 · 519µs | 123.768 · 520µs | 120.103 · 520µs | 117.164 · 521µs | 111.152 ✓ · 523µs |
| attention_A9 | 432.812 · 1231µs | 427.758 · 1216µs | 418.769 ✓ · 1197µs | 420.906 · 1195µs | 419.223 · 1402µs | 450.384 · 1838µs |
| merge_heads | 47.984 · 160µs | 39.670 · 161µs | 37.600 · 161µs | 36.581 · 162µs | 36.598 · 162µs | 35.309 ✓ · 163µs |
| o_gemm | 611.982 · 1801µs | 536.868 · 1554µs | 515.988 · 1519µs | 512.431 ✓ · 1513µs | 536.716 · 1807µs | 572.870 · 2402µs |
| add_ln2 | 112.895 · 395µs | 95.849 · 399µs | 91.935 · 403µs | 89.779 · 412µs | 87.187 · 413µs | 83.553 ✓ · 416µs |
| up_gemm | 1738.230 · 4963µs | 1760.260 · 5023µs | 1692.670 · 4898µs | 1690.320 · 4823µs | 1644.300 ✓ · 4799µs | 1713.220 · 5964µs |
| gelu | 182.709 · 570µs | 124.172 · 483µs | 119.313 · 488µs | 117.071 · 497µs | 114.908 · 501µs | 113.216 ✓ · 506µs |
| down_gemm | 1748.740 · 5089µs | 1690.890 · 4788µs | 1594.660 · 4682µs | 1588.570 · 4602µs | 1560.380 ✓ · 4597µs | 1685.030 · 5968µs |
| add_out | 100.059 · 335µs | 57.977 · 256µs | 56.153 · 258µs | 55.576 · 259µs | 54.084 · 258µs | 52.189 ✓ · 258µs |

## decode (one layer)

Baseline P0 (default clock, all SMs): **487.5 mJ, 1731 µs** per layer, 282 W, SM clock 2520 MHz.

### Whole layer, measured (total energy · time)

| config | default | 2100 MHz | 1800 MHz | 1500 MHz | 1200 MHz | 900 MHz |
|---|---|---|---|---|---|---|
| best_tol1.02 | 488.0 mJ · 1762 µs | 391.4 mJ · 1778 µs | 380.7 mJ · 1800 µs | 373.0 mJ · 1798 µs | 369.2 mJ · 1840 µs | 368.2 mJ · 1920 µs |
| best_tol1.10 | 488.6 mJ · 1763 µs | 387.3 mJ · 1776 µs | 380.4 mJ · 1800 µs | 371.7 mJ · 1798 µs | 369.1 mJ · 1839 µs | 366.9 mJ · 1921 µs |
| native | 487.5 mJ · 1731 µs | 382.6 mJ · 1743 µs | 376.4 mJ · 1755 µs | 369.9 mJ · 1774 µs | 363.6 mJ · 1803 µs | 363.6 mJ · 1854 µs |
| uniform_32 | 489.7 mJ · 1768 µs | 388.1 mJ · 1797 µs | 385.6 mJ · 1844 µs | 390.5 mJ · 1946 µs | 403.4 mJ · 2132 µs | 436.8 mJ · 2470 µs |
| uniform_48 | 490.5 mJ · 1812 µs | 396.7 mJ · 1858 µs | 394.9 mJ · 1910 µs | 394.3 mJ · 1994 µs | 402.1 mJ · 2142 µs | 421.8 mJ · 2394 µs |
| uniform_64 | 488.3 mJ · 1751 µs | 386.9 mJ · 1769 µs | 381.6 mJ · 1792 µs | 373.4 mJ · 1836 µs | 376.9 mJ · 1911 µs | 386.3 mJ · 2046 µs |
| uniform_96 | 488.9 mJ · 1731 µs | 383.2 mJ · 1742 µs | 379.7 mJ · 1753 µs | 368.5 mJ · 1772 µs | 366.9 mJ · 1801 µs | 359.6 mJ · 1851 µs |

Sum of per-kernel measurements at default clock: 475.5 mJ, 1707 µs (whole layer measured: 487.5 mJ, 1731 µs; the difference is launch gaps and caches shared between neighbouring kernels).

### Policies (lower energy is better; time relative to P0)

| policy | energy mJ | vs P0 | time µs | vs P0 | setting |
|---|---|---|---|---|---|
| P0 default | 487.5 | +0.0% | 1731 | +0.0% |  |
| P1 best single clock (time ≤ 1.02x) | 376.4 | -22.8% | 1755 | +1.4% | 1800 MHz |
| P1 best single clock (time ≤ 1.05x) | 363.6 | -25.4% | 1803 | +4.1% | 1200 MHz |
| P1 best single clock (time ≤ 1.10x) | 363.6 | -25.4% | 1854 | +7.1% | 900 MHz |
| P1 best single clock (time ≤ any) | 363.6 | -25.4% | 1854 | +7.1% | 900 MHz |
| P3 default clock + per-kernel SMs (best_tol1.02) | 488.0 | +0.1% | 1762 | +1.8% |  |
| P3 default clock + per-kernel SMs (best_tol1.10) | 488.6 | +0.2% | 1763 | +1.8% |  |
|    default clock + one SM count for all (uniform_64) | 488.3 | +0.2% | 1751 | +1.1% |  |
| P4 best clock + any SM setting (time ≤ 1.02x) | 376.4 | -22.8% | 1755 | +1.4% | 1800 MHz, native |
| P4 best clock + any SM setting (time ≤ 1.05x) | 363.6 | -25.4% | 1803 | +4.1% | 1200 MHz, native |
| P4 best clock + any SM setting (time ≤ 1.10x) | 359.6 | -26.2% | 1851 | +6.9% | 900 MHz, uniform_96 |
| P4 best clock + any SM setting (time ≤ any) | 359.6 | -26.2% | 1851 | +6.9% | 900 MHz, uniform_96 |
| P5 oracle per-kernel clock (each kernel ≤ 1.02x) | 366.4 | -24.8% | 1745 | +0.8% | add_ln2 default, add_out default, attention_D4 900 MHz, down_gemm 1800 MHz, gelu default, kv_append default, ln1 default, o_gemm 2100 MHz, qkv_gemm 1500 MHz, up_gemm 1500 MHz |
| P5 oracle per-kernel clock (each kernel ≤ 1.10x) | 362.6 | -25.6% | 1760 | +1.6% | add_ln2 default, add_out default, attention_D4 900 MHz, down_gemm 900 MHz, gelu default, kv_append default, ln1 default, o_gemm 1800 MHz, qkv_gemm 900 MHz, up_gemm 900 MHz |
| P5 oracle per-kernel clock (each kernel ≤ any) | 362.0 | -25.8% | 1767 | +2.1% | add_ln2 2100 MHz, add_out 2100 MHz, attention_D4 900 MHz, down_gemm 900 MHz, gelu 2100 MHz, kv_append 2100 MHz, ln1 2100 MHz, o_gemm 1800 MHz, qkv_gemm 900 MHz, up_gemm 900 MHz |
| P5k oracle per-kernel clock + SMs (each kernel ≤ 1.02x) | 355.6 | -27.1% | 1746 | +0.8% | add_ln2 default gctx48, add_out default gctx96, attention_D4 900 MHz gctx64, down_gemm 1800 MHz gctx48, gelu default gctx96, kv_append default gctx96, ln1 default pad64, o_gemm 2100 MHz gctx32, qkv_gemm 1500 MHz, up_gemm 1500 MHz gctx96 |
| P5k oracle per-kernel clock + SMs (each kernel ≤ 1.10x) | 352.4 | -27.7% | 1758 | +1.5% | add_ln2 default gctx48, add_out default gctx96, attention_D4 900 MHz gctx64, down_gemm 900 MHz gctx64, gelu default gctx96, kv_append default gctx96, ln1 default pad64, o_gemm 2100 MHz gctx32, qkv_gemm 900 MHz, up_gemm 900 MHz |
| P5k oracle per-kernel clock + SMs (each kernel ≤ any) | 351.7 | -27.9% | 1765 | +2.0% | add_ln2 2100 MHz gctx48, add_out 2100 MHz, attention_D4 900 MHz gctx64, down_gemm 900 MHz gctx64, gelu 2100 MHz gctx96, kv_append 2100 MHz gctx96, ln1 2100 MHz pad64, o_gemm 2100 MHz gctx32, qkv_gemm 900 MHz, up_gemm 900 MHz |

### Per kernel at default clock

| kernel | time µs | energy mJ | share of E | W | MHz | GB/s | TFLOP/s | best SM setting (≤1.02x time) | E vs native |
|---|---|---|---|---|---|---|---|---|---|
| ln1 | 7.9 | 0.934 | 0% | 119 | 2520 | 33 | – | pad 64 | -3.5% |
| qkv_gemm | 123.3 | 38.569 | 8% | 313 | 2520 | 821 | 13 | native | +0.0% |
| kv_append | 2.1 | 0.304 | 0% | 146 | 2520 | 378 | – | gctx 96 | -1.1% |
| attention_D4 | 1274.3 | 349.420 | 73% | 274 | 2520 | 843 | 1 | gctx 64 | -2.5% |
| o_gemm | 43.3 | 12.038 | 3% | 278 | 2520 | 782 | 12 | gctx 32 | -1.6% |
| add_ln2 | 13.4 | 1.579 | 0% | 118 | 2520 | 39 | – | gctx 48 | -2.2% |
| up_gemm | 109.7 | 34.938 | 7% | 318 | 2520 | 826 | 13 | gctx 96 | -0.1% |
| gelu | 15.1 | 1.835 | 0% | 122 | 2520 | 47 | – | gctx 96 | -1.7% |
| down_gemm | 113.5 | 35.282 | 7% | 311 | 2520 | 799 | 13 | gctx 32 | -4.4% |
| add_out | 4.7 | 0.564 | 0% | 121 | 2520 | 84 | – | gctx 96 | -1.6% |

### Per kernel: energy vs clock (native launch, total mJ; ✓ = cheapest)

| kernel | default | 2100 MHz | 1800 MHz | 1500 MHz | 1200 MHz | 900 MHz |
|---|---|---|---|---|---|---|
| ln1 | 0.934 · 8µs | 0.841 ✓ · 9µs | 0.878 · 11µs | 0.979 · 12µs | 1.082 · 14µs | 1.270 · 18µs |
| qkv_gemm | 38.569 · 123µs | 30.577 · 124µs | 30.058 · 125µs | 29.705 · 126µs | 29.313 · 127µs | 28.106 ✓ · 129µs |
| kv_append | 0.304 · 2µs | 0.258 ✓ · 2µs | 0.264 · 3µs | 0.291 · 3µs | 0.307 · 4µs | 0.342 · 4µs |
| attention_D4 | 349.420 · 1274µs | 278.980 · 1275µs | 271.819 · 1275µs | 267.840 · 1277µs | 261.042 · 1278µs | 259.340 ✓ · 1281µs |
| o_gemm | 12.038 · 43µs | 9.586 · 44µs | 9.442 ✓ · 45µs | 9.848 · 49µs | 10.508 · 61µs | 11.770 · 81µs |
| add_ln2 | 1.579 · 13µs | 1.413 ✓ · 16µs | 1.527 · 18µs | 1.697 · 21µs | 1.869 · 24µs | 2.157 · 30µs |
| up_gemm | 34.938 · 110µs | 28.023 · 110µs | 26.626 · 111µs | 26.069 · 111µs | 25.539 · 112µs | 25.099 ✓ · 114µs |
| gelu | 1.835 · 15µs | 1.621 ✓ · 18µs | 1.729 · 21µs | 1.988 · 24µs | 2.268 · 29µs | 2.735 · 37µs |
| down_gemm | 35.282 · 113µs | 28.309 · 115µs | 27.435 · 116µs | 27.517 · 117µs | 26.700 · 119µs | 26.427 ✓ · 123µs |
| add_out | 0.564 · 5µs | 0.484 ✓ · 5µs | 0.537 · 6µs | 0.589 · 7µs | 0.640 · 8µs | 0.719 · 10µs |

## P2: a different clock per phase

- prefill: best clock 1200 MHz saves 296.17 mJ per layer (-4.2%), time -2.6%.
- decode: best clock 900 MHz saves 123.93 mJ per layer (-25.4%), time +7.1%.
- A clock switch through nvidia-smi takes about 46 ms (measured on 31 Oct). At ~78 W idle that costs ~3606.6 mJ and 46 ms of stall per switch, so a phase must last long enough to win that back: prefill needs ≥ 12 layers between switches, decode ≥ 29 layers (≈ 0.9 decode steps of a 32-layer model).

