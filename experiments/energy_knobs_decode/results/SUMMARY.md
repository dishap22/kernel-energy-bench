# Final L40S run (2026-10-31): energy knobs, SM count, decode

All 216 SM-sweep configs, 142 decode configs and all knob row-op checks passed. Energies below are TOTAL board energy (no idle subtraction) unless noted.
Row ops: fp16, 16384x4096. Attention: B4 H32 D64 S4096. Decode: B16 Hq32 Hkv8 D128 unless noted.

## 1. Memory-bound row ops (softmax, LayerNorm, add)
| setting | softmax mJ | time us | layernorm mJ | time us |
|---|---|---|---|---|
| default, native launch | 135.5 | 422 | 129.8 | 401 |
| default, 32 SMs persistent | 117.6 (-13%) | 338 (-20%) | 116.9 (-10%) | 344 (-14%) |
| 900 MHz, native | 98.6 (-27%) | 428 | 93.1 (-28%) | 406 |
| 900 MHz, 64 SMs persistent | 86.4 (-36%) | 351 (-17%) | 85.8 (-34%) | 349 (-13%) |

- Fewer SMs does NOT lower power by itself (348 W at 32 SMs vs 321 W native at default). The gain is bandwidth: a persistent kernel on 32-64 SMs reaches 765-795 GB/s vs 636 native and 716 on all 142 SMs (less DRAM contention). So it is faster AND cheaper, no root needed.
- Power limit vs clock lock (knobs run, softmax): pl250 -6% at +0% time; pl200 -14% at +13% time; lock 900 -20% at +1% time. Clock lock wins.
- Fused residual add + LayerNorm: 206.7 mJ / 788 us vs add + LN separately 255.3 mJ / 918 us -> -19% energy, -14% time (default clock); -17% at 900 MHz. Fused + 900 MHz vs unfused default: -33%.

## 2. Compute-bound attention prefill (A9, torch flash)
| setting | A9 total mJ | A9 time us | flash total mJ | flash time us |
|---|---|---|---|---|
| default | 1400 | 4045 | 1158 | 3320 |
| power limit 300 W | 1487 (+6%) | 4995 | 1229 (+6%) | 4107 |
| power limit 200 W | 1717 (+23%) | 8513 | 1379 (+19%) | 6897 |
| power limit 150 W | 1996 (+43%) | 13280 | 1598 (+38%) | 10638 |
| lock 900 MHz | 1520 (+9%) | 5813 | 1253 (+8%) | 5212 |
- Every knob raises TOTAL energy for attention: the GPU's ~70-90 W static/idle draw is paid for longer. (Idle-subtracted "net" energy drops slightly, which is where the earlier "-7% at 900 MHz" came from; that saving is eaten by static power.) Keep attention at default clocks.

## 3. Decode attention ladder (memory-bound)
L=16384, default clock: D0 unfused 1436 mJ (247 GB/s) -> D1 fused warp 640 -> D2 16-B loads 467 -> D4 GQA 434 mJ (836 GB/s, 97% of the 864 GB/s peak).
- Decode hits the power cap too: D2 drops to ~2160 MHz at 350 W while memory-bound.
- Clock: D4 L=16k at 1500 MHz 327 mJ (-25%) for +1% time; at 900 MHz 320 mJ (-26%) for +6% time.
- B=1, L=32k: split-KV/GQA (D3/D4) vs no split (D2): 179-236 us vs 1794 us, 65 mJ vs 294 mJ (-78%).
- Fewer SMs does not help decode (all 142 SMs best at every clock).
- MHA (Hkv=32): all fused rungs ~845 GB/s, ~332 pJ/B; unfused D0 1.5x more energy.

## 4. Practical limits
- Memory clock: L40S only allows 9001 or 405 MHz -> no memory-clock knob.
- Clock change via nvidia-smi: 46 ms -> per-kernel switching impossible; per-phase switching (prefill vs decode phases lasting seconds) is fine.

## Recommended settings
- Prefill / attention / compute-bound: default clocks, fastest kernel.
- Decode, softmax, LayerNorm, residual adds: lock 1500 MHz (decode, ~0% slowdown) or 900 MHz (row ops, ~1%), fuse add+LN, persistent launch on 32-64 SMs.
- Serving: switch clock per phase (prefill default, decode 1500 MHz) -> about -25% decode energy for ~1% time.
