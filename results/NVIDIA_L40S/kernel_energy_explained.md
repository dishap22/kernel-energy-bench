# What the profiles say about energy: kernel by kernel (L40S)

This joins the Nsight Compute profiles (`profile_*.csv`) with the energy runs
(`softmax_*.csv`, `layernorm_*.csv`, 5 rounds each) to answer two questions:

1. For each kernel, which counters explain its time, power and energy?
2. When an optimisation made a kernel faster, did it also make it cheaper?

Data: energy runs at commit `dea7fd1` (medians of 5 rounds); profiles at `ee19d3e`
with ncu 2025.4.1, 3 profiled calls per config, caches not flushed, clocks not
touched by ncu. Counts (bytes, instructions) are per call. "Locked" means the SM
clock was fixed with `nvidia-smi -lgc`, so the power cap never applied. Percent
changes are "new variant vs old variant", so −20% energy means 20% cheaper.

> **Known bug, already fixed:** in the committed `profile_*.csv` files the
> `time_s` column (and every rate derived from it) is in nanoseconds, not seconds:
> ncu 2025 writes the unit as `ns`, which `scripts/profile.py` didn't recognise.
> Byte, instruction, clock and occupancy columns are correct. Everything below
> uses the corrected times; regenerate the CSVs on the server with
> `uv run python -m scripts.profile --rebuild main clocks blocks rows wss`.

---

## 1. Where the joules go

Fitting average power against the profiled activity rates
(bytes and instructions per call ÷ time per call from the energy run):

```
power = P_static + e_DRAM × DRAM bytes/s + e_L2 × L2 bytes/s + e_inst × thread instructions/s
```

| SM clock | rows | P_static | e_DRAM | e_L2 | e_inst | power error (median / worst) |
|---|---:|---:|---:|---:|---:|---|
| 900 MHz (locked) | 27 | 69 W | 150 pJ/B | 21 pJ/B | 7.2 pJ | 2.3% / 13% |
| 1500 MHz (locked) | 27 | 74 W | 153 pJ/B | 25 pJ/B | 6.6 pJ | 2.3% / 11% |
| 2100 MHz (locked) | 27 | 80 W | 155 pJ/B | 28 pJ/B | 6.8 pJ | 2.8% / 11% |
| default, uncapped rows (2520 MHz) | 72 | 121 W | 167 pJ/B | 41 pJ/B | 8.0 pJ | 2.0% / 7% |

(`python -m scripts.profile_report` prints this table for every clock.)

- Only uncapped rows are used. A capped row's energy is 350 W × time, so it
  can't say anything about the counters.
- The three kernels with uncoalesced loads (S0, S1, L0: 32 sectors per load
  request, against 2–16 for every other kernel) are left out. The model
  over-predicts their power when only 1–16 SMs have work (the rest of the chip
  idles below `P_static`), and under-predicts it when their scattered loads hit
  DRAM. For every other kernel, at every clock and shape, power is predicted
  within 2–3% (median).
- Every DRAM byte also crosses L2, so a byte from DRAM costs about
  150 + 25 ≈ 175 pJ, against about 25 pJ for a byte served from L2.
- One thread-instruction costs about 7 pJ, so one warp instruction costs about
  220 pJ. That hardly changes with clock, but static power does: 69 W at 900 MHz,
  121 W at 2520 MHz, because the top clocks need a higher voltage.

**Check by hand.** L3 and L2 (layernorm, 16384×4096, locked 1500 MHz) take the
same time and move the same bytes. L3 runs 18.8 fewer thread-instructions per
element: 18.8 × 67.1 M elements × 6.6 pJ = 8.3 mJ predicted, against
163.4 − 154.2 = 9.2 mJ measured.

**Breakdown at 1500 MHz** (model terms as % of energy; the model matches the
measured energy within 3% for all of these except S8 at 128×32768, where it's 10% high):

| shape | variant | time (µs) | energy (mJ) | static | DRAM | L2 | instructions | thread-inst / element |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| softmax 16384×4096 | S8_fp16_io | 345 | 95.4 | 26% | 41% | 9% | 24% | 51.8 |
| | torch_fp16 | 388 | 112.0 | 26% | 37% | 6% | 31% | 75.2 |
| | S7_fastmath | 689 | 175.0 | 29% | 46% | 11% | 13% | 52.5 |
| | S3_block_shfl | 692 | 188.8 | 28% | 44% | 11% | 18% | 73.4 |
| softmax 128×32768 | S8_fp16_io | 14.2 | 2.26 | 42% | 2% | 18% | 37% | 33.5 |
| | torch_fp16 | 12.9 | 2.66 | 36% | 2% | 16% | 46% | 43.6 |
| layernorm 16384×4096 | L3_block_vec4 | 691 | 154.2 | 32% | 51% | 13% | 4% | 13.5 |
| | L2_block_shfl | 690 | 163.4 | 31% | 49% | 12% | 9% | 32.3 |

So there are three levers, and the counters show which one each optimisation
pulled:

- **Finish sooner.** This saves static energy, about 30% of the total for
  DRAM-bound kernels and 35–55% for L2-resident ones.
- **Move fewer bytes.** DRAM bytes are the biggest single item in DRAM-bound runs.
- **Execute fewer instructions.** Instructions are 4–46% of the energy, and when
  data is in L2 they can be the biggest single item.

---

## 2. Did faster mean cheaper?

Each optimisation step, over every shape and clock it was measured at (8 shapes at
default clocks plus 2 shapes × 6 clock settings). A difference counts only if
it's bigger than 2% and bigger than the spread of the 5 rounds.

| step | faster + cheaper | same speed, cheaper | slower but cheaper | tie | same speed, costlier | slower + costlier | faster but costlier |
|---|---:|---:|---:|---:|---:|---:|---:|
| S0 → S1 (online softmax) | 20 | | | | | | |
| S1 → S2 (block per row) | 20 | | | | | | |
| S2 → S3 (warp shuffles) | 1 | | | 14 | 4 | 1 | |
| S3 → S4 (float4) | 10 | | | 10 | | | |
| S3 → S5 (warp per row) | 1 | | | 1 | | 18 | |
| S3 → S6 (row in smem) | 1 | | | 9 | | | |
| S3 → S7 (fast exp) | 10 | 8 | | 2 | | | |
| S7 → S8 (fp16 I/O) | 20 | | | | | | |
| torch → S7 | 5 | | 6 | 4 | 1 | 4 | |
| torch_fp16 → S8 | 5 | 3 | 6 | 1 | | 5 | |
| torch → torch_fp16 | 20 | | | | | | |
| L0 → L1 (block per row) | 20 | | | | | | |
| L1 → L2 (warp shuffles) | 2 | 1 | | 17 | | | |
| L2 → L3 (float4) | 10 | 10 | | | | | |
| torch → L3 | 15 | 5 | | | | | |
| torch → torch_fp16 (layernorm) | 20 | | | | | | |
| torch_fp16 → L3 (fp16 vs fp32) | 7 | | | 1 | | 11 | 1 |

**Answer.** Within each precision, no optimisation in either ladder ever made a
kernel faster *and* more expensive. Making a kernel faster never increased its
energy. But the energy gain is often not the speed gain, in three ways:

1. **Same speed, cheaper (27 cases).** Once a kernel is DRAM-bound,
   cutting instructions doesn't change its time but does cut its power by about
   7 pJ per thread-instruction saved. S7 vs S3 (−7 to −8% energy at locked
   clocks), L3 vs L2 (−3 to −6%), L3 vs torch (−7 to −10%), and S2 vs S3 in the
   other direction (S3 +4%). At default settings the power cap hides most of
   these: when both kernels are capped, energy is 350 W × time, and the times
   are equal.
2. **Slower but cheaper (12 cases).** Every one is at 128×32768, plus one at
   16384×4096 / 2100 MHz: S7 vs torch, and S8 vs torch_fp16. Our kernel launches
   128 blocks of 256 threads (16% occupancy), PyTorch launches 128 blocks of 1024
   threads (62–65%). PyTorch finishes sooner because it has 4× the warps in
   flight, but it executes 17–23% more instructions per element, so at locked
   clocks it draws 20–26% more power. That more than cancels its 5–17% speed advantage
   (section 3, S8).
3. **Faster but costlier (1 case, across precisions).** At 256×16384, fp32 L3 is
   23% faster than torch_fp16, but uses 3% more energy. It moves 2× the bytes
   and draws 34% more power (343 vs 256 W).

**When the energy saving is bigger than the time saving,** look for fewer
instructions or fewer bytes at the same time. **When it's smaller,** look for
more SMs or warps becoming busy, which raises power. For example, S1 → S2 is
79–99.7% faster but only 73–99% cheaper, because power rises 20–198% once all
142 SMs have work.

---

## 3. Softmax, kernel by kernel

Thread-instructions per element and the DRAM/L2 traffic multiples are from the
profiles. "×min" means traffic divided by the minimum: input read once plus
output written once.

### S0_naive — one thread per row, three passes
- **Counters.** Loads aren't coalesced: 32 sectors per request, of which only
  12.5% of the bytes are used. DRAM traffic is 2.0× min, L2 traffic 5.5–6.8× min.
  Only ⌈M/256⌉ blocks exist, so 1–16 SMs have work at the L2 shapes (8–30%
  occupancy). 40 thread-instructions per element, issue active 1–6%.
- **Energy.** Lowest power of any softmax kernel (116–280 W), but 4–14× the energy of
  the fast kernels. At 128×32768 the model puts 99% of its energy in static
  power: the GPU is on and almost idle for 8 ms. Low power is not low energy.

### S1_online — online softmax, two passes
- **vs S0.** +19% instructions (the online update's extra `exp`), but −25% DRAM
  bytes (2.0 → 1.5× min) and −9% L2 bytes. 15–24% faster, 16–21% cheaper, power
  within ±4%.
- **Energy.** With power flat, energy follows time almost exactly. Fewer
  passes help even though there's more arithmetic, because this kernel is
  limited by memory latency, not arithmetic.

### S2_block_smem — block per row, shared-memory tree
- **vs S1.** Coalesced loads: L2 bytes −70% (5.0 → 1.5× min). All 142 SMs have
  work, occupancy 87–96%. 79–99.7% faster, 73–99% cheaper.
- **Energy.** Power rises 20–198% because the whole chip is now busy, so the
  energy gain is a bit smaller than the speed gain. At DRAM shapes it reaches
  90% of peak DRAM bandwidth, and at default clocks it's capped at most shapes.

### S3_block_shfl — warp-shuffle reduction
- **vs S2, counters.** It doesn't save instructions, it adds them: +4% at
  N = 32768, +8.5% at 16384, +30% at 4096, +80% at 1024. The shuffle all-reduce
  combines (max, sum) pairs, and every combine computes two `expf`. All 32 lanes
  do this 5 times, then again for the cross-warp step. S2's tree uses fewer
  threads at each level.
- **Energy, DRAM-bound (16384×4096).** Same time (692 µs). Equal energy at
  default (both capped: 242.2 vs 242.3 mJ), but S3 costs +3.6 to +4.7% at every
  locked clock (power +4–5%, about 12 W). This is claim D4 in the guide,
  explained: S3 runs 30% more instructions per element (73.4 vs 56.6).
- **Short rows in L2 (4096×1024).** The extra instructions make S3
  instruction-bound: issue active 89% vs 66%, and capped at 1952 MHz. It's 41%
  slower and 41% costlier. At 1024×4096 it's 12% faster and 10% cheaper than S2
  (fewer barrier stalls).

### S4_block_vec4 — float4 loads
- **vs S3.** −7 to −21% instructions, same bytes. In L2 it's 5–33% faster and
  5–21% cheaper. When DRAM-bound the time doesn't change and energy drops only
  1.2–1.8% (within noise).

### S5_warp_per_row — one warp per row
- **Rows of 4096 or more.** It reads each row twice, and with up to 48 rows per
  SM in flight (6 blocks × 8 warps) the second read misses L2. At N = 4096 and
  16384, DRAM traffic is 1.41–1.50× min, against 0.995–1.105× for S3, and the L2
  hit rate is 33–39% vs 60–66%: 25–46% slower and 19–30% costlier, even though
  it runs 11–33% fewer instructions. At 32768 S3 misses too (1.42×), so the gap
  shrinks to 12% slower and 10% costlier.
- **128×32768.** Only 16 blocks, so 16 SMs: 7.4× slower, 3.8× the energy, 90%
  of it static.
- **4096×1024.** The one shape it suits: no block synchronisation and −63%
  instructions make it 35% faster and 35% cheaper than S3.
- **Energy.** Extra DRAM traffic and idle SMs both cost more than the
  instructions saved.

### S6_smem_cache — row kept in shared memory, one global read
- **vs S3.** L2 bytes −16 to −32%, DRAM bytes unchanged. S3's second read was
  already served from L2: S3's DRAM traffic is 0.995× min at 1024 and 4096. This
  confirms the guess in claim B5.
- **Energy, DRAM-bound.** 1.2–1.7% slower. At locked clocks 1.6–1.8% cheaper:
  the L2 bytes saved are worth about 25 pJ/B, less than the guide expected.
- **L2 shapes.** At 1024×4096, where L2 bandwidth is the limit, it's 9% faster
  and 9% cheaper.

### S7_fastmath — `__expf` and one reciprocal per row
- **vs S3, counters.** −24 to −32% instructions. At N ≥ 16384, XU (`exp`)
  instructions drop from about 5.1 to 3.2 per element, FMA from about 28 to 18.
- **Energy, DRAM-bound.** Same speed, 3–4% cheaper at default (where uncapped)
  and 7–8% cheaper at every locked clock (power −7 to −8%, about 20 W). At the
  three longer DRAM shapes it's the cheapest of our fp32 kernels, even where it's
  not the fastest.
- **L2 shapes.** 16–48% faster and 16–35% cheaper.

### S8_fp16_io — fp16 storage, fp32 math
- **vs S7, counters.** DRAM bytes −50 to −62%, L2 bytes −50 to −64%,
  instructions about the same. 35–61% faster, 34–55% cheaper, except at
  4096×1024 in L2 (3% faster, 4% cheaper; see the weak spot below).
- **Energy.** At DRAM shapes energy falls a little less than time (power +2 to
  +15%): the same instructions are squeezed into half the time.
- **Weak spot at N = 1024.** 123 thread-instructions per element against 38 for
  torch_fp16. With 256 threads per 1024-element row, each thread handles 4
  elements but still runs two full pair all-reduces. Issue active is 87% at
  4096×1024, and at 65536×1024 in the DRAM run it is capped down to 1418 MHz,
  9.8% slower and 8.9% costlier than torch_fp16. That's claim B6 explained: the
  per-row overhead is reduction instructions.

### torch — what PyTorch runs (claim P2)

| N | kernel | block | thread-inst / element | DRAM ×min | L2 ×min |
|---|---|---|---:|---:|---:|
| 1024 | `softmax_warp_forward` (one warp per row, row in registers) | 32×4 | 36 | 0.99 | 1.00 |
| 4096 | `cunn_SoftMaxForwardReg` (row in registers) | 1024 | 71 | 0.99 | 1.00 |
| 16384, 32768 | `cunn_SoftMaxForward<4>` (re-reads the row) | 1024 | 41–47 | 0.99 | 1.33–1.97 |

- **Long rows from DRAM (claim A6 confirmed).** Our block kernels' DRAM traffic
  is 1.11× min at N = 16384 and 1.42× at 32768, PyTorch's 0.99×. The difference
  is how many rows are in flight. Our 256-thread blocks reach 6 blocks per SM
  (~850 rows of up to 128 KB, more than the 96 MB L2), so the second read misses.
  PyTorch's 1024-thread blocks fit one per SM (142 rows, about 18 MB), so it hits
  L2. As a result S7 is 29–47% slower and 17–26% costlier than torch there. High
  occupancy hurts in this case.
- **65536×1024.** S7 takes the same time but uses 11.5% more energy: it runs
  3.2× the instructions (115 vs 36 per element), which pushes it into the cap
  while torch stays under it.
- **128×32768, locked clocks.** S7 is 11–17% slower but 7–12% cheaper: 17% fewer
  instructions and 6% fewer L2 bytes, with a quarter of the threads.

### torch_fp16

`softmax_warp_forward` at N = 1024, `cunn_SoftMaxForwardReg` at 4096,
`cunn_SoftMaxForwardSmem<8>` at 16384, `cunn_SoftMaxForward<8>` at 32768.

- **vs torch.** About half the bytes. 50–53% faster and 46–51% cheaper when
  DRAM-bound, 7–40% in L2.

### S8 vs torch_fp16 — claims C, D3 and D5 resolved

The guide's three candidate explanations for claim C, checked against the counters:

| explanation | counters | verdict |
|---|---|---|
| 1. PyTorch reads the data more often | torch_fp16 moves **fewer** L2 bytes (1.02 vs 1.08× min at 128×32768; 1.00 vs 1.37× at 16384×4096): it keeps the row on chip and reads it once | rejected |
| 2. PyTorch does more arithmetic | torch_fp16 executes 30% more thread-instructions per element (43.6 vs 33.5), 35% more XU (`exp`) and 37% more FMA | **supported** |
| 3. S8 leaves SMs idle and escapes the cap | Both launch 128 blocks on 128 SMs. torch_fp16 has 4× the threads per block (65% vs 16% occupancy), which makes it faster at 128 rows. In the rows profile, S8 becomes the faster of the two from 192 rows up (25 vs 34 µs at 512 rows), and its instruction advantage stays the same | explains why S8 is *slower* at 128 rows, not why it's cheaper |

So S8 is cheaper because it runs about 23% fewer instructions per element. At
128×32768 that shows up as 15–17% less energy at every locked clock, and 6–7%
at default (where torch_fp16 is capped).

- **16384×4096 (claim D3).** torch_fp16 needs 75 thread-instructions per element
  against S8's 52. At 1500 MHz and below, torch_fp16 becomes instruction-bound:
  issue active 51–55%, and DRAM bandwidth falls to 52–80% of peak. S8 still
  reaches 91% at 900 MHz (issue active 63%). The result:
  - at 900–1500 MHz, S8 is 11–42% faster and 15–30% cheaper;
  - at 2100 MHz, it's 3.4% slower and 8.9% cheaper;
  - at default (both capped), it's 4.4% slower and 4.2% costlier.
- **2048×32768 (DRAM).** S8 is 23% slower and 10% costlier: the rows-in-flight
  problem again (1.11× min DRAM traffic vs 0.97×).

---

## 4. LayerNorm, kernel by kernel

### L0_naive — one thread per row, three passes
- **Counters.** Same pattern as S0: 32 sectors per load request, DRAM traffic
  2.0× min, L2 traffic 5.5–6.7× min, 1–16 SMs busy at the L2 shapes.
  21 thread-instructions per element, half of S0's.
- **Energy.** Power is 111–285 W, and 53–99% of the energy is static.

### L1_block_smem — block per row, sum and sum of squares in one pass
- **vs L0.** L2 bytes −73%, DRAM bytes −29 to −54% at DRAM shapes. 79–99.7%
  faster and 76–99% cheaper.
- **Energy.** Power rises 14–183% as the chip fills, as for S2.

### L2_block_shfl — warp shuffles
- **vs L1, counters.** −7 to −37% instructions. This is the opposite of softmax's
  S3: layernorm's shuffles add plain floats, so there's no `exp` per combine.
- **Energy.** A tie when DRAM-bound (at 65536×1024 same speed and −3.8%
  energy). In L2 with short rows, 5–23% faster and equally cheaper.

### L3_block_vec4 — float4 loads and stores
- **vs L2, counters.** −37 to −70% instructions: 13.5 vs 32.3 thread-instructions
  per element at 4096, 8 vs 27 at 32768.
- **Energy, DRAM-bound.** The same speed (−1.4% to +2.6%), and 3–5% cheaper at
  default and 5–6% cheaper at every locked clock (about 13 W less). The
  instruction energy share falls from 9% to 4%.
- **L2 shapes.** 30–65% faster and 30–58% cheaper.

The cheapest fp32 layernorm kernel at every shape and clock.

### torch — `vectorized_layer_norm_kernel`, 128 threads (32×4) per row, at every shape
- **Counters.** 23–64 thread-instructions per element against L3's 8–32, and
  1.0–2.7 XU instructions per element against 0.04–1.25.
- **vs L3.** L3 is 2–52% faster (except at 65536×1024, where it's 2% slower) and
  6–36% cheaper everywhere.
- **4096×16384.** PyTorch's DRAM traffic is 1.45× min, L3's 1.13×: torch is 12%
  slower and 16% costlier.
- **128 rows.** One 128-thread block per row gives 8% occupancy, so PyTorch is
  slow there.

### torch_fp16
- **vs torch.** Half the bytes: 50–58% faster and 46–54% cheaper when DRAM-bound.
- **128×32768.** Only 11% faster but 25% cheaper: L2 bytes −60%, power −15%.

---

## 5. Summary

1. **Energy can be predicted from the counters.** For every coalesced kernel,
   power is about 69–121 W static (rising with clock), plus ~150 pJ per DRAM
   byte, ~25 pJ per L2 byte and ~7 pJ per thread-instruction. That's within 2–3%
   median at every clock.
2. **Making a kernel faster never made it costlier** (within one precision).
3. **Same speed, fewer instructions saves 3–8% energy when DRAM-bound.** Seen
   in S7 vs S3, L3 vs L2/torch, and S2 vs S3. The power cap hides this at default
   settings.
4. **The cases where the slower kernel was cheaper all come from instruction
   count.** S8 vs torch_fp16 and S7 vs torch: PyTorch runs 4× the threads per
   block, so it's faster with few rows, but it executes 17–31% more instructions
   per element.
5. **PyTorch wins long DRAM rows by controlling rows in flight.** Its 1024-thread
   blocks keep the second read in L2; our 256-thread blocks at full occupancy
   don't (A6).
6. **Explanations ruled out for claim C:**
   - extra passes over the data (PyTorch reads less, not more);
   - idle SMs (they explain the speed gap, not the energy gap).

## Caveats

- **Profiled kernels never hit the power cap.** They run alone at full clock
  under ncu. Profiled times agree with the energy runs to within about ±10%, and
  the analysis only uses counts from the profiles, never their times.
- **The fit leaves out S0, S1 and L0** (uncoalesced; see section 1). The numbers
  for those kernels are measured, not modelled.
- **"Static" means whatever doesn't scale with the counted activity:** leakage,
  memory refresh, fans and idle SMs. It's not true idle power, which hasn't been
  measured.
- **Synthetic N(0, 1) inputs and block size 256.** The block-size profiles
  (`profile_*_blocks.csv`) exist, but there's no energy run for them yet.
