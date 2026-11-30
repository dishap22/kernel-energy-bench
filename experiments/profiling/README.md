# Softmax profiling run on the L40S

> **Update (24 Oct):** the team repo now has `scripts/profile.py` and `scripts/profile_report.py`, which cover everything `profile_l40s.sh` does and more, keyed to the energy CSVs. Use those instead. `predict_clock.py` still applies, and it reads their `results/NVIDIA_L40S/profile_softmax_main.csv` directly.

The goal is to turn the L40S energy results into explanations for Eval 1. The energy runs show *what* happened. This run adds Nsight Compute counters for *why*: bytes actually moved, L2 traffic, instructions, occupancy, stall reasons, and which kernel PyTorch launches.

Nothing in kernel-energy-bench changes. The scripts only import its built kernels (`build/libkeb_softmax.so`).

## Files

| File | What it does |
|---|---|
| `ncu_one.py` | Launches one variant at one shape. It warms up 20 calls, then profiles exactly one call (cudaProfilerStart/Stop), using the same `randn` seed-0 input as the energy runs |
| `profile_l40s.sh` | Runs `ncu --set full` over every case below and exports one CSV per case. Re-running skips finished cases |
| `summarize_ncu.py` | Merges the CSVs into `reports/summary.csv` and prints one table per shape |

## Running it (one slot, ~45 min)

```bash
# on the server, with nothing else on the GPU and no energy run going
mkdir -p ~/prof && cp ncu_one.py profile_l40s.sh summarize_ncu.py ~/prof/
cd ~/kernel-energy-bench && git pull && uv run python -m scripts.build_kernels   # library must match the code
tmux new -s prof
cd ~/prof && QUICK=1 ./profile_l40s.sh      # ~2 min smoke test; check reports/summary.txt looks sane
rm -rf reports && ./profile_l40s.sh         # full run: phase A, then phase B
```

- `KEB_REPO` defaults to `~/kernel-energy-bench`, and `PY` defaults to its `.venv/bin/python`. Set them if your paths differ.
- Phase B locks the SM clock using the same passwordless `sudo nvidia-smi` rule as the clock sweep, and resets it on exit or Ctrl+C. After a `kill -9`, reset by hand with `sudo nvidia-smi -rgc`. `PHASES=A` skips phase B.
- If a column comes out `-`, the metric name differs on your ncu version. Check it with `ncu --query-metrics | grep -i <name>`. The `.ncu-rep` files hold everything, so you can also open them in the Nsight Compute GUI.
- The summary's `sm_mhz` column shows the clock each launch actually ran at. Check that the phase B rows equal the requested lock.

## What gets profiled

**Phase A, default clocks:** all 11 variants (torch, torch_fp16, S0 to S8) × the 8 shapes of the DRAM and L2 runs. That is 84 launches, with S6 skipped at N ≥ 16384.

**Phase B, SM clock locked at 2100 and 900 MHz:** torch, torch_fp16, S2, S3, S7 and S8 at 16384×4096 and 128×32768. These are the cases behind claims D3 to D6.

## What each result answers

| Open question (guide claim) | Look at | Reading |
|---|---|---|
| **P1.** Why is S8 cheaper than torch_fp16 at 128×32768, even at equal clocks? (C, D5) | phase A and B at 128×32768: `l2_x`, `inst_M`, `grid`, `occ_%` | If `l2_x` is higher for torch, it makes more passes. If `inst_M` is higher, it does more arithmetic. If torch's grid uses more SMs, the cause is parallelism. Check 256×16384 as the contrast, since that shape has no swap |
| **D3.** Why does torch_fp16 need the clock when S8 doesn't? | phase B at 16384×4096: `sm_%`, `dram_%`, `inst_M` | If torch_fp16's `sm_%` climbs and `dram_%` falls at 900 MHz, it has become SM-bound, which would explain the slowdown |
| **P1b / D4.** Why is S2 4% cheaper than S3 at the same speed? | phase B at 16384×4096: `inst_M`, `stalls`, `sm_%` | More instructions or shuffle work in S3 means more dynamic power for the same time |
| **P2.** Which kernel does PyTorch actually run? | "PyTorch kernels" list at the end of `summary.txt` | Kernel name, grid and block for every shape. You need this to describe the baseline honestly |
| **P3 / A6.** Do the block kernels lose 20 to 30% bandwidth on long DRAM rows because they read twice? | phase A at 4096×16384 and 2048×32768: `dram_x` for S2/S3/S4 vs torch | About 1.5× or more for S2 to S4 against about 1.0× for torch confirms the double read. The RTX PRO 5000 showed 1.43× at N=32768 |
| **P4 / B5.** Where is S3's second read served from? | phase A at 65536×1024 and 1024×4096: `dram_x`, `l2_x`, `l2_hit` for S3 vs S6 | S3 should show `dram_x` ≈ 1 but `l2_x` ≈ 2 (second pass hits L2). S6 should show both ≈ 1 |
| **Eval 1 slide 4 (profiler column)** | `dram_%` vs `sm_%` for each variant at one DRAM shape and one L2 shape, plus `stalls` | This is the roofline position. Optimised kernels should sit near the DRAM roof (about 90%) in the DRAM regime. S0/S1 should be stall-bound (long_scoreboard, uncoalesced). L2 shapes should be closer to the SM roof |

## Caveats

- Each profiled launch is replayed about 40 times under ncu. **Time and energy from this run are meaningless.** Use `time_us` only to compare variants within the same phase.
- `--clock-control none` profiles at the real clock, matching the energy runs. A single launch never hits the power cap, though, so phase A clocks may be higher than in the capped energy windows.
- `--cache-control none` keeps L2 shapes in L2 between replay passes, as in the energy windows. For 256 MB shapes it makes no difference.
- I couldn't run this here, because this machine has no GPU or ncu. I syntax-checked the scripts and tested the summarizer on a mock ncu CSV. Use `QUICK=1` first.

## Stretch goal: predict the energy-optimal clock from one profile

`predict_clock.py` tests one idea. A single ncu profile at the default clock says how much of a kernel's time scales with the SM clock and how much doesn't. If that's right, it predicts the clock where energy is lowest, with no clock sweep needed.

**The model:**
- From one phase A profile, `d = dram_%` is the part that ignores the SM clock, and `c = max(sm_%, l2_%)` is the part that scales with it (L2 runs on the core clock).
- Predicted time at clock f is `max(d, c·f0/f)` (roofline: the two overlap) or `d + c·f0/f` (serial: they don't).
- The knee `f* = f0·c/d` is the clock below which slowing down starts to cost time.
- Power vs clock comes from one calibration kernel (torch at 16384×4096 by default). Energy is power × time, and the predicted optimum is the cheapest of the five locked clocks.
- The calibration kernel is left out of the score.

**The test:** the L40S clock sweep (`results/NVIDIA_L40S/softmax_clocks.csv`) already measured every variant at 16384×4096 and 128×32768 at 2100, 1800, 1500, 1200 and 900 MHz. That gives about 20 (shape, variant) cases to score. For each case the script reports:
- whether the predicted optimum matches the measured one
- the energy you'd lose by trusting the prediction (regret)
- how well it predicts the whole time-vs-clock curve

```bash
python3 predict_clock.py reports/summary.csv ~/kernel-energy-bench/results/NVIDIA_L40S/softmax_clocks.csv
```

**What the sweep already shows (measured optimum among the locked clocks):**
- 16384×4096: S2 to S8 and torch are lowest at 900 MHz (time flat), torch_fp16 at 2100, S0/S1 at 2100.
- 128×32768: every variant is lowest at 2100.

So the model has to tell these groups apart from counters alone. That is the claim: *energy-optimal DVFS for a kernel can be read off one profile*.

**A free extra check:** phase B profiles the same kernels at 2100 and 900 MHz. If the model is right, `sm_%` there should scale as `c·f0/f`, up to the knee.

The script was first tested only on made-up profile numbers against the real sweep, to check the plumbing.

### Results on the L40S

Scored against the committed profiles and clock sweeps. Each run writes one row per (shape, variant) to `results/NVIDIA_L40S/clock_prediction_<workload>.csv`:

```bash
python experiments/profiling/predict_clock.py results/NVIDIA_L40S/profile_softmax_main.csv results/NVIDIA_L40S/softmax_clocks.csv --out results/NVIDIA_L40S/clock_prediction_softmax.csv
python experiments/profiling/predict_clock.py results/NVIDIA_L40S/profile_layernorm_main.csv results/NVIDIA_L40S/layernorm_clocks.csv --out results/NVIDIA_L40S/clock_prediction_layernorm.csv
python experiments/profiling/predict_clock.py results/NVIDIA_L40S/profile_moe_main.csv results/NVIDIA_L40S/moe_clocks.csv --calib torch@1048576x64 --out results/NVIDIA_L40S/clock_prediction_moe.csv
# the later sweeps at the other expert counts, each calibrated on its own DRAM shape
python experiments/profiling/predict_clock.py results/NVIDIA_L40S/profile_moe_main.csv results/NVIDIA_L40S/moe_clocks_e8.csv --calib torch@8388608x8 --out results/NVIDIA_L40S/clock_prediction_moe_e8.csv
python experiments/profiling/predict_clock.py results/NVIDIA_L40S/profile_moe_main.csv results/NVIDIA_L40S/moe_clocks_e16.csv --calib torch@4194304x16 --out results/NVIDIA_L40S/clock_prediction_moe_e16.csv
python experiments/profiling/predict_clock.py results/NVIDIA_L40S/profile_moe_main.csv results/NVIDIA_L40S/moe_clocks_e256.csv --calib torch@262144x256 --out results/NVIDIA_L40S/clock_prediction_moe_e256.csv
```

MoE has no 16384×4096 shape, so it calibrates on its own torch baseline at 1048576×64. Only `time_s` in the profile CSVs has the nanosecond unit bug, and this script doesn't read it.

| Workload | Cases | Roofline: optimum right | Serial: optimum right | Median energy regret | Worst regret (roofline) | Median time error (roofline) |
|---|---:|---:|---:|---:|---:|---:|
| Softmax | 20 | 19 | 13 | 0.0% | 21.6% | 5.9% |
| LayerNorm | 11 | 11 | 7 | 0.0% | 0.0% | 6.7% |
| MoE routing (64 experts) | 21 | 17 | 16 | 0.0% | 15.5% | 4.0% |
| MoE routing (8 experts) | 21 | 19 | 19 | 0.0% | 0.4% | 1.9% |
| MoE routing (16 experts) | 21 | 15 | 17 | 0.0% | 4.8% | 3.4% |
| MoE routing (256 experts) | 21 | 17 | 16 | 0.0% | 6.6% | 1.7% |

- Softmax + LayerNorm: the roofline model picks the energy-optimal clock in 30 of 31 cases (Eval 2, "Predicting the best clock"). The miss is torch_fp16 at 16384×4096: predicted 900 MHz, measured 2100 MHz, 21.6% more energy.
- MoE: three of the four misses (R3, R5, R6 at 1048576×64) cost 2.1% or less. The real miss is R2_reg_topk, which waits on DRAM latency: its time barely changes with the clock even though DRAM is only ~60% busy, so the model predicts 2100 MHz instead of 900 MHz (15.5% more energy).
- MoE at 8, 16 and 256 experts was swept after the model was designed, so it is a test on new data: the roofline form picks the best clock in 51 of 63 cases, and trusting it never costs more than 6.6% energy. At 8 experts (DRAM-bound) its two misses cost 0.4% or less. The largest miss is again R2_reg_topk, at 256 experts (predicted 2100 MHz, measured 900 MHz, 6.6%); at 16 experts R0–R2 and R6 miss by 1.4–4.8%.
- So the model's one failure mode is kernels that wait on DRAM latency rather than bandwidth: `dram_%` says they aren't memory-bound, but their time doesn't depend on the SM clock either.
- The roofline form beats the serial form on most workloads, so DRAM and SM time mostly overlap. The exception is 16 experts (15 vs 17 right), where the serial form's misses cost more (worst 14.4%).

## Energy model: energy at any clock from one profile

`predict_clock.py` ranks clocks, but its energy numbers aren't real: it borrows power from one calibration kernel, and it ignores the power cap. `scripts/energy_model.py` (repo root) predicts the energy itself, in joules, for any kernel at any clock setting, including when the 350 W cap lowers the clock. It needs only the kernel's profile, with no clock sweep and no calibration kernel.

```bash
uv run python -m scripts.energy_model --out results/NVIDIA_L40S/energy_model.csv
```

**The model.** Counts in a profile (bytes moved, instructions) don't depend on the clock, so one profile is enough:
- **Time** at clock f: the roofline form above. T(f) = T_prof · max(d, c·f_prof/f) / max(d, c), where f_prof is the clock the profile ran at.
- **Power**, built from the kernel's own work:
  - P(f) = P0(f) + e_DRAM·DRAM B/s + g(f)·(e_L2·L2 B/s + Σ e_class·rate_class)
  - Each class has its own cost: FMA-pipe instructions, XU instructions (`exp`, `rsqrt`), other instructions, shared-memory accesses, tensor-core FLOPs.
  - P0(f) is the power of the GPU just being on (static plus clock tree).
  - g(f) is how the energy of each operation grows with clock, which follows voltage. Both are piecewise linear in f.
  - DRAM has its own clock and voltage, so its cost doesn't scale with g.
- **The cap**: the GPU runs at the requested clock (max boost, 2520 MHz, for "default") unless P(f) > 350 W. Then the firmware lowers the clock until P = 350 W. So the run clock is the lock, or the clock where P(f) = 350 W, whichever is lower.
- **Energy** = P × T at the run clock.

The costs are fitted on uncapped rows only, since a capped row's power is just the cap. The data is 1,325 measured (kernel, clock) rows from seven workloads; 361 of them are capped. Two harnesses measured them:
- **kernel-energy-bench (keb):**
  - softmax, LayerNorm and MoE (`results/NVIDIA_L40S/`);
  - the team's rerun (`experiments/final_results/l40s_keb/`): attention (A0–A10, cuDNN, flash, D=64 and 128), decode attention (D0–D7 and PyTorch, all SMs and 32 SMs), the whole transformer layer, and softmax at three block sizes.
- **Our own C++ benchmarks:**
  - attention (`experiments/attention/results/day2/`);
  - conv (`experiments/conv/`);
  - every kernel of the transformer layer (`experiments/transformer_layer/results/`): cuBLAS GEMMs on tensor cores, prefill and decode attention, and row ops, each measured alone at every clock.

Each comes with its own ncu profile (keb's `scripts/profile.py` for the keb data). The rerun's rows join their workload, so leaving out attention leaves out both harnesses' attention; decode attention is a workload of its own. `--no-keb` fits without the rerun, as before it existed (compared below).

**Fitted costs** (all workloads, at 2100 MHz):

| DRAM | L2 | FMA inst | other inst | XU inst | shared memory | tensor core | P0 at 900 / 2100 / 2520 MHz | g at 900 / 2100 / 2520 MHz |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 145 pJ/B | 32 pJ/B | 260 pJ/warp inst | 176 pJ/warp inst | ~0 | 301 pJ/access | 0.71 pJ/FLOP | 70 / 88 / 128 W | 1.05 / 1.00 / 1.36 |

- **Shared memory is the biggest per-operation cost.** The earlier fit (`scripts/profile_report.py`) had no shared-memory term, and that is most of why it came out 44% too low on attention. Attention and conv move most of their data through shared memory; the row ops barely use it.
- **The energy of each operation barely changes from 900 to 2100 MHz.** It rises about a third only at the 2520 MHz boost clock, so the voltage increase is above 2100 MHz. That is why locking at 2100 saves energy on kernels that boost past it (the MoE and row-op L2 results). Below 2100, lowering the clock saves only the static and clock-tree power (P0, 88 → 70 W).
- **XU instructions** fit at about 0. XU work is small next to the rest and moves with the other instruction counts, so the fit can't separate its cost.

**The test: leave one workload out.** Fit on the other six workloads, then predict every setting of the held-out one, capped or not. The layer runs one attention kernel per phase (A9 or A10d in prefill, D4, D6 or D7 in decode), which the attention and decode workloads also contain at other sizes. So holding out attention also holds out the layer's prefill attention (and the rerun's whole prefill layers, whose attention can't be split off), holding out decode does the same for the decode phase, and holding out the layer holds out those attention and decode kernels (`overlaps` in the script). Medians of |error|, with the 90th percentile in brackets. "Old fit" is the same model with one instruction class and no shared memory, like `profile_report.py`. The last column splits the energy error between the earlier data (row ops in keb, the rest in our own harness) and the keb rerun:

| Held out | Power at measured time and clock: new / old fit | Energy from the profile alone | Time from the profile | Cap predicted right | Best locked clock right | Worst regret | Energy: earlier / rerun rows |
|---|---:|---:|---:|---:|---:|---:|---|
| Softmax | 5.3% / 5.5% | 4.5% (24%) | 2.2% | 96% | 20/21 | 21.6% | 4.9% / 2.6% |
| LayerNorm | 9.2% / 7.9% | 8.1% (26%) | 2.1% | 97% | 12/12 | 0.0% | earlier only |
| MoE | 7.3% / 15.2% | 6.4% (18%) | 3.6% | 95% | 73/88 | 15.5% | earlier only |
| Conv | 8.0% / 19.9% | 9.3% (20%) | 2.7% | 82% | 5/10 | 3.8% | earlier only |
| Attention | 5.5% / 17.3% | 12.1% (19%) | 7.0% | 91% | 13/26 | 10.3% | 7.6% / 17.2% |
| Transformer layer | 5.8% / 5.3% | 11.9% (22%) | 13.0% | 88% | 12/21 | 24.7% | 12.7% / 7.8% |
| Decode attention | 8.4% / 8.1% | 8.2% (33%) | 2.1% | 96% | 3/9 | 43.2% | rerun only |

- **Energy for a workload the model never saw comes out within 5–12%** (median), and the model gets right whether a kernel will hit the cap 82–97% of the time.
- **The per-class model matters most where the work isn't just streaming.** On attention and conv it is 2–3× more accurate than the old fit. On the row ops and decode, which are mostly DRAM traffic, the two are about equal.
- **Attention's 12.1% is mostly the rerun's rows:** nearly all of them ran at default clocks, throttled by the cap, which is the model's weak spot (17.2%; the own harness's attention rows, mostly at locked clocks, are 7.6%).
- **Holding out the overlapping kernels costs about a point** (attention 10.7% → 12.1%, layer 11.1% → 11.9%, decode 7.6% → 8.2%). So the layer's attention steps were helping a little, not carrying the result.
- **Decode attention is right on the full GPU and wrong on 32 SMs and with the fp8 cache** (regret up to 43%): a time-model gap, below.
- **Tensor-core cost needed a second tensor-core workload.** With attention as the only one, held out it came out at 17.7% energy error with the cap right 73% of the time, because the model priced tensor-core work at 0. With the layer's GEMMs in training, the cap is right 91% of the time. Holding out one attention setting at a time (sequence length × causal, own harness; the rerun's attention left out of those fits) gives a tensor cost of 0.63–0.71 pJ/FLOP in every fold, and 2.0–11.0% energy error.
- **Picking the best clock per kernel** is about as good as `predict_clock.py`, without its calibration kernel. The two worst row-op misses are the same as before: torch_fp16 softmax (21.6%) and R2_reg_topk (15.5%).

**Where it errs on the layer** (`results/NVIDIA_L40S/energy_model.csv`, workload `layer`, source `own`):
- **Decode kernels** (GEMMs at batch 16, decode attention) are predicted 10–20% too high in energy, even though their time is right. The model over-prices power for kernels that stream weights or the KV cache from DRAM at about 95% of peak.
- **Prefill GEMMs at the cap** come out about 10–15% low. The model puts their capped clock at about 1295 MHz, but they measured about 1170.
- **Prefill row ops** (64–128 MB, about the L2 size) are 13–37% faster in the profile than inside the layer runs. The single profiled launch moved fewer DRAM bytes than the minimum, so some of its data was still in L2. Hence the layer's 11.2% time error.

### Using it: picking clocks for a transformer layer from profiles alone

Fit on the six other workloads, so the model has never seen any layer data (neither harness's), nor the layer's attention kernels at any size. It predicts the energy of every layer kernel at every clock from the layer's profiles. Then it picks the clocks: one clock for the whole layer, or the cheapest clock per kernel.

The table shows the measured saving of the model's picks, next to the best possible pick from the measurements. All savings are relative to default clocks; whole-layer numbers are the sum of each kernel measured alone (own harness; the keb rerun has the whole layer only).

| Phase | One clock: model's pick | One clock: best measured | Clock per kernel: model's picks | Clock per kernel: best measured |
|---|---|---|---|---|
| Decode | 900 MHz: −24.7% energy, +7.0% time | the same (900 MHz) | −25.3% energy, +4.2% time | −25.8% energy, +2.1% time |
| Prefill | 1800 MHz: −7.6% energy, −5.3% time | 1200 MHz: −9.6% energy, −4.4% time | −5.5% energy, −3.3% time | −10.1% energy, −6.7% time |

- **Decode:** from one profile per kernel, the model finds the same clock as the full 6-clock sweep and gets 98% of the best per-kernel saving.
- **Prefill:** the model leaves about 2 points (one clock) to 4.6 points (per kernel) on the table. The reason is something it doesn't model: **locking the clock makes the capped GEMMs faster**. At 2100–1500 MHz locks, prefill time drops 3.5–6.5% against default, while the model predicts no change. Under the cap at default the firmware keeps adjusting the clock, and a fixed lock seems to run more efficiently at about the same average clock.

### Using it: predicting a power limit

A power limit (`nvidia-smi -pl`) is the knob data centres use to fit GPUs into a power budget. In the model it is just the cap: the GPU lowers its clock until the kernel's power fits under the limit instead of 350 W. Nothing else changes, and **no power-limited run was used for fitting**.

The test data is the transformer layer at 350, 300, 250 and 200 W (`experiments/transformer_layer/scripts/run_power_limits.sh`, default clocks, native setting). It covers every kernel alone, and the whole layer back to back. All four limits were measured in one session, because the default-clock rows of the earlier clock sweep don't compare cleanly: the row ops ran up to about 30% slower there, at the same clock. There is also attention A9 at 150–300 W, from `experiments/energy_knobs_decode/results/knobs/`.

**Measured, whole layer, against 350 W:**

| Limit | Prefill | Decode |
|---|---|---|
| 300 W | +11.6% energy, +29.5% time | +2.9% energy, +0.0% time |
| 250 W | +20.7% energy, +66.9% time | **−13.2% energy, +0.5% time** |
| 200 W | +31.7% energy, +128% time | −20.7% energy, +14.7% time |

- **For prefill, every power limit costs both energy and time.** Its GEMMs and attention are already at the 350 W cap, so a lower limit drags their clock down: 1220–1580 → 910–1170 MHz at 300 W, about 500–700 at 200 W. Time grows about as fast as the clock falls, but power falls more slowly, because the static and memory power stay. So energy per operation rises. Locking the clock has the opposite effect: 1200 MHz cut prefill energy by 9.6% (above). A lock keeps the GEMMs near 1100–1200 MHz without the firmware's throttling; a power limit pushes them far below that.
- **For decode, 250 W is a free saving:** 13% less energy for 0.5% more time. Its weight-streaming GEMMs drop from 2520 to about 1130–1400 MHz, and they are memory-bound, so the clock doesn't matter. 300 W does nothing: decode only draws about 290 W. 200 W saves more but costs time, because decode attention and the GEMMs then drop to about 500–600 MHz.
- **One GPU-wide limit can't suit both phases:** 250 W saves 13% on decode and costs 21% on prefill. It fits disaggregated serving (prefill and decode on different GPUs, each with its own limit), not one GPU doing both. Even for decode, locking the clock does better than limiting power: 900 MHz saved 24.7% (above), against 13–21% here.
- Between the limit runs, the small row-op and decode kernels vary by up to about ±7% in energy even where their clock didn't change. Treat smaller differences as noise.

**The model vs the measurements** (sum of each kernel alone; "unseen" = fitted without that workload; `scripts/energy_model.py`, section 5):

| Kernels | Limit | Measured | Predicted (unseen) | Clock: measured / predicted |
|---|---:|---|---|---|
| Layer, prefill | 300 W | +17.0% energy, +31.7% time | +2.4% energy, +18.8% time | 1091 / 1214 MHz |
| Layer, prefill | 250 W | +25.0% energy, +67.6% time | +5.9% energy, +47.3% time | 828 / 902 MHz |
| Layer, prefill | 200 W | +38.5% energy, +131.5% time | +16.8% energy, +103.1% time | 568 / 635 MHz |
| Layer, decode | 300 W | +1.2% energy, +0.1% time | −7.5% energy, +0.0% time | 2475 / 2349 MHz |
| Layer, decode | 250 W | −12.5% energy, +1.2% time | −21.7% energy, +1.4% time | 2031 / 1007 MHz |
| Layer, decode | 200 W | −14.0% energy, +22.1% time | −14.9% energy, +35.1% time | 588 / 504 MHz |
| Attention A9, N=4096 | 300 W | +6.2% energy, +23.4% time | +3.3% energy, +20.5% time | 1038 / 1281 MHz |
| Attention A9, N=4096 | 250 W | +13.2% energy, +57.9% time | +8.2% energy, +51.5% time | 800 / 1019 MHz |
| Attention A9, N=4096 | 200 W | +22.6% energy, +110.4% time | +18.9% energy, +108.0% time | 618 / 742 MHz |
| Attention A9, N=4096 | 150 W | +42.5% energy, +228.3% time | +45.3% energy, +239.1% time | 388 / 455 MHz |

- **The direction is right everywhere:** limits cost energy on prefill and attention, and save it on decode. The model also gets right which limits leave decode's time untouched (300 and 250 W) and which don't (200 W).
- **It understates the prefill penalty by 15–22 points.** It puts the throttled clock 70–120 MHz too high, so the kernels finish too soon in the prediction. This is the same gap as at 350 W: the model under-prices the GEMMs' power at the cap by 10–15%.
- **It overstates decode's saving at 250 W:** −21.7% vs −12.5%, and a clock of 1007 MHz where the GPU stayed at 2031. It over-prices decode's power by 10–20% (above), so it thinks the limit binds harder than it does.
- **For attention it is within 3–5 points at every limit,** but its throttled clock comes out 70–240 MHz too high, so the per-kernel energy error is 10–15% (2–8% once attention is in the fit, the "all" column of section 5).

### Check: the team's rerun in kernel-energy-bench

Attention, decode attention, the whole layer and softmax were measured again inside kernel-energy-bench's own
harness (`experiments/final_results/l40s_keb/`, 25 Nov), with Nsight Compute profiles from keb's `scripts/profile.py`.
The main fit above includes it (`load_keb`). Section 6 of `scripts/energy_model.py` also predicts it with a model
fitted without it: a test on another harness, with kernels that model hasn't seen (A10, cuDNN and flash attention,
D=128, all of decode).

**The two harnesses agree, so both can go into one fit.** Matched kernels (attention D64, non-causal, both runs throttled by the
cap: the own harness at a 2100 MHz lock, keb at default) are within 0–1.3% on energy and 20 MHz on clock:

| Kernel | Own harness | kernel-energy-bench | Energy, keb vs own |
|---|---|---|---:|
| A9, 4×4096 | 352 W, 1185 MHz, 1537 mJ | 349 W, 1204 MHz, 1517 mJ | −1.3% |
| A8, 4×4096 | 353 W, 1220 MHz, 1665 mJ | 351 W, 1238 MHz, 1665 mJ | +0.0% |
| A9, 4×1024 | 347 W, 1400 MHz, 90.7 mJ | 350 W, 1421 MHz, 90.5 mJ | −0.2% |

The profiles differ in one definition: keb counts every FMA-pipe instruction, while the attention profiles here counted
FFMA only (4× fewer on A9). Swapping in the own profile's counts for A9 at N=1024 moves its predicted power by 7 points;
at N=4096, by 1 point.

**Predicting the rerun** with a model fitted without it (the row ops and our own harness's attention, conv and layer;
|errors|, median, with the 90th percentile in brackets):

| Stage | Rows (capped) | Power, measured time + clock | Energy, from profile | Bias | Best clock right | Regret median / worst |
|---|---:|---:|---:|---:|---:|---:|
| Softmax, block sizes | 20 (15) | 2.7% (4.8%) | 2.4% (5.0%) | −2.4% | | |
| Attention D64 ladder, default clocks | 17 (17) | 8.8% (10.9%) | 8.9% (11.1%) | −8.9% | | |
| Attention, causal and D128, default clocks | 16 (16) | 11.2% (12.9%) | 14.2% (16.6%) | −14.2% | | |
| Attention D128 causal, clock sweep | 20 (15) | 9.7% (12.0%) | 11.4% (14.1%) | −11.4% | 2/4 | 0.5% / 2.1% |
| Decode attention, default clocks | 13 (8) | 2.5% (12.0%) | 3.2% (11.8%) | −3.2% | | |
| Decode attention, clock sweep | 54 (4) | 6.9% (17.7%) | 9.8% (37.6%) | −6.0% | 3/9 | 20.6% / 43.2% |
| Whole layer, default clocks | 6 (3) | 9.3% (12.3%) | 14.1% (15.2%) | −14.1% | | |
| Whole layer, clock sweep | 16 (4) | 3.4% (10.9%) | 4.6% (12.6%) | −4.6% | 3/4 | 0.0% / 1.4% |

- **Unseen kernels and an unseen harness are predicted about as well as the held-out workloads above:** softmax and
  decode at default clocks to about 3%, the whole layer's clock sweep to 5%. Picking the clock for attention and the
  whole layer costs at most 2.1% over the best.
- **Attention is under-predicted by 9–14% (a model gap, not a harness one).** Almost every row runs throttled by the
  cap at default clocks. The model under-prices power there on the own harness too (−7.7% median over its capped
  attention rows, against −1.4% uncapped), and D=128 adds a few points. Same gap as the prefill GEMMs at the cap.
- **Decode is right on the full GPU** (D4, D6 and PyTorch: 900 MHz, as on the layer) **and wrong in two cases, both in
  the time model:**
  - **Kernels confined to 32 SMs** (`/sms32`, regret 39–43%). From 2520 to 900 MHz, D4 on 32 SMs slows 2.3×, but its
    profile reads DRAM-bound (71% DRAM, 10% SM busy, averaged over all 142 SMs). Only 32 SMs issue memory requests, so
    their clock limits how many are in flight. The model predicts no slowdown and picks 900 MHz; 2100 is best.
  - **fp8 KV cache** (D5, D7, regret 16–21%): 92% DRAM busy at default, yet 1.8× slower at 900 MHz. Its SM pipes read
    28% busy, which the model takes as room to spare down to about 800 MHz; something that follows the clock (likely
    each warp's chain of load, dequantize, compute) sets the time well before that.
  - Both are time-model gaps: the roofline time model only knows the DRAM and SM busy shares, not a kernel held back by
    how many memory requests its warps keep in flight (R2_reg_topk below is the mirror case). The power model is not
    the problem here: at the measured time and clock it is within 1–15% for these rows.

**With and without the rerun in the fit** (`python -m scripts.energy_model --no-keb` gives the fit before the rerun
existed, as reported in earlier evaluations). The rerun adds 162 rows, 25 tensor-core kernels (A10, cuDNN, flash,
D=128, the whole layer) and decode attention as a seventh workload.

| | Without the rerun | With it (main fit) |
|---|---:|---:|
| Costs at 2100 MHz: FMA / other / shared memory | 243 / 178 / 322 pJ | 260 / 176 / 301 pJ |
| Tensor cores / DRAM / L2 | 0.67 pJ/FLOP / 145 / 33 pJ/B | 0.71 pJ/FLOP / 145 / 32 pJ/B |
| Held out, energy error (median): softmax | 4.8% | 4.5% (earlier 4.9%, rerun 2.6%) |
| LayerNorm / MoE / conv | 8.2% / 6.3% / 9.7% | 8.1% / 6.4% / 9.3% |
| Attention | 7.2% | 12.1% (earlier 7.6%, rerun 17.2%) |
| Layer | 12.0% | 11.9% (earlier 12.7%, rerun 7.8%) |
| Decode attention (new) | – | 8.2% (90th pct 33.0%), best clock 3/9 |
| Layer prefill, clock per kernel picked by the model | −6.7% energy | −5.5% (best −10.1%) |
| Power limits, attention A9, energy error unseen / all | 4.8–10.5% / 2.9–8.4% | 9.8–15.4% / 1.9–8.3% |

(Both columns hold out the overlapping attention kernels, as above.)

- **The costs barely move** (by 0–8%) with 14% more rows from another harness and 25 new tensor-core kernels. The
  fit is not an artifact of one harness or one set of kernels.
- **Held-out errors stay within a point** for every workload but attention. Attention looks worse only because the
  rerun's attention rows are nearly all throttled by the cap, the model's known weak spot (17.2% on them; the own
  harness's rows stay at 7.6%, against 7.2% without the rerun).
- **Decode attention predicts at 8.2% held out,** but its clock picks are wrong for the 32-SM and fp8 kernels, for the
  time-model reason above.
- **No conclusion changes:** the layer's one-clock picks are the same (1800 MHz for prefill, 900 for decode), the
  per-kernel prefill picks save 5.5% instead of 6.7%, and the power-limit directions are the same.
- **A fit on keb data alone** (the row ops and the rerun, no own-harness data) was tried and is worse: held-out MoE
  15%, LayerNorm 12%, attention 37%. The rerun has only 75 rows not throttled by the cap (its attention at default
  clocks is nearly all throttled), so with attention held out the model learns almost nothing about tensor cores. The
  own harness's clock sweeps are what pin the per-class costs down.

**Known gaps:**
- **Kernels that wait on DRAM latency** (R2_reg_topk) look SM-bound to the time model, as in `predict_clock.py`. Fixing it from the issue-active and stall counters made the time model worse (median error 6.5% vs 4.6% over the row-op sweeps), so it isn't in.
- **Throttling under the cap** at default clocks is less efficient than a fixed lock (prefill above). The cap model assumes the GPU settles at one clock.
- **Profile time** is taken from one launch, so for data about the size of L2 it can be faster than inside a real run (prefill row ops).
- **The clocks between the knots** (900, 1200, …, 2100, 2520 MHz) are interpolated linearly. Nothing was measured between 2100 and 2520 MHz except unlocked kernels.
