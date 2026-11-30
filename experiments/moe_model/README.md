# A real MoE model: energy per token, routing's share, real router logits

Everything else in this repo measures kernels on their own, with random inputs. This folder runs a real
Hugging Face MoE model on real text, to answer three questions:

1. **Does the energy model's clock policy hold up end to end?** On the transformer layer, `scripts/energy_model.py`
   picked 900 MHz for decode (−24.7% energy) and 1800 MHz for prefill. Here: joules per token and latency of a
   real model, at fixed clocks and at a per-phase clock, plus how long a clock switch takes.
2. **How much of a real MoE model's energy is routing?** This puts the routing ladder (R0–R6) in context: our
   R6 routes 51× cheaper than PyTorch, but what is that worth per forward pass?
3. **Do the routing kernels behave the same on real router logits?** The whole study used `randn` logits.
   Real routers might be peaked, and their values are bf16.

Two models were run (results below):
- **IBM Granite 3.0 1B-A400M** (`ibm-granite/granite-3.0-1b-a400m-base`, the default): 1.3 B parameters,
  400 M active per token, 24 MoE layers, 32 experts, top-8 (the same k our kernels use from 32 experts up).
  A 5.5 GB download.
- **OLMoE-1B-7B** (`allenai/OLMoE-1B-7B-0924`): 6.9 B parameters, 1.3 B active, 16 MoE layers, 64 experts
  (the study's central expert count), top-8. A 14 GB download.

Any Hugging Face MoE causal LM works with `--model`: the scripts find the MoE blocks by class name and print what
they found.

## Setup (once, on the server)

```bash
cd ~/kernel-energy-bench
uv pip install "transformers>=4.45" datasets     # into the repo's venv; not in pyproject (only this folder needs them)
uv run python -m scripts.build_kernels            # the MoE kernels, for routing_share and real_logits
mkdir -p experiments/moe_model/results            # for the logs below
```

The first run downloads the model to the Hugging Face cache and wikitext-2 (~1 MB, the prompts). On a small home
disk, point the cache elsewhere first (`export HF_HOME=/scratch/$USER/hf`).

## Run (in tmux, nothing else on the GPU)

```bash
uv run python experiments/moe_model/serve_energy.py --settings default --mixes chat:8x256x32 --repeats 1 --soak 0   # ~2 min smoke test
uv run python experiments/moe_model/serve_energy.py          2>&1 | tee experiments/moe_model/results/serve.log    # ~20 min, sudo
uv run python experiments/moe_model/routing_share.py         2>&1 | tee experiments/moe_model/results/routing.log  # ~5 min
uv run python experiments/moe_model/real_logits.py dump      2>&1 | tee experiments/moe_model/results/dump.log     # ~1 min
uv run python experiments/moe_model/real_logits.py ladder    2>&1 | tee experiments/moe_model/results/ladder.log   # ~30 min
```

Or, after the smoke test, all four in order (one log per step, ~1.5–2 h per model): `bash experiments/moe_model/run_all.sh`.
For Granite and then OLMoE (64 experts, the study's central expert count; a 14 GB download, so check `df -h ~`):
`MODELS="ibm-granite/granite-3.0-1b-a400m-base allenai/OLMoE-1B-7B-0924" bash experiments/moe_model/run_all.sh`.

`serve_energy.py` locks clocks with `sudo -n nvidia-smi` and always resets them (keb's `GpuSettings`), even on
Ctrl+C. After a `kill -9`: `sudo nvidia-smi -rgc`. Each script prints a summary table at the end; the CSVs go to
`results/`. The dumped logits go to `data/` (not in git).

### The energy model's end-to-end test: pick the serving clock from profiles

Can `scripts/energy_model.py`, which has never seen these models, pick their serving clock from profiles alone?
Measured (below): 1800 MHz is best and 900 MHz decode doesn't pay, unlike the synthetic layer, where it picked 900.

On the GPU server (no sudo; ~1–1.5 h for both models, 12 profiles; nothing else on the GPU):

```bash
export PATH=/usr/local/cuda-13.1/bin:$PATH
SMOKE=1 bash experiments/moe_model/profile_phases.sh                                         # one profile: works? how long?
bash experiments/moe_model/profile_phases.sh 2>&1 | tee experiments/moe_model/results/profile_phases.log
```

Then anywhere (numpy only): `python experiments/moe_model/predict_serve.py`.

- `profile_phases.sh` runs Nsight Compute on one prefill and one decode step (at the middle of the generation) of
  each `serve_energy.py` mix, with the same prompts and calls, and only the counters the energy model needs. It is
  resumable (a profile already done is skipped), and `MODELS=` / `JOBS=` pick a subset. Each profile is compacted to
  `results/profiles/<model>_<phase>_<mix>.csv` (one row per distinct kernel); ncu's raw output stays in `data/ncu/`.
- `predict_serve.py` predicts every kernel at each clock with the main fit and sums them. Eager Hugging Face makes
  part of each step the GPU waiting on Python, which a sum over kernels misses, so each kernel takes max(c, its GPU
  time), with one CPU cost per launch c fitted to the time measured at default clocks only; while waiting, the GPU
  draws the model's idle power P0(f). Every locked-clock number is then a prediction. It prints, per model:
  predicted vs measured energy and time per phase and clock, the whole request batch against default clocks, and
  the cheapest clock per mix (measured, the model's pick, the regret), each also without the CPU term.

## What each script measures

| Script | Measures | Output |
|---|---|---|
| `serve_energy.py` | Request mixes B × P × G (B sequences, P prompt tokens of real text, G generated tokens, greedy): `prompt` 16×2048×16, `chat` 32×512×128, `gen` 32×128×512. For each, prefill and decode energy and time at `default`, 1800, 1500, 1200 and 900 MHz, and per phase: `1800/900` and `default/900` (prefill clock / decode clock). Per-phase runs switch the clock between phases, and each switch is timed. Settings are shuffled each round, 3 rounds | `serve_<model>_<run>.csv`: one row per (mix, setting, round, phase). Summary: energy and latency per request batch vs default, J per prompt token, J per generated token, switch time |
| `routing_share.py` | One MoE layer (the middle one), on the hidden states it really sees in a 32×512 prefill and a 32-sequence decode step. The whole model, the MoE block, the router, the router's linear layer alone, and routing (top-k + softmax) on its real logits: PyTorch both ways, and our R5 / R6 | `routing_share_<model>_<run>.csv`. Summary: each part's share of a forward pass, and the saving if PyTorch's routing were swapped for our kernel |
| `real_logits.py dump` | Router logits from every MoE layer for 32k tokens of real text | `data/router_logits_<model>.pt`, plus how peaked they are (top-1 probability, top-k mass, entropy) next to random logits |
| `real_logits.py ladder` | The routing ladder (same variants as the clock sweeps, same harness: CUDA graphs, heat soak, 3 rounds) at 256 MB and 16 MB, E = the model's experts, on random logits, random logits with the real mean and spread, and real logits (also, with `--inputs`: random logits rounded to bf16, and real logits with their low bits filled) | `ladder_<input>_<model>_<run>.csv` in the study's format. Summary: energy per variant on each input, as a change from random |
| `profile_phases.sh` / `.py` | Nsight Compute counters (bytes, L2, instructions by pipe, shared memory, tensor ops, busy shares, clock, duration) of every kernel of one prefill and one decode step per mix | `profiles/<model>_<phase>_<mix>.csv` |
| `predict_serve.py` | The energy model's predictions from those profiles, against `serve_energy.py`'s measurements | `predict_serve.csv`, and the tables it prints |

## Results (L40S, Nov 29 2026, `run_all.sh` on both models)

Files: `results/serve_*.csv`, `routing_share_*.csv`, `ladder_*.csv`, and one log per step.

### 1. Serving energy: one clock lock at 1800 MHz wins; low decode clocks do not

Energy per request batch and latency, against default clocks (3 rounds, medians):

| Mix (B×P×G) | Setting | Granite energy | Granite latency | OLMoE energy | OLMoE latency |
|---|---|---:|---:|---:|---:|
| prompt 16×2048×16 | 1800 | **−16.1%** | +7.0% | −8.5% | +6.8% |
| | 1200 | −9.4% | +24.7% | −9.4% | +23.5% |
| | 900 | +0.6% | +45.3% | −4.5% | +42.9% |
| | 1800/900 | −8.7% | +26.9% | −10.1% | +19.7% |
| chat 32×512×128 | 1800 | **−13.2%** | +11.9% | **−14.9%** | +13.5% |
| | 1200 | −1.7% | +40.4% | −9.4% | +35.6% |
| | 900 | +6.3% | +68.0% | −2.8% | +58.0% |
| | 1800/900 | +5.3% | +65.1% | −4.4% | +54.2% |
| gen 32×128×512 | 1800 | **−16.1%** | +8.3% | **−14.0%** | +15.9% |
| | 1200 | −6.7% | +35.8% | −7.8% | +40.7% |
| | 900 | +2.6% | +63.3% | +0.6% | +66.2% |
| | 1800/900 | +2.0% | +62.9% | +0.3% | +65.8% |

(1500 MHz and `default/900` are in the logs; neither beats 1800.)

- **1800 MHz is the best single setting on every mix but OLMoE's prompt mix**, saving 13–16% for 7–16% more
  latency. There, 1200 MHz and `1800/900` are within a point or two, which is inside that mix's noise: it generates
  only 16 tokens, and its decode energy varies ±15% between rounds. 1800 MHz is where the energy model puts the
  voltage step (above 2100 MHz, energy per operation rises steeply; below 1800 there is little left to save).
- **900 MHz for decode, the energy model's pick for the synthetic 7B layer (−24.7%), does not carry over.** Decode
  at 900 MHz costs about as much energy as default, for +58–68% latency. The reason is what decode waits on. At
  batch 32 with top-8, every expert is touched in every step, so each step reads all the weights. Granite reads
  2.7 GB in 19 ms per step at default clocks (about 140 GB/s), and OLMoE reads 13.8 GB in 31 ms (about 450 GB/s).
  The L40S peak is 864 GB/s. Neither is DRAM-bound: eager Hugging Face runs many small per-expert kernels, whose
  time follows the SM clock. The synthetic layer's decode GEMMs streamed weights near peak bandwidth, so there the
  clock was free to drop.
- **The more memory-bound model loses less at low clocks.** At 900 MHz, OLMoE (450 GB/s) changes by −4.5% to +0.6%,
  while Granite (140 GB/s) changes by +0.6% to +6.3%. The right decode clock depends on how memory-bound that
  model's decode is, which is what the energy model measures from profiles; a fixed rule ("decode at a low clock")
  would be wrong for both models here.
- **Switching clocks per phase costs about 0.1 s per request** (two switches of about 50 ms). With no gain from
  900 MHz decode, `1800/900` is worse than a plain 1800 lock. Per-phase clocks only pay with separate GPUs per phase.
- **Decode dominates per token.** Prefill costs 3.4–4.5 mJ per prompt token on Granite and 7.9–9.4 mJ on OLMoE;
  decode at batch 32 costs 87–117 mJ per generated token on Granite and 205–269 mJ on OLMoE (25–30× more). Batch
  size moves decode energy more than the clock does.

### 2. Routing is under 1% of a forward pass

Each part's share of one forward pass (part energy × MoE layers / model energy):

| Model | Phase | MoE blocks | Router (linear + routing) | Routing, cheapest PyTorch | Routing, our best kernel | Saving if swapped |
|---|---|---:|---:|---:|---:|---:|
| Granite | prefill | 75.1% | 0.7% | 0.36% | 0.06% (R6) | 0.30% |
| Granite | decode | 51.9% | 2.0% | 0.95% | 0.31% (R6) | 0.64% |
| OLMoE | prefill | 60.8% | 0.4% | 0.18% | 0.04% (R5) | 0.14% |
| OLMoE | decode | 67.9% | 0.6% | 0.26% | 0.08% (R6) | 0.18% |

- Our kernels route 5–6× cheaper than PyTorch's cheapest path in prefill (16k tokens) and about 3× cheaper in decode
  (32 tokens, where a launch costs more than the work). The 51× of the clock sweeps is at 256 MB of logits; a real
  batch's logits are a few MB at most.
- Because routing is so small a share, swapping it saves at most 0.64% of the model's energy. The MoE blocks
  (52–75%) are where the energy goes, and almost all of it is the expert MLPs. The routing study's kernels are the
  right design, but the lever for real models is expert compute and dispatch.

### 3. Real router logits: about 5% less power per unit of work, which becomes about 11% under the power cap

Neither model's router is peaked. Top-8 probability mass is 0.59 on Granite (random: 0.61) and 0.41 on OLMoE
(random: 0.43); means and spreads are close to `randn` (Granite −0.18 and 1.16, OLMoE −1.26 and 1.04). So
`random_scaled` (random logits with the real mean and spread) is almost the same as random, and it measures the same:
within ±2.3% on all our kernels. Real logits do differ, in energy, time and clock:

At 256 MB (DRAM-sized, run at the 350 W cap), real logits against random:

| Kernel | Granite energy | time | SM clock | OLMoE energy | time | SM clock |
|---|---:|---:|---:|---:|---:|---:|
| R5_group_vec4 | −12.3% | −10.9% | +12.0% | −11.7% | −10.4% | +12.0% |
| R4_group_row | −11.0% | −11.6% | +12.5% | −11.7% | −11.2% | +12.9% |
| R3_warp_row | −9.1% | −8.6% | +9.5% | −9.1% | −8.8% | +9.5% |
| R2_reg_topk | −2.2% | −2.7% | +4.3% | +0.1% | −0.6% | +9.1% |
| R6_fp16_io | −2.9% | −2.5% | +2.7% | −1.4% | −2.3% | +2.2% |

Where nothing hits the cap (16 MB, R0–R2, held at 2520 MHz the whole time), the time is unchanged and power drops
by 3–6% (OLMoE: R2 −5.0%, R1 −4.6%, R0 −3.8%; Granite: R2 −5.7%, R1 −2.9%).

- **The mechanism is the cap governor.** Real logits draw about 5% less power for the same work. Uncapped, that is
  a 5% energy saving at the same speed. At the cap, power is pinned at 350 W, so the GPU spends the headroom on a
  higher clock instead (+9–13%), and the kernel finishes 9–12% sooner at the same power. This is exactly the
  energy model's cap governor (run clock = the clock where predicted power meets the cap) acting on data-dependent
  power.
- **The cause is the bits, not the values.** The model computes logits in bf16, so as fp32 every value has its low
  16 bits zero. Two control inputs separate the bits from the values (`results/bits_*.log`; all four inputs rerun in
  one session, Nov 29):
  - `random_bf16`: random logits (real mean and spread) rounded to bf16, so random values with real's zero low bits;
  - `real_fullbits`: real logits with their low 16 bits filled with random bits, so real values (each within one bf16
    step) with random's bits.

  Energy per call against random, same session:

  | Kernel, shape | Granite: random_bf16 / real / real_fullbits | OLMoE: random_bf16 / real / real_fullbits |
  |---|---|---|
  | R5_group_vec4, 256 MB | −12.0% / −10.2% / −0.1% | −11.7% / −9.1% / −0.9% |
  | R4_group_row, 256 MB | −9.7% / −10.0% / +0.5% | −10.6% / −11.3% / −0.6% |
  | R3_warp_row, 256 MB | −9.4% / −8.6% / +0.5% | −9.1% / −9.1% / +0.9% |
  | R2_reg_topk, 256 MB | −1.8% / −3.9% / +0.5% | −0.5% / −0.8% / +0.7% |
  | R6_fp16_io, 256 MB | −2.7% / −3.7% / +0.4% | −1.2% / −1.8% / +0.1% |
  | R2_reg_topk, 16 MB | −5.8% / −6.6% / −0.5% | −7.5% / −6.0% / +2.2% |
  | R4_group_row, 16 MB | −4.2% / −4.0% / −0.1% | −3.8% / −3.6% / −0.2% |

  Random values with zero low bits save as much as real logits, kernel by kernel, and real values with random low
  bits save nothing (within ±2%). The mechanism is unchanged: at the cap, random_bf16 and real both run 11–13% faster
  at the same 350 W (R4, R5 at 256 MB); uncapped (R2 at 16 MB, 2520 MHz), both draw 6–8% less power at the same time (random_bf16 on Granite: 5.6%).
  Fewer bits toggle as data moves through DRAM, L2 and registers, so the same work costs less power. R6 reads fp16
  (only 3 of 10 mantissa bits stay zero after converting from bf16) and gains only 1–4%. R2 at 256 MB gains clock but
  little time, so there it is limited by something that does not follow the clock.
- **So any routing input that was bf16 is about 10% cheaper to route through fp32 DRAM traffic than random fp32
  benchmarks say**, whatever the model; nothing about this depends on the router's learned values.
- **PyTorch's logit-then-top-k path is the exception, and for it the values do matter:** real_fullbits keeps its saving
  (−5% to −9%, with random bits), and random_scaled and random_bf16 shift it with OLMoE's mean of −1.26 (−9% to −13%),
  in time, not power. Its top-k does data-dependent work; ours do the same work whatever the values (their time
  doesn't move with real_fullbits).
- **The ranking does not change.** On real logits our best kernel is still 4.5–6× cheaper than PyTorch's cheapest at
  256 MB and 6.5–8× at 16 MB. Benchmarks on random fp32 logits overstate routing energy on a real model's logits by up to 12%.

### 4. The energy model on real serving: prefill right, decode's slowdown missed, so it picks a clock too low

`predict_serve.py` on the 12 profiles (`results/profiles/`, Nov 30; output `results/predict_serve.csv`). The energy
model's main fit has never seen these models; the only serving number it uses is each phase's time at default clocks
(to fit the CPU cost per launch), so every locked-clock number below is a prediction.

**Per phase** (energy and time per prefill call or decode step, predicted vs measured):

| | Prefill, all clocks | Decode, default and 1800 MHz | Decode, 900 MHz |
|---|---|---|---|
| Energy | +1% to +18% (median about +7%) | −7% to +10% | −12% to −33% |
| Time | 0% to +14% | −10% to +2% | −20% to −30% |

- **Prefill is predicted well at every clock.** It runs too long by a similar amount at every clock: ncu's
  `gpu__time_duration` includes a few microseconds of launch overhead per kernel, and a prefill is about 3,200–3,500
  launches. So the profiled kernels add up to 1–11% more than a real prefill takes at default clocks.
- **Decode's power is right, but its slowdown at low clocks is missed.** From default to 900 MHz, a decode step slows
  1.70× on Granite (chat: 19.4 → 32.9 ms) and 1.59× on OLMoE (33.8 → 53.7 ms); the model predicts 1.23× and 1.16×. Power
  at 900 MHz is right (Granite chat: about 124 W predicted, 114 W measured), so the energy error is the time error.
- **Why:** a decode step is about 3,000 kernels averaging 6 µs (Granite) to 11 µs (OLMoE). Kernels that short are mostly
  fixed latencies counted in SM cycles (launching blocks, waiting on each memory round trip), so they slow down with
  the clock. The time model knows only bandwidth and busy shares, and those short kernels read as neither DRAM- nor
  SM-bound, so it lets them run almost as fast at 900 MHz. It is the same gap as the 32-SM and fp8 decode kernels in the
  kernel-energy-bench check (`experiments/profiling/README.md`).
- **The CPU-launch term hardly matters here:** Granite's decode is 85–90% GPU-busy at default clocks (about 4–5 µs of
  CPU per launch fitted), OLMoE's is fully GPU-bound, and prefill is GPU-bound for both.

**Picking the clock** (whole request batch: prefill + G−1 decode steps):

| Model, mix | Measured best | Model's pick | Measured saving of the pick vs default | Best saving | Regret |
|---|---|---|---:|---:|---:|
| Granite, prompt | 1800 | 1500 | −7.2% | −16.1% | 10.5% |
| Granite, chat | 1800 | 1500 | −7.8% | −13.2% | 6.2% |
| Granite, gen | 1800 | 1200 | −6.7% | −16.1% | 11.2% |
| OLMoE, prompt | 1200 | 1500 | −8.5% | −9.4% | 1.0% |
| OLMoE, chat | 1800 | 1200 | −9.4% | −14.9% | 6.4% |
| OLMoE, gen | 1800 | 1200 | −7.8% | −14.0% | 7.2% |

- **The model's picks still save 7–9% against default clocks,** but they leave 1–11 points on the table, because the
  missed decode slowdown makes lower clocks look cheaper than they are (it predicts 900 MHz saves 10–24%; measured, 900
  costs between −4.5% and +6.3%).
- **It never picks 900 MHz,** unlike on the synthetic layer, so it does see that these models' decode isn't the
  DRAM-bound decode of a 7B layer. But it doesn't see far enough: it puts the best clock at 1200–1500, not 1800.
- **What would fix it:** a time term for short, latency-bound kernels that scales with the clock. It would need
  counters the profiles don't have yet (e.g. achieved occupancy, cycles per kernel), or a fixed per-kernel latency
  fitted on held-out data.

## Caveats

- **Eager Hugging Face, not a serving engine.** Decode launches every kernel from Python, so a small model's
  decode is partly launch-bound (the GPU waits on the CPU). That is how `model.generate` runs; vLLM or
  TensorRT-LLM would use CUDA graphs and fused kernels. Each row records power and clock, so it's clear which
  regime a run was in.
- **Per-phase clocks** here switch the whole GPU's clock between phases. In disaggregated serving (prefill and
  decode on different GPUs) each GPU would just stay at its own clock, with no switching. The measured switch
  time shows what switching costs on one GPU.
- **Routing share** is measured part by part, each part alone, so shares can add up to a little more or less than
  100%. The saving from our kernel is an upper bound: Granite's router also sorts tokens by expert for dispatch,
  which stays.
- **Real logits are bf16 values** (the model runs in bf16), stored as fp32, so some rows have exact ties. The
  correctness check accepts a tied expert.
