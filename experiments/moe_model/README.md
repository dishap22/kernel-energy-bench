# A real MoE model: energy per token, routing's share, real router logits

Everything else in this repo measures kernels on their own, with random inputs. This folder runs a real
Hugging Face MoE model on real text, to answer three questions:

1. **Does the energy model's clock policy hold up end to end?** On the transformer layer, `scripts/energy_model.py`
   picked 900 MHz for decode (−24.7% energy) and 1800 MHz for prefill. Here: joules per token and latency of a
   real model, at fixed clocks and at a per-phase clock, plus how long a clock switch takes.
2. **How much of a real MoE model's energy is routing?** This puts the routing ladder (R0–R6) in context: our
   R6 routes 51× cheaper than PyTorch, but what is that worth per forward pass?
3. **Do the routing kernels behave the same on real router logits?** The whole study used `randn` logits.
   Real routers are peaked and correlated across tokens.

The model is **IBM Granite 3.0 1B-A400M** (`ibm-granite/granite-3.0-1b-a400m-base`): 1.3 B parameters,
400 M active per token, 32 experts, top-8 (the same k our kernels use from 32 experts up). It is about a 2.7 GB
download. Any Hugging Face MoE causal LM works with `--model` (for example `allenai/OLMoE-1B-7B-0924`, 64
experts): the scripts find the MoE blocks by class name and print what they found.

## Setup (once, on the server)

```bash
cd ~/kernel-energy-bench
uv pip install "transformers>=4.45" datasets     # into the repo's venv; not in pyproject (only this folder needs them)
uv run python -m scripts.build_kernels            # the MoE kernels, for routing_share and real_logits
mkdir -p experiments/moe_model/results            # for the logs below
```

The first run downloads the model to the Hugging Face cache (~2.7 GB) and wikitext-2 (~1 MB, the prompts).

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

## What each script measures

| Script | Measures | Output |
|---|---|---|
| `serve_energy.py` | Request mixes B × P × G (B sequences, P prompt tokens of real text, G generated tokens, greedy): `prompt` 16×2048×16, `chat` 32×512×128, `gen` 32×128×512. For each, prefill and decode energy and time at `default`, 1800, 1500, 1200 and 900 MHz, and per phase: `1800/900` and `default/900` (prefill clock / decode clock). Per-phase runs switch the clock between phases, and each switch is timed. Settings are shuffled each round, 3 rounds | `serve_<model>_<run>.csv`: one row per (mix, setting, round, phase). Summary: energy and latency per request batch vs default, J per prompt token, J per generated token, switch time |
| `routing_share.py` | One MoE layer (the middle one), on the hidden states it really sees in a 32×512 prefill and a 32-sequence decode step. The whole model, the MoE block, the router, the router's linear layer alone, and routing (top-k + softmax) on its real logits: PyTorch both ways, and our R5 / R6 | `routing_share_<model>_<run>.csv`. Summary: each part's share of a forward pass, and the saving if PyTorch's routing were swapped for our kernel |
| `real_logits.py dump` | Router logits from every MoE layer for 32k tokens of real text | `data/router_logits_<model>.pt`, plus how peaked they are (top-1 probability, top-k mass, entropy) next to random logits |
| `real_logits.py ladder` | The routing ladder (same variants as the clock sweeps, same harness: CUDA graphs, heat soak, 3 rounds) at 256 MB and 16 MB, E = 32, on random logits, random logits with the real mean and spread, and real logits | `ladder_<input>_<model>_<run>.csv` in the study's format. Summary: energy per variant on each input, as a change from random |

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
