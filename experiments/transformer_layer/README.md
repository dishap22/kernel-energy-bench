# block: energy of a whole transformer layer, kernel by kernel

One Llama-2-7B-sized layer (d=4096, 32 heads of 128, MHA, GELU MLP with 11008), fp16:

| phase | shape | kernels |
|---|---|---|
| prefill | 4 sequences x 2048 tokens, causal | LN, QKV GEMM, split heads, attention A9, merge heads, O GEMM, fused add+LN, up GEMM, GELU, down GEMM, add |
| decode | 16 sequences, 1 new token, KV cache 4096 | LN, QKV GEMM, KV append, decode attention D4, O GEMM, fused add+LN, up GEMM, GELU, down GEMM, add |

GEMMs are cuBLAS. Weights are random with the right sizes (energy depends on sizes, not values).

The question: the GPU sits at its 350 W cap, so how should energy be saved across a mix of compute-bound
(GEMM, prefill attention) and memory-bound (row ops, decode) kernels?
- **clock**: one locked SM clock for everything (run once per clock)
- **SM count per kernel**: each kernel on k SMs, either through a CUDA green context (works for any
  kernel, cuBLAS included) or our persistent one-block-per-SM launch ("pad", our kernels only).
  Changing it costs nothing at run time and needs no root.

Part 1 measures every kernel alone in every setting. Part 2 runs the whole layer back to back:
native, every kernel on k SMs, and "best": each kernel in its cheapest setting whose time is within
2% (or 10%) of native.

## Run (L40S server)

    bash
    export PATH=/usr/local/cuda-13.1/bin:$PATH
    cd ~/block && make ARCHS=89
    SMOKE=1 bash scripts/run_block.sh 2>&1 | tee smoke.log      # ~3 min, default clock only
    bash scripts/run_block.sh 2>&1 | tee block.log              # ~90 min, 6 clocks

At start the program prints how many SMs a probe kernel really used inside each green context. If the
green contexts do not confine work, it says so and falls back to the pad settings only.

Results: `results_block_kernels.csv` (per kernel) and `results_block.csv` (whole layer), packed into
`results_block.tgz`. Summary: `python3 scripts/analyze_block.py` writes `block_summary.md`.

CPU check of the new kernels (GELU, head split/merge, KV append): `make emu`.

## Profiles for the energy model

`scripts/profile_ncu.sh` runs every step of both phases once under Nsight Compute, native setting, at
default clocks (`--clock-control none`). It records bytes, L2 traffic, shared-memory accesses, instructions
by pipe (FMA, XU, LSU, tensor), throughput %, stalls and the clock each kernel ran at. `merge_ncu.py` sums
each step's kernels (cuBLAS can launch more than one) into `results/ncu_metrics.csv`. The repo's
`scripts/energy_model.py` joins that with `results_block_kernels.csv` (native rows, every clock), so the
layer's GEMMs give the model the tensor-core data it otherwise only has from attention.

    bash scripts/profile_ncu.sh 2>&1 | tee results/profile.log      # ~10 min; never during an energy run

`scripts/run_power_limits.sh` measures every kernel alone and the whole layer under power limits (default
350 300 250 200 W, default clocks, native setting, ~7 min per limit; the 350 W run is the same-session control)
into `results/results_block_kernels_pl<W>.csv` and `results/results_block_pl<W>.csv`. The energy model predicts
them (section 5 of `scripts/energy_model.py`); results in `experiments/profiling/README.md`.

`--profile 1` is block_bench's ncu mode: it runs each step once more after the checked native chain,
inside one profiler range, each behind a `layer_marker` kernel, and writes `results/profile_manifest.csv`.
No timing or energy.

## Co-location: prefill and decode at the same time

`--coloc 1` runs a prefill thread and a decode thread together for a fixed window, each on its own
disjoint set of SMs (a green-context pair: decode gets k SMs, prefill the rest; a probe checks they do
not overlap), and counts how many layers each finished. That is compared with doing the same work one
phase after the other on all SMs ("serial"). Also measured: both on all SMs sharing the GPU
(`both_shared`), and each phase alone on its share of SMs.

    bash scripts/run_coloc.sh 2>&1 | tee coloc.log        # ~25 min, 6 clocks -> results_coloc.tgz
    python3 scripts/analyze_coloc.py                      # -> coloc_summary.md

### Fixed work mixes (`--coloc 2`)

Same co-location, but every setting does the SAME work: np prefill + nd decode layers chosen so prefill is
10/25/50/75/90% of the taking-turns time, and taking turns is measured, not costed. Layer counts are fixed
from the default-clock layer times, so rows at different clocks compare directly.

    bash scripts/run_mix.sh 2>&1 | tee mix.log            # ~20 min, default/1500/1200 -> results_mix.tgz
    python3 scripts/analyze_mix.py                        # -> mix_summary.md
