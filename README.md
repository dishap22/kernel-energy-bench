# kernel-energy-bench

**Project page:** [dishap22.github.io/kernel-energy-bench](https://dishap22.github.io/kernel-energy-bench/), a short write-up of the study with figures· 

Measures the **energy and time** of GPU kernels, to study whether the fastest
kernel is also the most energy-efficient. Currently: softmax (PyTorch baselines
plus the CUDA optimisation ladder S0–S8 in `csrc/softmax`), LayerNorm
(PyTorch baselines plus the ladder L0–L3 in `csrc/layernorm`) and MoE routing, i.e.
top-k gating (two PyTorch baselines: `torch` is Hugging Face Mixtral's softmax → top-k → renormalise,
`torch_logit_topk` takes the top-k logits first and softmaxes only those, plus the ladder R0–R6 in `csrc/moe`,
and R5 split into two kernels for a fusion ablation: `R5_split_norm` with a small M × k intermediate,
`R5_split_softmax` with an input-sized M × E one),
on DRAM-bound and L2-resident shapes, at default and locked SM clocks.

Energy comes from the GPU's hardware energy counter (NVML). A single kernel call
is far shorter than the counter's ~100 ms update, so each measurement replays the
kernel back to back (from a CUDA graph) for 5–10 s and divides by the number of
calls. A background sampler records clocks, temperature and throttling, and
anything that could make a measurement unrepresentative is flagged.

Results: [`results/NVIDIA_L40S/README.md`](results/NVIDIA_L40S/README.md) (every table, generated from the CSVs).

## Requirements

- An NVIDIA GPU with a driver supporting **CUDA 13.0 or newer** (`nvidia-smi` shows the version)
- [uv](https://docs.astral.sh/uv/) for Python packages
- `nvcc` (CUDA toolkit) to build the CUDA kernels; not needed for PyTorch-only runs
- For the clock sweeps: passwordless sudo for `nvidia-smi` (`sudo -n -l` should list `NOPASSWD: /usr/bin/nvidia-smi`)

## Setup

Install uv (no root needed), then install the Python packages from the repo root:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
```

`uv sync` installs the exact versions in `uv.lock`, including the CUDA 13.0 build
of PyTorch, so every machine runs the same software stack.

Build the CUDA kernels into shared libraries (one per op). This builds for the GPU in the
current machine, so run it on each machine (output goes to `build/`, which is not committed).
The harness refuses to load a library older than its sources, so rebuild after every pull:

```bash
uv run python -m scripts.build_kernels
```

Extra arguments are passed to `nvcc`. On Windows with a CUDA toolkit older than
your Visual Studio, add `-allow-unsupported-compiler`.

## Reproducing the study

Commit first: `run_all` refuses uncommitted code, so every result row names the
code that produced it. Then, inside `tmux` (it takes ~6 hours on the L40S):

```bash
tmux new -s bench
uv run python -m scripts.run_all     # every experiment, into results/<gpu>/
uv run python -m scripts.report      # rebuild results/<gpu>/README.md from the CSVs
# detach: Ctrl+B, then D. Reattach later with: tmux attach -t bench
```

Don't press Ctrl+C while attached; that stops the run. Nobody else should use the
GPU meanwhile (their energy would be counted as ours; such windows are flagged
`other_gpu_processes`). Finished experiments are skipped, so after a crash just run
`run_all` again; to redo one, delete its CSV. The experiments, defined in
`scripts/run_all.py`:

| Experiment | What |
|---|---|
| `linearity` | Energy at n vs 2n calls, for the method's validity |
| `softmax_dram`, `layernorm_dram` | Every variant on four 256 MB shapes (row lengths 1024–32768) at default settings |
| `softmax_l2`, `layernorm_l2` | The same row lengths with 16 MB tensors, which stay in L2 |
| `moe_dram`, `moe_l2` | The same, as 256 MB / 16 MB of fp32 router logits with 8, 16, 64 and 256 experts |
| `softmax_clocks`, `layernorm_clocks`, `moe_clocks` | One DRAM and one L2 shape at SM clocks default, 2100, 1800, 1500, 1200, 900 MHz |
| `moe_clocks_e8`, `moe_clocks_e16`, `moe_clocks_e256` | The MoE clock sweep (64 experts) at the other expert counts, ladder only |
| `moe_fusion` | R5 vs `R5_split_norm` vs `R5_split_softmax`, every MoE DRAM and L2 shape, at the default clock and 900 MHz |
| `softmax_clocks_low`, `layernorm_clocks_low`, `moe_clocks_e8_low` | Below 900 MHz: the DRAM-shape kernels that used the least energy at 900 MHz, at default, 900, 750, 600, 450, 300, 210 MHz (see below) |

Each workload's shapes are in its `shapes` (`keb/workload.py` for softmax and LayerNorm, `keb/workloads/moe.py`).

### Clocks below 900 MHz

In the sweeps above, 21 kernels used the least energy at 900 MHz, the lowest clock tried: softmax S2–S8 and
torch, LayerNorm L1–L3, torch and torch_fp16 (16384×4096), MoE routing R1, R2, R4, R5, R6 (8388608×8) and fp16
decode attention D4, D6 and torch SDPA (16×16384). `scripts/run_low_clocks.sh` measures those again at
default, 900, 750, 600, 450, 300 and 210 MHz (the L40S minimum), plus the decode layer (D4, D6, also at 1200).
Default and 900 are repeated so the new clocks have an anchor from the same session. About 2.5 h; needs
passwordless `sudo nvidia-smi` and committed code. Inside tmux:

```bash
bash scripts/run_low_clocks.sh check    # ~3 min, saves nothing in results/: does the lock hold at 210 MHz?
bash scripts/run_low_clocks.sh          # the run; stop any time, the same command continues
bash scripts/run_low_clocks.sh report   # tables: energy / time vs 900 MHz per lock, cheapest lock, drift vs the earlier sweep
```

It writes `results/<gpu>/*_clocks*_low.csv` and `results/<gpu>/supported_clocks.txt` (the clocks the board
allows: on the L40S the memory clock is 9001 or 405 MHz only, so there is no memory-clock knob).

## Checks (run these first on a new machine)

| Command | What it checks | Expect |
|---|---|---|
| `uv run python -m scripts.check_energy` | Energy counter update rate; counter vs. power readings, with the GPU idle and under a DRAM-bound softmax | Updates every ~100 ms; under load the two agree within a few % |
| `uv run python -m scripts.check_linearity` | After a heat soak, energy at n vs 2n calls (alternating, 4 rounds), long and short kernel | Ratio close to 2.0, offset near 0 J |
| `uv run python -m scripts.check_sampler_overhead` | Background sampler on vs. off | Differences well under 1%, either sign |
| `uv run python -m scripts.check_temperature` | SM clock locked at 1500 MHz, GPU cooled idle, then one DRAM-bound softmax run in 2 s windows while it heats up: power, time and energy per call vs. temperature (needs `sudo nvidia-smi`; `--sm-clock 0` to skip the lock) | Power rises with temperature, time per call stays flat |
| `uv run python -m scripts.check_kernels` | Every CUDA kernel of every workload against an FP64 reference, on awkward shapes and block sizes | `All variants correct.` |

## Running single experiments

`run_all` calls these; use them directly to try something new:

```bash
uv run python -m scripts.run softmax --window 2 --repeats 1   # quick trial (~5 min)
uv run python -m scripts.run softmax --no-kernels             # PyTorch only, no build needed
uv run python -m scripts.run layernorm --shapes 128x32768 --variants torch,L3*
```

The first argument is the workload (`softmax`, `layernorm` or `moe`). For `moe`, M is tokens and
N is experts; k follows from N (2 for 8 experts, 4 for 16, 8 from 32 up).

| Option | Default | Meaning |
|---|---|---|
| `--shapes` | the workload's DRAM shapes, e.g. `65536x1024,16384x4096,4096x16384,2048x32768` | Matrix shapes `MxN`; each default is 256 MB in fp32 |
| `--blocks` | `256` | Block sizes for the CUDA kernels, e.g. `128,256,512` |
| `--window` | `10` | Seconds per measurement |
| `--warmup` | `2` | Seconds of warm-up before each measurement |
| `--repeats` | `3` | Rounds (each measures every variant once, in a shuffled order) |
| `--soak` | `120` | Max seconds of heat soak before each shape, per GPU setting (`0` to skip) |
| `--no-kernels` | off | Only measure the PyTorch baselines |
| `--variants` | all | Only these variants, e.g. `torch_fp16,S8*` |
| `--no-graph` | off | Launch calls one by one from Python instead of from CUDA graphs |
| `--sm-clocks` | `default` | SM clocks to lock to, in MHz, e.g. `default,1800,1200` |
| `--power-limits` | `default` | Power limits in W, e.g. `350,250,150` |
| `--out` | `results/<gpu>/<workload>_<run id>.csv` | Where to write results |

`--sm-clocks` and `--power-limits` rerun the whole sweep at each GPU setting (every
combination of the two lists). Settings are changed with `sudo -n nvidia-smi` on the
exact GPU being measured and **always put back to defaults** when the run ends,
including on an error, Ctrl+C or a dropped SSH connection. If a run is killed so hard
that it can't clean up (e.g. `kill -9`), reset by hand:

```bash
sudo nvidia-smi -rgc
sudo nvidia-smi -pl 350
```

## Profiling (Nsight Compute)

`scripts/profile.py` runs every variant of both workloads under `ncu`. Each profile
collects the full metric set, plus the counters that should explain the energy
results: DRAM, L2, L1 and shared-memory traffic, instructions per pipe (FMA, and XU,
which runs `exp` and `rsqrt`), FLOPs, warp execution efficiency, occupancy, SMs with
work, stall reasons, and the SM, L2 and DRAM clocks. From these it computes roofline
positions for DRAM, L2 and L1, plus an instruction roofline. It doesn't measure energy.

```bash
uv run python -m scripts.profile smoke     # 2 configs (~1 min): check ncu and the metric list first
uv run python -m scripts.profile           # everything (~5 h, resumable; clocks needs sudo nvidia-smi)
uv run python -m scripts.profile main --workloads layernorm
uv run python -m scripts.profile_report    # join with the energy CSVs, fit and correlate
```

| Experiment | What |
|---|---|
| `main` | DRAM and L2 shapes, every variant, block 256 |
| `rows` | N = 32768 with 128–512 rows (when do all 142 SMs get work?) |
| `wss` | N = 4096, working set 8 MB – 2 GB (where does L2 stop helping?) |
| `blocks` | DRAM and L2 shapes, our kernels at block 32, 64, 128, 512, 1024 |
| `clocks` | the clock-sweep shapes at every clock of the energy clock sweep |

The script never flushes caches between replays (`--cache-control none`), so
L2-resident shapes stay in L2, and it never changes clocks (`--clock-control none`).
A profiled kernel runs alone, so it never hits the power cap. At default settings it
runs at full clock, even where the same kernel ran capped in the energy runs. Counts
(bytes, instructions) don't depend on the clock; times, rates, throughput % and
stalls do, so compare those at locked clocks. Raw reports, which you can open in the
Nsight Compute GUI for the roofline charts, go to `profiles/<gpu>/` (not in git). The
tables go to `results/<gpu>/profile_<workload>_<experiment>.csv`, one row per config,
in base SI units.

`profile_report` writes `results/<gpu>/profile_energy.csv`, with each energy setting next
to its counters. For uncapped rows, it fits
`energy = P_static·time + e_DRAM·DRAM bytes + e_L2·L2 bytes + e_inst·instructions`
and prints rank correlations of power and energy with each counter.

`scripts/energy_model.py` goes further. From one profile per kernel, it predicts time, power, the clock the GPU actually runs at (the requested one, or lower when the 350 W cap binds) and energy, at any clock. It is fitted on seven workloads from both harnesses (the row ops and the team's rerun in kernel-energy-bench, plus our own harness's attention, conv and transformer layer) and tested by leaving one workload out. Results and method: [experiments/profiling/README.md](experiments/profiling/README.md#energy-model-energy-at-any-clock-from-one-profile).

```bash
uv run python -m scripts.energy_model --out results/NVIDIA_L40S/energy_model.csv
```

## Result CSVs

One row per measurement, written as it goes. Main columns:

- `variant`, `dtype`, `M`, `N`, `repeat` (the round): what was measured
- `status`: `ok`, `skipped` (variant can't run this shape) or `failed` (wrong output or error), with `reason`
- `time_per_call_s`, `energy_per_call_j`, `avg_power_w`, `achieved_gbps`
- `errors`: worst errors against the FP64 reference, as JSON. Each workload has its own
  (softmax: `max_rel_err` decides pass/fail, plus `max_sum_err`; LayerNorm: `max_abs_err` decides, plus
  `max_rel_err` and `max_row_mean`; MoE: `max_weight_err` and `max_id_err` both decide. `max_id_err` is the
  true probability of the expert picked at each rank minus the true top probability at that rank, so it is
  0 for the right experts or for one that ties)
- `sm_lock_mhz` (empty = unlocked), `power_limit_w`, `sm_mhz_*`, `mem_mhz_*`, `temp_c_*`: GPU settings and state during the window
- `host_s_per_call`, `graph_calls`: CPU cost of launching one call; calls per CUDA-graph replay
- `flags`: anything that might make the measurement unrepresentative (below)
- `git`, `kernel_build`, `driver`, `torch`: the code, compiled kernels and software that produced the row

Flags:

| Flag | Meaning |
|---|---|
| `SwPowerCap`, `SwThermalSlowdown`, ... | an NVML clock-event reason was active during the window (NVML's own names) |
| `sm_clock_drift`, `mem_clock_drift` | a clock moved by more than 5% within the window (usually the power cap at work) |
| `sm_clock_off_lock` | a locked SM clock didn't hold |
| `sm_clock_below_max` | unlocked and nothing throttling, yet below the max clock: probably locked by someone else |
| `other_gpu_processes` | another process used the GPU during the window, so its energy is in ours |
| `power_limit_changed` | the power limit changed during the window |
| `launch_bound` | launching a call took ≥ 75% of its GPU time, so the GPU may have waited on Python |
| `GpuIdle` | the GPU was idle in more than 10% of samples |

Flagged rows are kept, not dropped; deciding what to exclude is part of the analysis.

## Layout

```
csrc/<op>/           CUDA kernels (kernels.cu) and <op>_api.cu, the plain-C wrapper Python
                     calls. main.cu is the earlier standalone C++ harness, not used here.
keb/workload.py      Workload / Variant: everything shared by all workloads
keb/workloads/       one short file per workload, and WORKLOADS, the list of them
keb/kernel_lib.py    loads the built kernels with ctypes
keb/runner.py        a sweep: correctness check, CUDA graphs, heat soak, rounds
keb/measure.py       measure(fn, n): energy and time per call over a window
keb/sampler.py       background sampler and flags
keb/energy.py        NVML readings: energy counter, power, clocks, temperature, processes
keb/gpu_settings.py  lock SM clock / set power limit via sudo nvidia-smi, reset on exit
keb/results.py       CSV writer
keb/cli.py           the command line behind scripts/run.py
scripts/             run_all, run, report, check_*, build_kernels, profile, profile_report, energy_model
profiles/<gpu>/      raw ncu reports from scripts/profile.py (not in git)
results/<gpu>/       one CSV per experiment + the generated README.md
```

## Adding a workload

1. Kernels: `csrc/<name>/kernels.cu`, plus a `<name>_api.cu` wrapper (copy
   `csrc/softmax/softmax_api.cu` and rename). `build_kernels` finds it automatically.
2. A file `keb/workloads/<name>.py` with a `Workload` subclass. It needs a `name`,
   `torch_op` (the PyTorch baseline), `errors` (how far an output is from the FP64
   reference) and `pass_metric` (which error decides pass/fail). `softmax.py` is a
   complete example in about 20 lines. If the default `MxN` shapes don't suit the op, set
   `shapes` and `check_shapes`. If the kernels write more than one output, set
   `kernel_outputs` and `make_output`; `<name>_api.cu`'s launch then takes one pointer per output
   (`moe.py` and `csrc/moe/moe_api.cu` are the example). To measure more than one PyTorch
   baseline, override `torch_ops` (`moe.py` does).
3. Add the class to `WORKLOADS` in `keb/workloads/__init__.py`.

Then `run <name>`, `check_kernels`, `run_all` and `report` all include it.
