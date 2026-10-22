# kernel-energy-bench

Measures the **energy and time** of GPU kernels, to study whether the fastest
kernel is also the most energy-efficient. Currently: softmax (PyTorch baselines
plus the CUDA optimisation ladder S0–S8 in `csrc/softmax`) and LayerNorm
(PyTorch baselines plus the ladder L0–L3 in `csrc/layernorm`).

Energy comes from the GPU's hardware energy counter (NVML). A single kernel call
is far shorter than the counter's ~100 ms update, so each measurement runs the
kernel back to back for ~10 s and divides by the number of calls. While it runs,
a background sampler records clocks, temperature and throttling, and anything
suspicious (power cap, thermal slowdown, clock drift, ...) is flagged in the results.

## Requirements

- An NVIDIA GPU with a driver supporting **CUDA 13.0 or newer** (`nvidia-smi` shows the version)
- [uv](https://docs.astral.sh/uv/) for Python packages
- `nvcc` (CUDA toolkit) to build the CUDA kernels; not needed for PyTorch-only runs

## Setup

Install uv (no root needed), then install the Python packages from the repo root:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
```

`uv sync` installs the exact versions in `uv.lock`, including the CUDA 13.0 build
of PyTorch, so every machine runs the same software stack.

Build the CUDA kernels into shared libraries (one per op). This builds for the GPU in the
current machine, so run it on each machine (output goes to `build/`, which is not committed):

```bash
uv run python -m scripts.build_kernels
```

Extra arguments are passed to `nvcc`. On Windows with a CUDA toolkit older than
your Visual Studio, add `-allow-unsupported-compiler`.

## Checks (run these first on a new machine)

| Command | What it checks | Expect |
|---|---|---|
| `uv run python -m scripts.check_energy` | Energy counter update rate; counter vs. power readings (GPU idle) | Updates every ~100 ms |
| `uv run python -m scripts.try_measure` | Energy of PyTorch softmax at n and 2n calls | Ratio close to 2.0, `flags: none` |
| `uv run python -m scripts.check_sampler_overhead` | Background sampler on vs. off | Differences well under 1%, either sign |
| `uv run python -m scripts.check_softmax_kernels` | Every softmax CUDA kernel against an FP64 reference | `All variants correct.` |
| `uv run python -m scripts.check_layernorm_kernels` | Every LayerNorm CUDA kernel against an FP64 reference | `All variants correct.` |

## Running the benchmark

```bash
uv run python -m scripts.run_softmax                          # full run (~35 min)
uv run python -m scripts.run_softmax --window 2 --repeats 1   # quick trial (~5 min)
uv run python -m scripts.run_softmax --no-kernels             # PyTorch only, no build needed
uv run python -m scripts.run_layernorm                        # LayerNorm: same options, same default shapes
```

`run_softmax` and `run_layernorm` take the same options (below).

For each shape, every variant is checked against the FP64 reference first
(wrong or unsupported variants are recorded but not measured), the GPU is
heat-soaked until its temperature levels off, then each variant is measured
`--repeats` times in a shuffled order.

| Option | Default | Meaning |
|---|---|---|
| `--shapes` | `65536x1024,16384x4096,4096x16384,2048x32768` | Matrix shapes `MxN`; each default is 256 MB in fp32 |
| `--blocks` | `256` | Block sizes for the CUDA kernels, e.g. `128,256,512` |
| `--window` | `10` | Seconds per measurement |
| `--warmup` | `2` | Seconds of warm-up before each measurement |
| `--repeats` | `3` | Measurements per variant and shape |
| `--soak` | `120` | Max seconds of heat-soak before measuring, per GPU setting (`0` to skip) |
| `--no-kernels` | off | Only measure the PyTorch baselines |
| `--sm-clocks` | `default` | SM clocks to lock to, in MHz, e.g. `default,1800,1200` (see below) |
| `--power-limits` | `default` | Power limits in W, e.g. `350,250,150` (see below) |
| `--out` | `results/<gpu>/<workload>_<run id>.csv` | Where to write results |

The start of the output shows the GPU, the git commit being run and the power
limit. Check the power limit: if it isn't the usual value (350 W on the L40S),
someone has changed the GPU's settings.

### Clock and power-limit sweeps

`--sm-clocks` and `--power-limits` rerun the whole sweep at each GPU setting
(every combination of the two lists; `default` means unlocked clocks / the GPU's
default power limit):

```bash
uv run python -m scripts.run_softmax --sm-clocks default,2100,1800,1500,1200,900
uv run python -m scripts.run_softmax --power-limits 350,300,250,200,150
```

These need **passwordless sudo for `nvidia-smi`** (`sudo -n -l` should list
`NOPASSWD: /usr/bin/nvidia-smi`). Settings are changed with `sudo -n nvidia-smi`
on the exact GPU being measured, and **always put back to defaults** when the run
ends, including on an error, Ctrl+C or a dropped SSH connection. Values outside
the GPU's range are refused before anything runs. Without these options, the GPU
is left as it is and no sudo is needed.

Each setting gets its own correctness check and heat soak, so a sweep takes
(number of settings) × the normal run time. A locked clock is a ceiling: the
power cap or heat can still pull the clock below it, which the `sm_mhz_*` columns
and flags show. While a clock is locked NVML may also report the clock-event
reason `ApplicationsClocksSetting/UserDefinedClocks`, which is expected.

If a run is killed so hard that it can't clean up (e.g. `kill -9`), reset by hand:

```bash
sudo nvidia-smi -rgc
sudo nvidia-smi -pl 350
```

### Long runs on a server

Run inside `tmux` so the run survives a dropped SSH connection:

```bash
tmux new -s bench                         # start a session
uv run python -m scripts.run_softmax      # run inside it
# detach: Ctrl+B, then D. The run keeps going.
tmux attach -t bench                      # reattach later
```

Don't press Ctrl+C while attached; that stops the run.

## Results

Each run writes one CSV to `results/<gpu>/`, one row per measurement, written
as it goes (stopping a run keeps everything measured so far). Commit result
CSVs so the whole team has them.

Main columns:

- `variant`, `dtype`, `M`, `N`, `repeat`: what was measured
- `status`: `ok`, `skipped` (variant can't run this shape) or `failed` (wrong output or error), with `reason`
- `time_per_call_s`, `energy_per_call_j`, `avg_power_w`, `achieved_gbps`
- `max_rel_err`, `max_sum_err`, `max_abs_err`, `max_row_mean`: error against the FP64 reference.
  Softmax fills `max_rel_err` (pass/fail) and `max_sum_err` (worst |row sum − 1|). LayerNorm
  outputs cross zero, so it passes/fails on `max_abs_err` and fills `max_rel_err` (|ref| ≥ 0.01
  only) and `max_row_mean` (worst |row mean|)
- `sm_lock_mhz`: SM clock locked with `--sm-clocks` (empty = unlocked)
- `power_limit_w`, `sm_mhz_*`, `mem_mhz_*`, `temp_c_*`: GPU state during the window
- `flags`: anything that might make the measurement unrepresentative. Throttle reasons use NVML's names (`SwPowerCap`, `SwThermalSlowdown`, ...), plus `sm_clock_drift`, `mem_clock_drift`, `power_limit_changed`
- `git`: commit that produced the row (`-dirty` = uncommitted changes)

Flagged rows are kept, not dropped; deciding what to exclude is part of the analysis.

## Layout

```
csrc/softmax/        CUDA softmax kernels (S0–S8) and softmax_api.cu, the plain-C
                     wrapper Python calls. main.cu is the earlier standalone C++ harness.
csrc/layernorm/      CUDA LayerNorm kernels (L0–L3), same layout (layernorm_api.cu, main.cu)
keb/energy.py        NVML readings: energy counter, power, clocks, temperature, power limit
keb/measure.py       measure(fn, n): energy and time per call over a window
keb/sampler.py       background sampler and flags
keb/gpu_settings.py  lock SM clock / set power limit via sudo nvidia-smi, reset on exit
keb/workload.py      Workload / Variant interfaces the runner uses
keb/workloads/       one file per workload (softmax.py, layernorm.py)
keb/kernel_lib.py    loads the built kernels with ctypes (any csrc/<op> with a <op>_api.cu)
keb/runner.py        sweep: skip, correctness check, heat-soak, measure
keb/results.py       CSV writer
keb/cli.py           the command line shared by scripts/run_<workload>.py
scripts/             commands listed above
```

To add a workload, write a `Workload` and its `Variant`s in `keb/workloads/`
(see `softmax.py`) and a script like `scripts/run_softmax.py`. CUDA kernels need a
plain-C wrapper like `csrc/softmax/softmax_api.cu`, and the op added to `OPS` in
`keb/kernel_lib.py`.
