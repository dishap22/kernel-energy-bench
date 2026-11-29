# Final L40S results (Eval 3)

The same kernels (attention A0-A10e, decode D0-D7, transformer layer, co-location) were measured
twice, with two different harnesses. Each run has its own folder.

| Folder | Harness | Date | Script |
|---|---|---|---|
| `l40s_final/` | Our own C++ benchmarks (`attention/`, `energy_knobs_decode/`, `transformer_layer/`) | 24 Nov 2026 | `experiments/final_run/run_final.sh` |
| `l40s_keb/` | kernel-energy-bench (`keb/`), unchanged; our kernels added as extra workloads | 25 Nov 2026 | `experiments/keb_integration/run_keb.sh` |

## `l40s_final/`: own harness
* Energy from the NVML total-energy counter around CUDA-graph batches, time from CUDA events,
  5 shuffled trials per configuration, heat soak before each stage.
* One subfolder + log per stage (`attn10`, `decode8`, `layer_fused`, `coloc_new`, `dyn_split`,
  `layer_real`, `pair_coloc`, `coloc_tail`, `ncu_full`, `clk_switch`, `layer_clk`, `decode_clk`,
  `softmax_blk`). `probe/` records the GPU, driver and clock-lock check; `gpu_trace.csv` is the
  1 Hz temperature / power / clock trace for the whole run.
* Includes the experiments kernel-energy-bench cannot express: the decode-tail clock drop
  (`coloc_tail`) and the dynamic split trace (`dyn_split`).

## `l40s_keb/`: kernel-energy-bench
* Every number comes from keb's own code (`keb.runner.run_sweep`, `keb.measure`, `keb.results`):
  fp64 check before measuring, calibration, heat soak, 2 s warm-up, 10 s windows, 3 shuffled repeats.
  `keb_version.txt` holds the keb commit used.
* CSV columns are keb's. Our kernels are loaded from `libours.so` (`transformer_layer/src/keb_api.cu`).
* `ncu/` holds Nsight Compute profiles made through keb's `scripts/profile.py`; `timeline.log` covers the
  Nsight Systems co-location timelines.

## Which to quote
The `l40s_keb/` numbers are the reference for the final results, since they use the team harness.
`l40s_final/` agrees with them in direction for every finding measured in both, and adds the two experiments above.
Both report total energy (not idle-subtracted) unless a column says otherwise.
