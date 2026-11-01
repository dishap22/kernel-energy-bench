# RTX PRO 5000 Blackwell results (team03 slot, 14 Oct 2026)

GPU: RTX PRO 5000 Blackwell (sm_120, 110 SMs, 96 MB L2), CUDA 13.3, NVML energy counter.

| File | What |
|---|---|
| `results_pro5000.csv` | Main sweep: 9 kernels x 5 row lengths x {DRAM, L2} at block 256, plus block 128/512 sweep |
| `results_pro5000_fixed.csv` | Same, net energy recomputed with fixed idle 42.6 W (`scripts/fix_net.py`) |
| `results_dist.csv` | Input-pattern sweep (normal, sorted, zeros, const, wide), N=4096, DRAM |
| `validate.csv` | NVML counter vs integrated power samples across window lengths |
| `ncu_metrics_dram.csv`, `ncu_metrics_l2.csv` | Nsight Compute: DRAM bytes, L2 hit, instructions per kernel |
| `winner_map.csv` | Fastest vs lowest-energy kernel per (regime, N) |
| `plots/` | Energy/time vs N and Pareto plots |
