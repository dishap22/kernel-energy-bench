# RTX PRO 5000 (Blackwell) results, 17-18 Nov 2026

Same harnesses as the L40S runs, rerun on an RTX PRO 5000 (110 SMs, 300 W cap, no root, so no clock locks).

- `attention_layer_softmax_runs/`: attention ladder A0-A9, softmax/LayerNorm SM-count rows, decode, prefill+decode co-location (and its repeat), transformer layer, Nsight Compute, cold vs hot and validation checks. `gpu_trace.csv` logs temperature/power/clock every second.
- `conv_and_bench_logs/`: convolution ladder attempt and kernel-energy-bench logs (build, checks, MoE, softmax).
- `bench_csv/`: kernel-energy-bench result CSVs (moe_dram, moe_l2, softmax_dram, softmax_l2).
