# Claims supported by the study

Every claim the kernel-energy-bench study supports, each with the exact result lines behind it. Hardware: NVIDIA L40S (142 SMs, 96 MB L2, 350 W power limit, which is also the board maximum) and, for the GPU-generation lever, RTX PRO 5000 Blackwell (110 SMs, 300 W limit, no clock locks).

## How to read this file

- **Citations.** `path/to/file.csv:N` is physical line N of that file, repo-relative, 1-based, with the header as line 1. A bare `:N` means line N of the most recent full path written earlier on the same line. `:A-B` is a line range.
- **Measured vs predicted.** Every number is measured unless it is marked **(PREDICTED)**. PREDICTED marks output of the energy model (`scripts/energy_model.py`), the clock predictor (`experiments/profiling/predict_clock.py`) or a fitted model; the values these are compared against are measured.
- **Energy** is total board energy per call from the NVML energy counter, not idle-subtracted, unless a line says "net".
- **Repeats.** Where a configuration was measured several times, the claim uses the median (kernel-energy-bench) or the harness's mean over trials (own C++ harness). Medians list every repeat row, or give a one-line `python -c` command (run from the repo root, pandas) that computes them. Percentages are derived as (a / b − 1) × 100 from the cited values.
- **Sources.**
  - `results/NVIDIA_L40S/`: kernel-energy-bench (keb) runs of the row ops (softmax, LayerNorm, MoE routing), 5 rounds each.
  - `experiments/final_results/l40s_keb/`: keb rerun of the attention, decode, layer and co-location kernels, 3 repeats each. This is the reference for those kernels.
  - `experiments/final_results/l40s_final/`: the same kernels in our own C++ harness (24 Nov 2026).
  - `experiments/attention/`, `experiments/energy_knobs_decode/`, `experiments/transformer_layer/`, `experiments/conv/`: earlier own-harness sessions.
  - `experiments/moe_model/results/`: real MoE models (Granite-3.0-1B-A400M, OLMoE-1B-7B).
  - `results/RTX_5000/`: RTX PRO 5000 runs.
- **Not cited directly:** the Nsight profiles in `experiments/moe_model/results/profiles/`. They are inputs to `experiments/moe_model/predict_serve.py`, and claims cite its output, `experiments/moe_model/results/predict_serve.csv`, which a rerun reproduces exactly. Numbers that appear only in README tables, such as the energy model's printed power-limit predictions, are not used.

## Headline claims

1. **Kernel design is the largest lever.** At B=4, H=32, S=4096, D=64 the attention ladder cuts energy per call 78× (A0 102.20 J → A10d 1.3075 J, keb). At B=16, L=16k the decode ladder cuts it 6.66× (D0 1536.0 mJ → D7 230.5 mJ). → §4
2. **At a fixed clock, faster almost always means cheaper; across clocks it does not.** The fastest row-op variant was also the cheapest in 83 of 112 (file, shape, clock) groups. For attention, energy rank equals time rank in 7 of 8 keb shapes, and the 8th is a 0.15% tie. But the cheapest softmax configuration overall (S8 at 900 MHz) uses 19.3% less energy than the fastest (torch_fp16 at default clocks) for 4.2% more time. → §5
3. **For memory-bound kernels, an SM clock lock is a near-free saving, and it beats power limits.**
   - Locking to 900 MHz cuts DRAM-bound softmax/LayerNorm energy by 23.5–29.2% at −1.5% to +4.9% time, for every non-naive variant except PyTorch's fp16 softmax. A hotter re-run measured 20.1–28.0% for the same kernels.
   - Going below 900 MHz moves the minimum lower for 10 of the 13 DRAM-bound softmax/LayerNorm kernels re-measured, saving a further 1.3–6.2% at 210–600 MHz. fp16 decode (D4) and the decode layer stay cheapest at 900 MHz. At 210 MHz energy is 6–111% above 900 MHz.
   - It cuts fp16 decode energy by 27.6% (448.2 → 324.5 mJ, +4.8% time), and a lock cuts the decode layer by 17–25% for 1–4% more time.
   - On softmax, the best power limit saves 14.1% at +13.4% time, against 19.5% at +1.2% for the 900 MHz lock.
   - The lock does not help L2-resident row ops (2100 MHz is best) or fp8 decode (best at 1800–2100 MHz). → §7, §9
4. **Compute-bound kernels sit on the 350 W power cap, and that decides what helps.**
   - A lower clock lock costs energy (attention A10d: +10.1% at 1200 MHz).
   - A lower power limit costs energy (prefill layer: +11.6% at 300 W up to +31.7% at 200 W).
   - What saves energy is lower power per cycle. The 128-row attention tiles halve L2 traffic, so the capped clock rises from 1185 to 1440 MHz and energy falls 10–19%, even though the kernel needs about 2% more cycles. → §4, §9
5. **Precision halves memory-bound energy.**
   - fp16 I/O cuts DRAM-bound softmax/LayerNorm energy by 45.6–55.3%.
   - An fp8 KV cache cuts decode energy by 46–47% (keb), but raises output error 140–165× on synthetic data.
   - fp16 barely helps PyTorch's MoE routing (−1.2% to −3.8%), which is instruction-bound. → §1
6. **Co-locating prefill and decode on split SMs saves energy when the mix is balanced.**
   - Own harness, 50% prefill mix: −17% energy and −23% time against taking turns. The keb reference measures −6.4% energy and −15% time.
   - RTX PRO 5000: 0.750× serial energy, and 0.747× in an independent repeat.
   - The gain shrinks to −2.7% at a 10% prefill mix and −4.4% at 90%.
   - By contrast, giving a single kernel fewer SMs never saved decode energy: on 32 SMs it costs +8% to +19%. → §10, §11
7. **Real input bits change energy, real values barely do.**
   - Real router logits cut energy by 9–12% for the R3–R5 routing kernels at 256 MB under the cap.
   - The cause is bf16's zero low mantissa bits: random logits rounded to bf16 reproduce the saving (−9% to −12%), and real logits with random low bits lose it (−0.9% to +0.9%).
   - Real Llama-2-7B weights move layer energy by at most 3%.
   - All-zero conv inputs use 0.81× the energy of random inputs. → §12
8. **In a real MoE model, routing is under 1% of the energy, and one clock lock is the serving lever.**
   - Routing is 0.18–0.95% of a forward pass with PyTorch and 0.035–0.31% with our kernel, so the 5–29× kernel win saves at most 0.64% of model energy.
   - In serving, an 1800 MHz lock saves 13.2–16.1% energy for 7–16% more latency in 5 of 6 (model, mix) cases.
   - 900 MHz saves nothing (−4.5% to +6.3%) for 43–68% more latency, because a real decode step slows 1.42–1.70× at 900 MHz.
   - The energy model does not find this clock from profiles: it picks 1200–1500 MHz, which saves only 6.7–9.4%. → §7, §13, §14
9. **The energy model predicts held-out kernels to about 8%, but it cannot yet pick a real model's serving clock.**
   - Median |energy error| is 7.7% (PREDICTED vs measured) over 1,325 leave-one-workload-out kernel rows. By workload it runs from 4.5% for softmax to 12.1% for attention.
   - It under-predicts power-capped tensor-core work by 12.5–15.8%.
   - It fails where time grows faster at low clocks than its time model allows. Decode on 32 SMs is off by −16% to −28% (median), up to −48%. Real MoE serving decode at 900 MHz is off by −11.6% to −33.0%, because the model predicts a 1.12–1.23× slowdown where the step slows 1.42–1.70×.
   - End to end on two real MoE models it predicts prefill within +0.9% to +17.7% at every clock. But the decode miss makes it pick 1200–1500 MHz in all 6 mixes, never the measured best, with 1.0–11.2% regret (median 6.8%).
   - Its CPU-launch term changes one pick, for the worse (Granite gen: 4.2% → 11.2% regret). → §7, §18
10. **GPU generation and temperature shift absolute energy but mostly not rankings.**
    - Against the L40S, the RTX PRO 5000 uses 0.65× the energy for DRAM-bound softmax, 0.81× for MoE routing, and about the same (0.96–0.98×) for L2-resident runs.
    - The most efficient variant is the same on both GPUs in 24 of 32 groups.
    - At a fixed clock, energy rises 0.37% per °C (+9.5% from 34 to 65 °C). The decode layer rose 6.3% from 51 to 61 °C with no throttling. → §15, §17

## 1. Precision (fp32 / fp16 / bf16 / fp8 KV cache)

No bf16 kernel variant was measured anywhere (row-op CSVs hold only `float32` and `float16`); bf16 appears only as an input bit pattern for the MoE router logits, covered under *Real vs random inputs*.

### Row ops: Precision (fp32 vs fp16 I/O)

- **Claim:** At DRAM shapes, fp16 storage cuts softmax and LayerNorm energy per call by 45.6–55.3% (PyTorch fp32→fp16 and S7→S8 alike), tracking a ~50% cut in DRAM bytes; no bf16 variant was measured (dtypes in all CSVs are only `float32`/`float16`).
  - Evidence 1 (softmax 16384×4096): torch `results/NVIDIA_L40S/softmax_dram.csv:59` 232.4, `:74` 235.7, `:82` 236, `:98` 237.8, `:103` 233.8 (median **235.7 mJ**) vs torch_fp16 `results/NVIDIA_L40S/softmax_dram.csv:62` 115.1, `:78` 116.2, `:87` 116.2, `:93` 116.2, `:104` 116.2 (median **116.2 mJ**) (−50.7%); S7 `results/NVIDIA_L40S/softmax_dram.csv:66` 232.6, `:69` 234.1, `:81` 235.1, `:99` 234.8, `:109` 232.3 (median **234.1 mJ**) vs S8 `results/NVIDIA_L40S/softmax_dram.csv:65` 121.1, `:77` 121.1, `:85` 121.1, `:92` 119.9, `:110` 121.1 (median **121.1 mJ**) (−48.3%).
  - Evidence 2 (LayerNorm 16384×4096): torch `results/NVIDIA_L40S/layernorm_dram.csv:33` 225.6, `:39` 225.7, `:45` 226.4, `:52` 227.3, `:60` 224.2 (median **225.7 mJ**) vs torch_fp16 `results/NVIDIA_L40S/layernorm_dram.csv:32` 121, `:38` 121, `:49` 121.1, `:55` 121, `:61` 121.1 (median **121 mJ**) (−46.4%).
  - Evidence 3 (all DRAM shapes): `python -c "import pandas as pd; d=pd.read_csv('results/NVIDIA_L40S/softmax_dram.csv'); m=d[d.status=='ok'].groupby(['variant','M','N']).energy_per_call_j.median(); print((100*(m['torch_fp16']/m['torch']-1)).round(1).to_dict()); print((100*(m['S8_fp16_io/b256']/m['S7_fastmath/b256']-1)).round(1).to_dict())"` → torch→fp16 −45.6 to −50.7; S7→S8 −46.9 to −55.3. LayerNorm (`results/NVIDIA_L40S/layernorm_dram.csv`, torch only): −46.4 to −53.8.
  - Why (profile, softmax 16384×4096): DRAM bytes per call 533.2 MB for torch vs 267.5 MB for torch_fp16 (`results/NVIDIA_L40S/profile_softmax_main.csv:76`, `:84`); 533.8 MB for S7 vs 264.8 MB for S8 (`:60`, `:68`).

- **Claim:** In L2-resident shapes the fp16 gain is smaller and depends on row length: S7→S8 saves 43.9% at 128×32768 but only 3.7% at 4096×1024, where S8 is instruction-bound.
  - Evidence 1: 4096×1024: S7 `results/NVIDIA_L40S/softmax_l2.csv:3` 5.74, `:18` 5.794, `:31` 5.795, `:42` 5.796, `:53` 5.737 (median **5.794 mJ**) vs S8 `results/NVIDIA_L40S/softmax_l2.csv:11` 5.637, `:23` 5.579, `:29` 5.578, `:37` 5.634, `:51` 5.578 (median **5.579 mJ**) (−3.7%); 128×32768: S7 `results/NVIDIA_L40S/softmax_l2.csv:171` 5.091, `:175` 5.012, `:190` 5.092, `:203` 5.202, `:207` 5.056 (median **5.091 mJ**) vs S8 `results/NVIDIA_L40S/softmax_l2.csv:170` 2.801, `:181` 2.854, `:184` 2.915, `:195` 2.855, `:205` 2.873 (median **2.855 mJ**) (−43.9%).
  - Evidence 2 (all L2 shapes): the command above on `results/NVIDIA_L40S/softmax_l2.csv` → torch→fp16 −8.0 (1024×4096) to −40.1; S7→S8 −3.7 to −43.9. `results/NVIDIA_L40S/layernorm_l2.csv` torch→fp16 −24.1 to −33.8.
  - Why: at 4096×1024 S8 runs 123.2 thread-instructions/element with issue-active 87.2%, vs 38.3 for torch_fp16 (`results/NVIDIA_L40S/profile_softmax_main.csv:71`, `:87`).

- **Claim:** For MoE routing, fp16 I/O helps the custom kernel most when it is bandwidth-bound (R5→R6 −38.7% at 8 experts, DRAM) and much less when it is instruction-bound (−13.9% at 64 experts; −2.9% to −8.9% at L2 shapes); for PyTorch's routing it is nearly useless (−1.2% to −3.8% DRAM, −0.0% to +1.9% L2).
  - Evidence 1 (8 experts, DRAM): R5 `results/NVIDIA_L40S/moe_dram.csv:3` 174.2, `:18` 175.4, `:31` 174.5, `:42` 174.9, `:53` 175.6 (median **174.9 mJ**) vs R6 `results/NVIDIA_L40S/moe_dram.csv:11` 107.2, `:23` 107.1, `:29` 107.2, `:37` 107.1, `:51` 107.2 (median **107.2 mJ**) (−38.7%); torch `results/NVIDIA_L40S/moe_dram.csv:10` 5057, `:21` 4953, `:26` 5009, `:39` 5007, `:46` 5009 (median **5009 mJ**) vs torch_fp16 `results/NVIDIA_L40S/moe_dram.csv:4` 4949, `:20` 4947, `:24` 4950, `:38` 4946, `:48` 4901 (median **4947 mJ**) (−1.2%).
  - Evidence 2 (64 experts, DRAM): R5 `results/NVIDIA_L40S/moe_dram.csv:120` 236.8, `:126` 234.4, `:142` 236.7, `:151` 234.3, `:161` 236.5 (median **236.5 mJ**) vs R6 `results/NVIDIA_L40S/moe_dram.csv:116` 205.4, `:129` 203.6, `:140` 203.5, `:150` 201.6, `:166` 203.7 (median **203.6 mJ**) (−13.9%).
  - Evidence 3 (L2, 8 experts): torch `results/NVIDIA_L40S/moe_l2.csv:10` 293.5, `:21` 290.8, `:26` 293.5, `:39` 293.6, `:46` 293.7 (median **293.5 mJ**) vs torch_fp16 `results/NVIDIA_L40S/moe_l2.csv:4` 293.5, `:20` 293.4, `:24` 293.4, `:38` 293.4, `:48` 293.3 (median **293.4 mJ**) (−0.0%).
  - Evidence 4 (all): `python -c "import pandas as pd; [print(f, {k:(100*(m[b]/m[a]-1)).round(1).to_dict() for k,(a,b) in {'R5->R6':('R5_group_vec4/b256','R6_fp16_io/b256'),'torch':('torch','torch_fp16'),'logit_topk':('torch_logit_topk','torch_logit_topk_fp16')}.items()}) for f in ['moe_dram','moe_l2'] for m in [(lambda d: d[d.status=='ok'].groupby(['variant','N']).energy_per_call_j.median())(pd.read_csv('results/NVIDIA_L40S/'+f+'.csv'))]]"` → DRAM R5→R6 {8: −38.7, 16: −32.8, 64: −13.9, 256: −14.6}, torch {−1.2, −1.3, −3.2, −3.8}, logit_topk {−7.2, −7.4, −8.5, −11.5}; L2 R5→R6 {−8.9, −6.4, −2.9, −3.7}, torch {−0.0, +0.5, +1.3, +1.9}.
  - Why (profile, 8388608×8): torch runs 5 kernels per call and torch_fp16 6, at 3858.2 vs 3861.3 thread-instructions/element, and DRAM bytes only fall from 1.579 GB to 1.534 GB (−2.8%) (`results/NVIDIA_L40S/profile_moe_main.csv:81`, `:89`). At 64 experts R5→R6 cuts DRAM bytes 337.5 MB → 185.6 MB (−45%) but both run ~144 thread-instructions/element at ~73–74% issue-active (`:42`, `:66`).

### Decode: fp8 (e4m3) KV cache (D5, D7): energy

- **Claim:** Storing the KV cache in fp8 cuts energy and time by 46–47% (keb) or 42–43% (own harness) at every KV length tested (4k–32k, GQA), and by about 45% in MHA. Decode stays DRAM-bound with half the bytes. This holds at default clocks with all SMs. It does not hold well at low SM clocks or on 32 SMs (see the clock and SM-count sections).
  - Evidence 1 (keb medians, D5 vs D4):
    - L=4k: `experiments/final_results/l40s_keb/decode.log:103` 62.445 mJ vs `:106` 115.712 mJ, −46.0%.
    - L=16k: `experiments/final_results/l40s_keb/decode.log:51` 237.771 mJ (CSV `experiments/final_results/l40s_keb/decode_1_decode_gqa.csv:5` 0.237771 J, `:17` 0.235562 J, `:34` 0.237896 J) vs `experiments/final_results/l40s_keb/decode.log:53` 448.596 mJ, −47.0% energy and −47.2% time (677.7 vs 1283.1 µs).
    - L=32k: `experiments/final_results/l40s_keb/decode.log:151` 483.215 mJ vs `:154` 901.679 mJ, −46.4%.
    - MHA L=4k: `experiments/final_results/l40s_keb/decode.log:199` 216.574 mJ vs `:202` 392.346 mJ, −44.8%.
  - Evidence 2 (own Nov, means of 5 trials; D5 vs D4):
    - L=4k: `experiments/final_results/l40s_final/decode8/results_decode.csv:3` 71.1002 mJ vs `:2` 124.116 mJ, −42.7%.
    - L=16k: `experiments/final_results/l40s_final/decode8/results_decode.csv:7` 257.829 vs `:6` 445.788, −42.2%.
    - L=32k: `experiments/final_results/l40s_final/decode8/results_decode.csv:11` 488.621 vs `:10` 856.143, −42.9%.
    - MHA: `experiments/final_results/l40s_final/decode8/results_decode_mha.csv:3` 213.634 vs `:2` 368.518, −42.0%.
    - Same direction as keb.
  - Evidence 3 (why; keb Nsight `experiments/final_results/l40s_keb/ncu/profile_decode.csv:8` D5 vs `:6` D4):
    - `dram_x_min`: 0.504 vs 1.004.
    - `pct_peak_dram_bw`: 92.5 vs 96.8.
    - D5 does 2× the instruction work per byte: `warp_inst_per_dram_sector` 15.80 vs 7.68, `issue_active_pct` 28.7 vs 14.2.
    - D5 still runs at the 350 W cap (`experiments/final_results/l40s_keb/decode.log:51` 350.8 W).

### Decode: fp8 KV cache: accuracy cost

- **Claim:** With no scaling factor, the e4m3 cache raises the decode output error by roughly 140–165× over the fp16 cache (keb normalised max error 0.037–0.060, versus 0.00025–0.00036). This was measured only on synthetic N(0,1) K/V against an fp64 reference. No model-level quality measurement (perplexity or generation) exists in the repo.
  - Evidence 1 (keb `errors` JSON, field `norm_err_vs_fp16_cache` = max|diff| / max|ref|, definition at `experiments/keb_integration/ours.py:115-117`):

    | Shape | D5 / D7 | D4 (fp16) | Ratio |
    |---|---|---|---|
    | GQA L=4k | 0.037443 (`experiments/final_results/l40s_keb/decode_2_decode_gqa.csv:4`) | 0.000246 (`:8`) | 152× |
    | GQA L=16k | 0.038342 (`experiments/final_results/l40s_keb/decode_1_decode_gqa.csv:5`) | 0.00027 (`:11`) | 142× |
    | GQA L=32k | 0.059584 (`experiments/final_results/l40s_keb/decode_3_decode_gqa.csv:4`) | 0.000364 (`:8`) | 164× |
    | MHA L=4k | 0.048228 (`experiments/final_results/l40s_keb/decode_4_decode_mha.csv:4`) | 0.000238 (`:8`) | — |
  - Evidence 2 (own Nov, max abs error vs the fp16-cache reference, column `err_vs_fp16_cache`):
    - D5: 0.0223 / 0.0116 / 0.00891 at L=4k/16k/32k (`experiments/final_results/l40s_final/decode8/results_decode.csv:3`, `:7`, `:11`).
    - D4: 5.98e-05 / 3.04e-05 / 2.90e-05 (`experiments/final_results/l40s_final/decode8/results_decode.csv:2`, `:6`, `:10`).
    - Against an fp8-cache reference the fp8 kernel itself is accurate (`max_abs_err` 9.08e-05 at `experiments/final_results/l40s_final/decode8/results_decode.csv:3`). So the error comes entirely from quantising the cache.
  - Evidence 3 (no real-model result): `experiments/rigor_checks/fp8_quality/fp8kv_quality.py` (perplexity and greedy-match on Llama) and `experiments/rigor_checks/rigor/fp8_emul.py` only print or write `fp8kv_quality.json`. Neither output exists anywhere in the repo: a grep for `perplexity fp16 cache`, `ppl_fp8_cache` and `repro N(0,1)` matches only the two scripts.

### Conv: TF32 tensor cores (a precision change, not a ladder rung)

- **Claim:** Letting cuDNN use TF32 tensor cores cuts energy per call to 0.48-0.73x of the FP32 cuDNN baseline (K0, `cudnn.benchmark=True`) on the four layers, at a looser tolerance (1e-2 vs 1e-3).
  - Evidence 1: K0 vs TF32 (`experiments/conv/results_torch.csv`): 56 `:2` 230.92 us, 67.3013 mJ vs `:4` 158.909 us, 49.1961 mJ (0.73x); 28 `:6` 76.9603 vs `:8` 36.8025 (0.48x); 14 `:10` 68.4891 vs `:12` 33.4516 (0.49x); 7 `:14` 72.4714 vs `:16` 39.3529 (0.54x). tol column 1e-02 on the TF32 rows, 1e-03 on K0.
  - Evidence 2: `tensor_active_pct` 50.76 / 60.53 / 73.28 / 76.01 for TF32 (`experiments/conv/ncu_metrics_torch.csv:5`, `:9`, `:13`, `:17`) vs 0.0 for K0 (`:2`, `:6`, `:10`, `:14`).
  - **On the RTX PRO 5000:** TF32 uses 0.62–0.84x K0's energy, a smaller saving than the L40S's 0.48–0.73x: 56 `results/RTX_5000/conv_rtx/results_torch.csv:4` 44.2148 vs `:2` 52.3700 mJ (0.84x); 28 `:8` 29.3355 vs `:6` 41.7518 (0.70x); 14 `:12` 27.1230 vs `:10` 44.0820 (0.62x); 7 `:16` 31.9005 vs `:14` 45.7529 mJ (0.70x). Tolerance is 1e-02 on TF32 and 1e-03 on K0. The tensor-pipe activity behind it is not measured on the RTX (no Nsight run).

## 2. Data size relative to L2

### Row ops: Data size relative to L2 (256 MB DRAM shapes vs 16 MB L2 shapes)

- **Claim:** For coalesced row kernels (softmax S2–S4, S7, S8, torch, torch_fp16; LayerNorm L1–L3, torch, torch_fp16), each byte costs 1.4–4.6× less energy when the 16 MB tensor stays in L2 than when the 256 MB tensor streams from DRAM at the same row length N; for the four PyTorch MoE routing variants the ratio is only 0.94–1.21 (not memory-bound), and for the naive one-thread-per-row kernels (S0, S1, L0) at N ≥ 4096 the L2 shape is 3.7–8.6× *more* expensive per byte (only 1–16 SMs have work).
  - Evidence 1 (best case, LayerNorm L3, N = 32768): DRAM 2048×32768 `results/NVIDIA_L40S/layernorm_dram.csv:93` 279.7, `:98` 271.8, `:106` 277, `:112` 277.6, `:118` 280.3 (median **277.6 mJ**); L2 128×32768 `results/NVIDIA_L40S/layernorm_l2.csv:93` 3.914, `:98` 3.853, `:106` 3.769, `:112` 3.76, `:118` 3.751 (median **3.769 mJ**) → 277.6 / (16 × 3.769) = 4.60 (16 = ratio of rows, hence of bytes).
  - Evidence 2 (naive, softmax S0, N = 16384): DRAM 4096×16384 `results/NVIDIA_L40S/softmax_dram.csv:116` 1877, `:127` 1853, `:141` 1891, `:147` 1883, `:159` 1898 (median **1883 mJ**); L2 256×16384 `results/NVIDIA_L40S/softmax_l2.csv:116` 953.9, `:127` 957.8, `:141` 961, `:147` 932.2, `:159` 956 (median **956 mJ**) → 1883 / (16 × 956.0) = 0.123, i.e. 8.1× more per byte in the L2 shape, at `results/NVIDIA_L40S/softmax_l2.csv:116` 115.7, `:127` 116.1, `:141` 116.6, `:147` 113, `:159` 115.9 (median **115.9 W**). Profile: S0 at 256×16384 has 1 SM with work and 32 sectors per load request (`results/NVIDIA_L40S/profile_softmax_main.csv:6`).
  - Evidence 3 (PyTorch MoE, 8 experts): DRAM `results/NVIDIA_L40S/moe_dram.csv:10` 5057, `:21` 4953, `:26` 5009, `:39` 5007, `:46` 5009 (median **5009 mJ**); L2 `results/NVIDIA_L40S/moe_l2.csv:10` 293.5, `:21` 290.8, `:26` 293.5, `:39` 293.6, `:46` 293.7 (median **293.5 mJ**) → 5009 / (16 × 293.5) = 1.07.
  - Evidence 4 (all variants): `python -c "import pandas as pd; R='results/NVIDIA_L40S/'; g=lambda n: (lambda d: d[d.status=='ok'].groupby(['variant','N']).agg(E=('energy_per_call_j','median'),M=('M','first')))(pd.read_csv(R+n+'.csv')); [print(w, ((lambda a,b: a.E/b.E/(a.M/b.M))(g(w+'_dram'),g(w+'_l2'))).round(2).unstack('N').to_string()) for w in ['softmax','layernorm','moe']]"` (DRAM energy per byte ÷ L2 energy per byte). Coalesced set: softmax S2 2.43–2.70, S3 1.91–2.93, S4 2.04–3.25, S7 2.65–3.81, S8 1.46–2.91, torch 2.53–3.84, torch_fp16 1.36–2.61; LayerNorm L1 2.47–2.79, L2 2.48–3.12, L3 3.67–4.60, torch 3.11–3.57, torch_fp16 2.09–2.64. Naive at N ≥ 4096: S0 0.12–0.26, S1 0.12–0.27, L0 0.12–0.23 (reciprocals 3.7–8.6). MoE torch, torch_fp16, torch_logit_topk, torch_logit_topk_fp16: 0.94–1.21; MoE R5 falls from 3.07 (8 experts) to 1.28 (256 experts).

## 3. DRAM and L2 traffic

The fitted per-byte costs (pJ per DRAM byte vs per L2 byte) are under *Energy model*; the conv im2col buffer's cost per extra DRAM byte is under *Kernel design ladders → Conv*.

### Row ops: DRAM/L2 traffic and row length

- **Claim:** Re-reading rows from DRAM costs energy even when instructions fall: S5 (one warp per row) uses 29.8% more energy than S3 at softmax 16384×4096 (DRAM) while executing 33% fewer instructions per element, because its DRAM traffic is 1.41× the minimum vs 0.995×.
  - Evidence 1: S3 `results/NVIDIA_L40S/softmax_dram.csv:57` 242.3, `:71` 242.3, `:88` 242.2, `:97` 242.3, `:106` 242.4 (median **242.3 mJ**) vs S5 `results/NVIDIA_L40S/softmax_dram.csv:60` 312.2, `:68` 315.2, `:84` 315.6, `:91` 314.4, `:102` 311.9 (median **314.4 mJ**) (+29.8%); time S3 `results/NVIDIA_L40S/softmax_dram.csv:57` 692.6, `:71` 692.7, `:88` 693, `:97` 693, `:106` 693 (median **693 µs**) vs S5 `results/NVIDIA_L40S/softmax_dram.csv:60` 1013, `:68` 1012, `:84` 1012, `:91` 1012, `:102` 1013 (median **1012 µs**) (+46%).
  - Evidence 2 (profile): S5 757.7 MB DRAM per call (1.411× min), L2 hit 39.0%, 49.5 thread-instructions/element (`results/NVIDIA_L40S/profile_softmax_main.csv:44`) vs S3 534.2 MB (0.995×), L2 hit 66.0%, 73.4 (`:28`).

- **Claim:** Row length decides whether our 256-thread block kernels beat PyTorch from DRAM: S7 matches torch at N = 4096 (−0.7% energy) but uses 16.6% more at N = 16384 and 26.1% more at N = 32768, because its DRAM traffic rises to 1.107× and 1.441× the minimum while PyTorch's stays at 0.993–0.994×.
  - Evidence 1 (N = 32768, 2048×32768): S7 `results/NVIDIA_L40S/softmax_dram.csv:171` 298.8, `:175` 289.8, `:190` 297.6, `:203` 298.4, `:207` 294.6 (median **297.6 mJ**) vs torch `results/NVIDIA_L40S/softmax_dram.csv:172` 240.8, `:182` 241.3, `:186` 236.1, `:200` 230.9, `:208` 235.7 (median **236.1 mJ**) (+26.1%); time S7 `results/NVIDIA_L40S/softmax_dram.csv:171` 1012, `:175` 1012, `:190` 1012, `:203` 1012, `:207` 1012 (median **1012 µs**) vs torch `results/NVIDIA_L40S/softmax_dram.csv:172` 689.1, `:182` 689.6, `:186` 689.8, `:200` 688, `:208` 689.1 (median **689.1 µs**) (+46.9%).
  - Evidence 2 (N = 16384, 4096×16384): S7 `results/NVIDIA_L40S/softmax_dram.csv:122` 264.2, `:130` 263.5, `:138` 269.9, `:148` 266.5, `:155` 269.5 (median **266.5 mJ**) vs torch `results/NVIDIA_L40S/softmax_dram.csv:113` 226, `:128` 222.7, `:139` 228.6, `:149` 229.2, `:158` 231 (median **228.6 mJ**) (+16.6%). N = 4096: S7 234.1 vs torch 235.7 mJ (rows in the Precision section) (−0.7%).
  - Evidence 3 (profile DRAM ×min): S7 0.994 at 16384×4096, 1.107 at 4096×16384, 1.441 at 2048×32768 (`results/NVIDIA_L40S/profile_softmax_main.csv:60`, `:64`, `:61`); torch 0.993, 0.993, 0.994 (`:76`, `:80`, `:77`).
  - Same pattern in LayerNorm reversed: at 4096×16384 PyTorch's DRAM traffic is 1.452× min vs L3's 1.130× (`results/NVIDIA_L40S/profile_layernorm_main.csv:40`, `:32`), and torch uses 19.2% more energy: torch `results/NVIDIA_L40S/layernorm_dram.csv:64` 292.9, `:73` 293.9, `:76` 292.5, `:83` 294.5, `:90` 293.9 (median **293.9 mJ**) vs L3 `results/NVIDIA_L40S/layernorm_dram.csv:66` 248.2, `:72` 246.3, `:79` 246.7, `:82` 246.6, `:89` 246.2 (median **246.6 mJ**).

## 4. Kernel design ladders

Each step's definition is in the *Appendix* at the end. Unless a claim says otherwise the kernel-energy-bench (keb) rerun is the reference and the own-harness runs agree in direction (exceptions are listed under *Measurement validity and harness agreement* and *Caveats*).

### Row ops: Softmax ladder (S0–S8)

Full table of step changes (every DRAM and L2 shape, default clock): `python -c "import pandas as pd; R='results/NVIDIA_L40S/'; m=lambda f: (lambda d: d[d.status=='ok'].groupby(['variant','M','N']).energy_per_call_j.median().unstack('variant'))(pd.read_csv(R+f+'.csv')); [print(f, a, '->', b, (100*(m(f)[b+'/b256']/m(f)[a+'/b256']-1)).round(1).to_dict()) for f in ['softmax_dram','softmax_l2'] for a,b in [('S0_naive','S1_online'),('S1_online','S2_block_smem'),('S2_block_smem','S3_block_shfl'),('S3_block_shfl','S4_block_vec4'),('S3_block_shfl','S5_warp_per_row'),('S3_block_shfl','S6_smem_cache'),('S3_block_shfl','S7_fastmath')]]"`

- **Claim (S0→S1, online softmax, 3 passes → 2):** −15.8% to −20.8% energy at all 8 shapes, with average power changing only −0.2% to +4.2%, so energy follows time; DRAM traffic drops from 2.0× to 1.5× the minimum.
  - Evidence 1 (16384×4096): S0 `results/NVIDIA_L40S/softmax_dram.csv:58` 1060, `:75` 1069, `:83` 1075, `:100` 1067, `:111` 1060 (median **1067 mJ**) vs S1 `results/NVIDIA_L40S/softmax_dram.csv:67` 901.8, `:70` 905, `:79` 893.5, `:96` 892.2, `:107` 898.3 (median **898.3 mJ**) (−15.8%).
  - Evidence 2: command above → DRAM {−19.4, −19.1, −15.8, −20.8}, L2 {−18.7, −20.2, −18.8, −18.6}. Power: `python -c "import pandas as pd; [print(f, (lambda m: (100*(m['S1_online/b256']/m['S0_naive/b256']-1)).round(1).to_dict())(pd.read_csv('results/NVIDIA_L40S/'+f+'.csv').pipe(lambda d: d[d.status=='ok']).groupby(['variant','M','N']).avg_power_w.median())) for f in ['softmax_dram','softmax_l2']]"` → DRAM {+0.9, +0.5, +0.2, +4.2}, L2 {−0.2, +0.7, +1.0, +1.8} (%); e.g. 16384×4096 S0 `results/NVIDIA_L40S/softmax_dram.csv:58` 268.3, `:75` 270.7, `:83` 272.2, `:100` 269.9, `:111` 268.3 (median **269.9 W**) vs S1 `results/NVIDIA_L40S/softmax_dram.csv:67` 271.4, `:70` 272.4, `:79` 269, `:96` 268.5, `:107` 270.4 (median **270.4 W**). Profile: DRAM 1076 MB (2.005× min) for S0 vs 808 MB (1.504×) for S1 (`results/NVIDIA_L40S/profile_softmax_main.csv:4`, `:12`).

- **Claim (S1→S2, block per row with coalesced loads):** the biggest single step, −73.1% to −99.2% energy, even though power rises (e.g. 117 W → 256 W at 128×32768) because all SMs get work.
  - Evidence 1 (128×32768, L2): S1 `results/NVIDIA_L40S/softmax_l2.csv:167` 792.6, `:176` 795.9, `:185` 808.4, `:197` 806.8, `:204` 821.3 (median **806.8 mJ**) at `results/NVIDIA_L40S/softmax_l2.csv:167` 115.1, `:176` 115.6, `:185` 117.4, `:197` 117.2, `:204` 119.3 (median **117.2 W**); S2 `results/NVIDIA_L40S/softmax_l2.csv:166` 7.623, `:178` 7.678, `:193` 7.696, `:196` 7.745, `:212` 7.892 (median **7.696 mJ**) at `results/NVIDIA_L40S/softmax_l2.csv:166` 253.4, `:178` 255.2, `:193` 255.8, `:196` 257.4, `:212` 262.3 (median **255.8 W**) (−99.0% energy).
  - Evidence 2 (16384×4096, DRAM): S1 898.3 mJ (above) vs S2 `results/NVIDIA_L40S/softmax_dram.csv:61` 244.3, `:73` 239.6, `:80` 240.6, `:90` 242, `:108` 241.7 (median **241.7 mJ**) (−73.1%).
  - Why: S1 at 128×32768 has 1 SM with work and 32 sectors per load request (`results/NVIDIA_L40S/profile_softmax_main.csv:11`); S2 has 128 SMs and 4 sectors per request (`:19`).

- **Claim (S2→S3, warp shuffles):** no effect from DRAM (+0.1% to +1.6%), but +41.2% energy at the short-row L2 shape 4096×1024, where the shuffle all-reduce nearly doubles instructions.
  - Evidence 1: 4096×1024: S2 `results/NVIDIA_L40S/softmax_l2.csv:9` 5.686, `:19` 5.686, `:25` 5.689, `:35` 5.631, `:54` 5.689 (median **5.686 mJ**) vs S3 `results/NVIDIA_L40S/softmax_l2.csv:6` 8.026, `:14` 7.952, `:33` 8.034, `:45` 8.098, `:50` 8.024 (median **8.026 mJ**) (+41.2%). Command: DRAM {+1.1, +1.6, +0.3, +0.1}; L2 {+2.0, −0.4, −10.4, +41.2}.
  - Why: 83.9 → 151.2 thread-instructions/element, issue-active 66.1% → 88.6% (`results/NVIDIA_L40S/profile_softmax_main.csv:23`, `:31`).

- **Claim (S3→S4, float4 loads):** no effect from DRAM (−1.6% to +1.8%); −4.6% to −21.0% in L2 shapes.
  - Evidence: 128×32768 L2: S3 `results/NVIDIA_L40S/softmax_l2.csv:164` 7.873, `:183` 7.805, `:188` 7.827, `:201` 7.847, `:210` 7.884 (median **7.847 mJ**) vs S4 `results/NVIDIA_L40S/softmax_l2.csv:169` 6.001, `:177` 6.153, `:187` 6.203, `:202` 6.355, `:211` 6.366 (median **6.203 mJ**) (−21.0%). Command: DRAM {−1.5, −1.6, −0.3, +1.8}; L2 {−21.0, −14.5, −7.1, −4.6}.

- **Claim (S3→S5, one warp per row):** helps only at N = 1024 (−35.1% at 4096×1024 L2; −0.5% at 65536×1024 DRAM) and hurts everywhere else: +10% to +30% from DRAM, +47% to +279% in L2 with few rows.
  - Evidence 1: 4096×1024: S3 8.026 mJ (above) vs S5 `results/NVIDIA_L40S/softmax_l2.csv:8` 5.216, `:16` 5.157, `:30` 5.209, `:36` 5.156, `:56` 5.206 (median **5.206 mJ**) (−35.1%); 128×32768: S3 7.847 mJ (above) vs S5 `results/NVIDIA_L40S/softmax_l2.csv:168` 28.52, `:180` 29.67, `:191` 29.76, `:194` 29.7, `:213` 30.41 (median **29.7 mJ**) (+278.5%).
  - Evidence 2: command → DRAM {+10.0, +18.6, +29.8, −0.5}; L2 {+278.5, +167.2, +46.9, −35.1}. Profile at 128×32768: S5 has 16 SMs with work vs 128 for S3 (`results/NVIDIA_L40S/profile_softmax_main.csv:43`, `:27`).

- **Claim (S3→S6, row cached in shared memory):** ±1.2% from DRAM, −8.8% at 1024×4096 in L2, and it cannot run N ≥ 16384 at block 256 (see Caveats).
  - Evidence: command → DRAM {16384×4096: +1.2, 65536×1024: +1.1}; L2 {1024×4096: −8.8, 4096×1024: +0.7}.

- **Claim (S3→S7, `__expf` + reciprocal):** −16.2% to −35.1% energy in L2 shapes; from DRAM only −0.1% to −4.3% at default (cap hides it) but −7.3% to −8.0% at locked clocks (see SM clock locks).
  - Evidence: command → DRAM {−1.7, −4.3, −3.4, −0.1}; L2 {−35.1, −29.3, −16.2, −27.8}.

- **Claim (S7→S8, fp16 I/O):** see Precision.

### Row ops: LayerNorm ladder (L0–L3)

Command: `python -c "import pandas as pd; R='results/NVIDIA_L40S/'; m=lambda f: (lambda d: d[d.status=='ok'].groupby(['variant','M','N']).energy_per_call_j.median().unstack('variant'))(pd.read_csv(R+f+'.csv')); [print(f, a, '->', b, (100*(m(f)[b+'/b256']/m(f)[a+'/b256']-1)).round(1).to_dict()) for f in ['layernorm_dram','layernorm_l2'] for a,b in [('L0_naive','L1_block_smem'),('L1_block_smem','L2_block_shfl'),('L2_block_shfl','L3_block_vec4')]]"`

- **Claim (L0→L1, block per row):** −75.8% to −99.4% energy at all 8 shapes.
  - Evidence: command → DRAM {−90.8, −85.7, −75.8, −80.7}; L2 {−99.2, −99.4, −97.8, −91.8}.

- **Claim (L1→L2, warp shuffles):** small from DRAM (−0.5% to −3.8%); up to −23.2% in L2 at N = 1024. (Unlike softmax S3, LayerNorm's shuffles add plain floats, no `exp` per combine.)
  - Evidence: command → DRAM {−0.5, −0.7, −1.9, −3.8}; L2 {−1.1, −1.6, −5.3, −23.2}.

- **Claim (L2→L3, float4):** "same speed, cheaper" from DRAM: −3.1% to −5.3% energy with time −1.4% to +2.6%; −30.4% to −47.8% in L2 shapes. L3 is the cheapest fp32 LayerNorm at every shape.
  - Evidence 1 (16384×4096 DRAM): L2 `results/NVIDIA_L40S/layernorm_dram.csv:34` 220.9, `:40` 220.1, `:44` 220.9, `:54` 220.6, `:57` 219.2 (median **220.6 mJ**) vs L3 `results/NVIDIA_L40S/layernorm_dram.csv:35` 206.4, `:42` 209.8, `:48` 208.8, `:51` 208.3, `:56` 210.2 (median **208.8 mJ**) (−5.3%); time L2 `results/NVIDIA_L40S/layernorm_dram.csv:34` 686.6, `:40` 686.6, `:44` 686.5, `:54` 686.6, `:57` 686.6 (median **686.6 µs**) vs L3 `results/NVIDIA_L40S/layernorm_dram.csv:35` 676.6, `:42` 689.3, `:48` 676.8, `:51` 689.4, `:56` 676.6 (median **676.8 µs**) (−1.4%). At 900 MHz: L2 `results/NVIDIA_L40S/layernorm_clocks.csv:307` 156.4, `:310` 156.8, `:319` 158.3, `:320` 158.6, `:327` 158.5 (median **158.3 mJ**) vs L3 148.2 mJ (rows under SM clock locks) (−6.4%).
  - Evidence 2: command → DRAM {−3.1, −4.8, −5.3, −4.0}; L2 {−47.8, −34.5, −32.0, −30.4}.
  - Why: 32.3 → 13.5 thread-instructions/element at 16384×4096, same DRAM traffic (0.995× vs 0.994× min) (`results/NVIDIA_L40S/profile_layernorm_main.csv:20`, `:28`).

### Row ops: MoE routing ladder (R0–R6) and PyTorch baselines

Command: `python -c "import pandas as pd; R='results/NVIDIA_L40S/'; m=lambda f: (lambda d: d[d.status=='ok'].groupby(['variant','N']).energy_per_call_j.median().unstack('variant'))(pd.read_csv(R+f+'.csv')); [print(f, a, '->', b, (100*(m(f)[b+'/b256']/m(f)[a+'/b256']-1)).round(1).to_dict()) for f in ['moe_dram','moe_l2'] for a,b in [('R0_naive','R1_logit_topk'),('R1_logit_topk','R2_reg_topk'),('R2_reg_topk','R3_warp_row'),('R3_warp_row','R4_group_row'),('R4_group_row','R5_group_vec4')]]"` (keys = number of experts N).

- **Claim (custom vs PyTorch):** the best fp32 custom kernel uses 5.7–28.6× less energy than PyTorch's fp32 HF routing at DRAM shapes and 7.7–82.5× less at L2 shapes; in fp16, R6 vs torch_fp16 is 6.3–46.2× (DRAM) and 7.4–90.5× (L2).
  - Evidence 1 (8 experts, DRAM): torch 5009 mJ vs R5 174.9 mJ (rows under Precision) → 28.6×.
  - Evidence 2 (256 experts, DRAM): torch `results/NVIDIA_L40S/moe_dram.csv:176` 1163, `:182` 1163, `:197` 1152, `:205` 1162, `:217` 1152 (median **1162 mJ**) vs R5 `results/NVIDIA_L40S/moe_dram.csv:172` 161.7, `:186` 163.3, `:193` 161.7, `:206` 163.2, `:219` 161.8 (median **161.8 mJ**) → 7.2×.
  - Evidence 3 (all): `python -c "import pandas as pd; d=pd.read_csv('results/NVIDIA_L40S/moe_dram.csv'); m=d[d.status=='ok'].groupby(['variant','N']).energy_per_call_j.median().unstack('variant'); r=m.filter(regex='^R[0-5]'); print((m['torch']/r.min(axis=1)).round(1).to_dict(), r.idxmin(axis=1).to_dict(), (m['torch_fp16']/m['R6_fp16_io/b256']).round(1).to_dict())"` → DRAM {8: 28.6, 16: 16.1, 64: 5.7, 256: 7.2} (best = R5, R5, R2, R5), fp16 {46.2, 23.7, 6.3, 8.1}; `results/NVIDIA_L40S/moe_l2.csv` → {82.5, 29.5, 7.7, 7.7} (R5, R5, R2, R4), fp16 {90.5, 31.6, 7.4, 8.1}.
  - Why: PyTorch runs 5 kernels per call and 3858.2 thread-instructions/element at 8388608×8, with 3.92× the minimum DRAM traffic (`results/NVIDIA_L40S/profile_moe_main.csv:81`); R5 is 1 kernel, 44.4 thread-instructions/element, 1.004× (`:49`).

- **Claim (R0→R1, top-k on logits, skip the full softmax):** −7.2% to −29.9% energy at every shape.
  - Evidence: L2 8 experts: R0 `results/NVIDIA_L40S/moe_l2.csv:9` 7.992, `:19` 8.086, `:25` 7.988, `:35` 7.995, `:54` 8.005 (median **7.995 mJ**) vs R1 `results/NVIDIA_L40S/moe_l2.csv:6` 5.601, `:14` 5.605, `:33` 5.546, `:45` 5.602, `:50` 5.549 (median **5.601 mJ**) (−29.9%). Command → DRAM {8: −8.3, 16: −21.3, 64: −7.2, 256: −14.8}; L2 {−29.9, −18.2, −23.5, −25.4}.

- **Claim (R1→R2, one-pass register top-k):** worthless at 8 experts from DRAM (+0.6%) but −90.1% at 64 experts.
  - Evidence: 64 experts DRAM: R1 `results/NVIDIA_L40S/moe_dram.csv:114` 2334, `:127` 2334, `:144` 2331, `:145` 2333, `:164` 2334 (median **2334 mJ**) vs R2 `results/NVIDIA_L40S/moe_dram.csv:119` 231.5, `:130` 231.5, `:134` 231.5, `:153` 233.7, `:163` 233.6 (median **231.5 mJ**) (−90.1%); 8 experts DRAM: R1 `results/NVIDIA_L40S/moe_dram.csv:6` 175.3, `:14` 175.2, `:33` 175.2, `:45` 175.2, `:50` 175.2 (median **175.2 mJ**) vs R2 `results/NVIDIA_L40S/moe_dram.csv:12` 176.2, `:15` 174.5, `:27` 176.3, `:44` 176.2, `:52` 176.4 (median **176.2 mJ**) (+0.6%). Command → DRAM {+0.6, −47.3, −90.1, −88.3}; L2 {−30.1, −67.9, −83.0, −86.9}.

- **Claim (R2→R3, a whole warp per token):** sign flips with expert count: +440.5% energy at 8 experts and −60.0% at 256 experts (DRAM); +1200% and −29.8% at L2 shapes.
  - Evidence 1 (8 experts): R2 176.2 mJ (above) vs R3 `results/NVIDIA_L40S/moe_dram.csv:8` 952.4, `:16` 961.1, `:30` 943.8, `:36` 960.7, `:56` 952.6 (median **952.6 mJ**); L2: R2 `results/NVIDIA_L40S/moe_l2.csv:12` 3.919, `:15` 3.918, `:27` 3.879, `:44` 3.917, `:52` 3.879 (median **3.917 mJ**) vs R3 `results/NVIDIA_L40S/moe_l2.csv:8` 50.95, `:16` 50.92, `:30` 50.91, `:36` 50.94, `:56` 50.91 (median **50.92 mJ**).
  - Evidence 2 (256 experts): R2 `results/NVIDIA_L40S/moe_dram.csv:174` 413, `:178` 413.9, `:190` 411, `:200` 413.8, `:221` 403.9 (median **413 mJ**) vs R3 `results/NVIDIA_L40S/moe_dram.csv:168` 164.9, `:184` 164.9, `:199` 168, `:204` 165, `:218` 166.5 (median **165 mJ**); L2: R2 `results/NVIDIA_L40S/moe_l2.csv:174` 11.08, `:178` 11.27, `:190` 11.49, `:200` 11.34, `:221` 11.25 (median **11.27 mJ**) vs R3 `results/NVIDIA_L40S/moe_l2.csv:168` 7.915, `:184` 7.837, `:199` 7.841, `:204` 7.918, `:218` 7.918 (median **7.915 mJ**). Command → DRAM {+440.5, +360.0, +75.5, −60.0}; L2 {+1200.1, +566.5, +100.1, −29.8}.
  - Why: at 8 experts a warp per 8-logit row runs 727.0 vs 67.0 thread-instructions/element (`results/NVIDIA_L40S/profile_moe_main.csv:33`, `:25`); at 256 experts R2's one-thread-per-token loads are uncoalesced (32 sectors/request, L2 traffic 3.77× min, issue-active 14.3%, `:21`) vs R3's 4 sectors/request, 1.41×, 63.8% (`:29`); at 16384×256 R2 leaves the GPU 16% occupied on 64 SMs (`:19`).

- **Claim (R3→R4, lanes per token sized to E):** −78% to −93% at 8/16 experts, −39% to −45% at 64, and no change at 256 experts (+1.4% DRAM, −0.5% L2), where R4 picks G = 32 lanes, i.e. the same layout as R3.
  - Evidence: 16 experts DRAM: R3 `results/NVIDIA_L40S/moe_dram.csv:60` 811, `:68` 818.8, `:84` 811, `:91` 818.9, `:102` 819.5 (median **818.8 mJ**) vs R4 `results/NVIDIA_L40S/moe_dram.csv:64` 179, `:76` 177.3, `:89` 179, `:95` 179.1, `:101` 179 (median **179 mJ**) (−78.1%); 256 experts DRAM: R3 165.0 mJ (above) vs R4 `results/NVIDIA_L40S/moe_dram.csv:175` 167.2, `:180` 165.7, `:191` 167.3, `:209` 167.3, `:212` 167.3 (median **167.3 mJ**) (+1.4%). Command → DRAM {−81.5, −78.1, −38.9, +1.4}; L2 {−92.8, −85.8, −44.9, −0.5}. Profile at 262144×256: R3 and R4 both 105.6 thread-instructions/element, 1.41× min L2 traffic (`results/NVIDIA_L40S/profile_moe_main.csv:29`, `:37`).

- **Claim (R4→R5, float4 loads):** small: −0.5% to −5.3% (DRAM), +0.2% to −5.3% (L2).
  - Evidence: command → DRAM {−0.5, −2.4, −4.7, −3.3}; L2 {−3.1, −5.3, −0.8, +0.2}.

- **Claim (R5→R6, fp16 I/O):** see Precision.

### Row ops: MoE fusion ablation (R5 vs R5_split_norm vs R5_split_softmax, `results/NVIDIA_L40S/moe_fusion.csv`)

- **Claim:** Splitting R5 so that a full M×E softmax is written and re-read (`R5_split_softmax`) raises energy by 66.8–144.5% at DRAM shapes and 24.8–84.6% at L2 shapes (default clock), tracking 2.3–2.9× the minimum DRAM traffic; splitting off only the renormalisation with an M×k intermediate (`R5_split_norm`) costs +26.4%/+34.1% at 8/16 experts but is 2.4–4.7% *cheaper* than the fused kernel at 64/256 experts (DRAM, default).
  - Evidence 1 (8 experts, 8388608×8, default): R5 `results/NVIDIA_L40S/moe_fusion.csv:2` 175.1, `:7` 175.5, `:10` 175.5, `:12` 175.6, `:16` 175.6 (median **175.5 mJ**); split_norm `results/NVIDIA_L40S/moe_fusion.csv:4` 223.3, `:5` 222, `:8` 221.7, `:11` 221.6, `:14` 221.9 (median **221.9 mJ**) (+26.4%); split_softmax `results/NVIDIA_L40S/moe_fusion.csv:3` 400, `:6` 402.2, `:9` 404.6, `:13` 402.2, `:15` 403.1 (median **402.2 mJ**) (+129.1%).
  - Evidence 2 (256 experts, 262144×256, default): R5 `results/NVIDIA_L40S/moe_fusion.csv:48` 163.9, `:51` 162.4, `:55` 162.4, `:57` 162.3, `:60` 163.9 (median **162.4 mJ**); split_norm `results/NVIDIA_L40S/moe_fusion.csv:49` 154.8, `:52` 153.4, `:54` 154.9, `:56` 153.4, `:61` 154.8 (median **154.8 mJ**) (−4.7%); split_softmax `results/NVIDIA_L40S/moe_fusion.csv:47` 366.7, `:50` 366.8, `:53` 366.8, `:58` 366.4, `:59` 366.7 (median **366.7 mJ**) (+125.8%).
  - Evidence 3 (same at 900 MHz, so not a power-cap artefact): 8 experts R5 `results/NVIDIA_L40S/moe_fusion.csv:124` 126, `:125` 126.4, `:128` 126.9, `:131` 127.2, `:136` 127.4 (median **126.9 mJ**), split_norm `results/NVIDIA_L40S/moe_fusion.csv:122` 158.9, `:126` 160.1, `:130` 160.5, `:132` 160.9, `:134` 161 (median **160.5 mJ**) (+26.5%), split_softmax `results/NVIDIA_L40S/moe_fusion.csv:123` 288.4, `:127` 290.4, `:129` 291.1, `:133` 291.8, `:135` 291.9 (median **291.1 mJ**) (+129.4%); 256 experts R5 `results/NVIDIA_L40S/moe_fusion.csv:168` 196.4, `:170` 196.1, `:173` 195.9, `:177` 195.5, `:181` 195.4 (median **195.9 mJ**), split_norm `results/NVIDIA_L40S/moe_fusion.csv:169` 189.4, `:172` 189.1, `:174` 188.9, `:176` 188.7, `:180` 188.7 (median **188.9 mJ**) (−3.6%; time `results/NVIDIA_L40S/moe_fusion.csv:169` 773.6, `:172` 773.6, `:174` 773.6, `:176` 773.6, `:180` 773.6 (median **773.6 µs**) vs R5 788.6 µs).
  - Evidence 4 (all shapes and both clocks, % vs fused R5): `python -c "import pandas as pd; d=pd.read_csv('results/NVIDIA_L40S/moe_fusion.csv'); d=d[d.status=='ok']; d['lock']=d.sm_lock_mhz.fillna(0); m=d.groupby(['lock','M','N','variant']).energy_per_call_j.median().unstack('variant'); r=m['R5_group_vec4/b256']; print((100*(m.div(r,axis=0)-1)).round(1)[['R5_split_norm/b256','R5_split_softmax/b256']].to_string())"` → default DRAM split_norm {8: +26.4, 16: +34.1, 64: −2.4, 256: −4.7}, split_softmax {+129.1, +144.5, +66.8, +125.8}; default L2 split_norm {+25.1, +26.9, +12.6, +2.7}, split_softmax {+84.6, +51.7, +24.8, +37.5}; 900 MHz split_norm −3.6 to +26.5, split_softmax +22.8 to +129.4.
  - Why (profile DRAM ×min): 8388608×8: R5 1.004, split_norm 1.129, split_softmax 2.330 (`results/NVIDIA_L40S/profile_moe_main.csv:49`, `:57`, `:65`); 262144×256: 1.010, 1.017, 2.877 (`:45`, `:53`, `:61`). The M×k intermediate is large relative to the input at k = 2 of 8 experts and small at k = 8 of 256. Why split_norm is slightly *cheaper* at 64/256 experts is not explained by these counters (105.1 vs 104.8 thread-instructions/element at 262144×256, `:53` vs `:45`).

### Attention: Whole ladder: A0 → best kernel

- **Claim:** At B=4, H=32, S=4096, D=64, non-causal, the kernel-design ladder cuts energy per call ~70–78× (A0 naive unfused → best fused tensor-core kernel); both harnesses agree on every rung A0–A9 within 5%.
  - Evidence 1 (keb, reference): A0 median of `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:16` 101.95 J, `:33` 102.20 J, `:39` 103.81 J = 102.20 J; A10d median of `:17` 1.3087 J, `:32` 1.3075 J, `:51` 1.2959 J = 1.3075 J → 78.2× (derived: 102.20 / 1.3075).
  - Evidence 2 (own harness, day 2): A0 `experiments/attention/results/day2/results.csv:35` energy_mJ 100420 → A9 `:115` 1460.73 mJ → 68.7× (derived). A10 rungs were not in this run.
  - Evidence 3 (per-rung agreement, derived own/keb − 1, S=4096 D=64 full): A0 −1.7% (`experiments/attention/results/day2/results.csv:35` 100420 mJ vs keb 102.20 J above); A1 −1.2% (`experiments/attention/results/day2/results.csv:36` 37671.2 mJ vs keb median of `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:7` 38.117, `:24` 38.141, `:50` 37.810 = 38.117 J); A2 −1.4% (`experiments/attention/results/day2/results.csv:37` 14190.6 mJ vs keb `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:2` 14.175, `:20` 14.394, `:37` 14.586 = 14.394 J); A3 (block 128) −1.0% (`experiments/attention/results/day2/results.csv:39` 15632 mJ vs keb `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:4` 15.796, `:29` 15.794, `:48` 15.797 = 15.796 J); A4 (block 128) −3.2% (`experiments/attention/results/day2/results.csv:41` 6133.02 mJ vs keb `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:15` 6.3385, `:26` 6.3510, `:45` 6.3309 = 6.3385 J); A5 −0.7% (`experiments/attention/results/day2/results.csv:42` 2817.01 mJ vs keb `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:9` 2.8370, `:19` 2.8365, `:42` 2.8372 = 2.8370 J); A6 −1.5% (`experiments/attention/results/day2/results.csv:43` 1674.55 mJ vs keb `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:12` 1.7136, `:23` 1.6987, `:43` 1.6992 = 1.6992 J); A7 −0.6% (`experiments/attention/results/day2/results.csv:44` 1821.8 mJ vs keb `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:13` 1.8335, `:31` 1.8330, `:41` 1.8330 = 1.8330 J); A8 −4.6% (`experiments/attention/results/day2/results.csv:45` 1589.39 mJ vs keb `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:14` 1.6513, `:21` 1.6661, `:38` 1.6654 = 1.6654 J); A9 −3.7% (`experiments/attention/results/day2/results.csv:115` 1460.73 mJ vs keb `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:8` 1.5173, `:25` 1.5304, `:40` 1.5167 = 1.5173 J). All keb lines are in `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv`.

### Attention: Unfused rungs: fewer instructions at the same DRAM traffic (A0 → A1 → A2)

- **Claim:** Smem-tiling the two GEMMs (A0 → A1) cuts energy 62.5% at S=4096 D=64 with unchanged DRAM traffic, purely by executing 3.1× fewer warp instructions; the warp-shuffle softmax pass (A1 → A2) cuts another 62%.
  - Evidence 1 (energy, own day 2): `experiments/attention/results/day2/results.csv:35` A0 100420 mJ → `:36` A1 37671.2 mJ (−62.5%, derived) → `:37` A2 14190.6 mJ (−62.3%, derived). keb agrees: A0 102.20 J → A1 38.117 J (−62.7%) → A2 14.394 J (−62.2%) (medians listed under "Whole ladder").
  - Evidence 2 (ncu, same shape): `experiments/attention/results/day2/ncu_metrics.csv:11` A0 dram_total_B 25995036416, warp_inst 50727059456; `:12` A1 dram_total_B 25980191616, warp_inst 16254468096 (DRAM −0.06%, instructions ÷3.12, derived); `:13` A2 dram_total_B 17363266944 (−33% vs A1), l2_B 30845252320 vs A1 144473202560.

### Attention: Fusion without on-chip reuse (A2 → A3)

- **Claim:** Fusing into one thread-per-row kernel (A3) removes ~70× of the DRAM traffic but does **not** save energy at S ≥ 2048 (D=64: +2% to +10%); it only helps at short sequences (−8% at S=512, −18% at S=1024).
  - Evidence 1 (ncu, S=4096 D=64): `experiments/attention/results/day2/ncu_metrics.csv:13` A2 dram_total_B 17363266944 vs `:14` A3 246285056 (70.5× fewer DRAM bytes, derived) — but A3 executes more instructions: warp_inst 25719404384 vs 18846727792 (+36%, derived), with sm_pct 81.3 and warps_active_pct 24.21 (`:14`).
  - Evidence 2 (energy, own day 2, A3 block 64 / 128): S=4096 `experiments/attention/results/day2/results.csv:37` A2 14190.6 mJ vs `:38` 15270.9 mJ / `:39` 15632 mJ (+7.6% / +10.2%); S=2048 `:26` 3653.02 vs `:27` 3866.96 (+5.9%); S=8192 `:48` 55728.6 vs `:49` 56868.9 (+2.0%); S=1024 `:15` 977.205 vs `:16` 803.799 (−17.7%); S=512 `:4` 251.866 vs `:5` 231.752 (−8.0%). (All in `experiments/attention/results/day2/results.csv`; % derived.)
  - Evidence 3 (keb, S=4096 D=64): A2 14.394 J vs A3 median of `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:4` 15.796, `:29` 15.794, `:48` 15.797 = 15.796 J (+9.7%, derived).
  - Evidence 4 (D=128 is worse): A3 at D=128, S=4096 uses 2.5× the energy of unfused A2: `experiments/attention/results/day2/results_d128.csv:40` A2 21955.9 mJ vs `:41` A3 (block 64) 55112.5 mJ, and A3 draws only 242.233 W with throttle_mask 0 (not power-capped), i.e. it is stalled rather than busy. The CUDA-core tiled rung shows the register pressure at D=128 in ncu: `experiments/attention/results/day2/ncu_metrics_d128.csv:9` A4 regs_per_thread 255.0, l2_x 144.5 (L2 bytes 77.6 GB) vs `experiments/attention/results/day2/ncu_metrics.csv:15` A4 at D=64 regs 231.0, l2_x 18.2. (A3 itself has no D=128 ncu row.)

### Attention: Shared-memory K/V tiling on CUDA cores (A3 → A4)

- **Claim:** Staging K/V tiles in shared memory and reusing them across the block's query rows cuts energy ~60% at S=4096 D=64 (both harnesses), by halving instructions at the same DRAM traffic.
  - Evidence 1 (own day 2, block 128 both): `experiments/attention/results/day2/results.csv:39` A3 15632 mJ → `:41` A4 6133.02 mJ (−60.8%, derived).
  - Evidence 2 (keb): A3 15.796 J → A4 median of `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:15` 6.3385, `:26` 6.3510, `:45` 6.3309 = 6.3385 J (−59.9%, derived).
  - Evidence 3 (ncu): `experiments/attention/results/day2/ncu_metrics.csv:14` A3 warp_inst 25719404384, dram_total_B 246285056 → `:15` A4 warp_inst 11847024640 (−54%, derived), dram_total_B 247017984 (unchanged).

### Attention: Tensor cores via WMMA (A4 → A5)

- **Claim:** Moving both matmuls to tensor cores (WMMA, S/P/O still staged in shared memory) cuts energy ~54–55% at S=4096 D=64; instructions fall 5×, but tensor-pipe use is only ~21% because of heavy shared-memory bank conflicts.
  - Evidence 1 (own day 2): `experiments/attention/results/day2/results.csv:41` A4 6133.02 mJ → `:42` A5 2817.01 mJ (−54.1%, derived).
  - Evidence 2 (keb): A4 6.3385 J → A5 median of `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:9` 2.8370, `:19` 2.8365, `:42` 2.8372 = 2.8370 J (−55.2%, derived).
  - Evidence 3 (ncu): `experiments/attention/results/day2/ncu_metrics.csv:15` A4 warp_inst 11847024640, tensor_active_pct 0.0 → `:16` A5 warp_inst 2383904768 (÷4.97, derived), tensor_active_pct 20.97, smem_bank_conflicts 979394871 (vs 201326592 for A4).

### Attention: Register-resident FlashAttention-2 dataflow with `mma.sync` (A5 → A6)

- **Claim:** Keeping Q/S/P/O in registers (`mma.sync`, `ldmatrix`) cuts energy ~40% vs WMMA at S=4096 D=64, by removing ~80% of shared-memory wavefronts and >98% of bank conflicts and lifting tensor-pipe activity from 21% to 66%.
  - Evidence 1 (own day 2): `experiments/attention/results/day2/results.csv:42` A5 2817.01 mJ → `:43` A6 1674.55 mJ (−40.6%, derived).
  - Evidence 2 (keb): A5 2.8370 J → A6 median of `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:12` 1.7136, `:23` 1.6987, `:43` 1.6992 = 1.6992 J (−40.1%, derived).
  - Evidence 3 (ncu): `experiments/attention/results/day2/ncu_metrics.csv:16` A5 smem_wavefronts 1895747664, smem_bank_conflicts 979394871, tensor_active_pct 20.97, warp_inst 2383904768 → `:17` A6 smem_wavefronts 364731570 (÷5.2), smem_bank_conflicts 17187134, tensor_active_pct 66.4, warp_inst 1570734080.

### Attention: Asynchronous copies (`cp.async`): A6 → A7 and A9 → A10a

- **Claim:** Double-buffered `cp.async` prefetch **raises** energy: A7 costs 5–9% more than A6 at every measured S (512–8192), causal and non-causal, D=64 and D=128, because the doubled shared-memory footprint halves occupancy and raises L2 traffic ~1.5×; the half-tile variant A10a that keeps occupancy still costs 0.4–5% more than A9 in all 17 configs measured across both final harnesses.
  - Evidence 1 (own day 2, D=64, energy_mJ A6 → A7, % derived): non-causal S=512 `experiments/attention/results/day2/results.csv:10` 25.4635 → `:11` 27.5316 (+8.1%); S=1024 `:21` 101.805 → `:22` 109.056 (+7.1%); S=2048 `:32` 445.574 → `:33` 475.407 (+6.7%); S=4096 `:43` 1674.55 → `:44` 1821.8 (+8.8%); S=8192 `:54` 6532.25 → `:55` 6912.35 (+5.8%); causal S=512 `:65` 15.2245 → `:66` 16.5625 (+8.8%); S=1024 `:76` 55.3372 → `:77` 60.2678 (+8.9%); S=2048 `:87` 256.973 → `:88` 277.093 (+7.8%); S=4096 `:98` 927.458 → `:99` 990.039 (+6.7%); S=8192 `:109` 3518 → `:110` 3687.64 (+4.8%). D=128 S=4096 full: `experiments/attention/results/day2/results_d128.csv:46` 3096.9 → `:47` 3355.5 (+8.4%).
  - Evidence 2 (keb, S=4096 D=64): A6 1.6992 J → A7 median of `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:13` 1.8335, `:31` 1.8330, `:41` 1.8330 = 1.8330 J (+7.9%); with exp2 on both, A9 1.5173 J vs A8 1.6654 J (A8 +9.8%) (medians listed under "Whole ladder").
  - Evidence 3 (why, ncu): `experiments/attention/results/day2/ncu_metrics.csv:17` A6 l2_B 8907164096, tensor_active_pct 66.4, warps_active_pct 32.67 → `:18` A7 l2_B 13209058656 (×1.48), tensor_active_pct 60.32, warps_active_pct 16.54. Final-run ncu shows the occupancy cause for A8 (with cp.async) vs A9 (without): `experiments/final_results/l40s_final/ncu_full/attn_d64_s4096_details.csv:158` A8 Dynamic Shared Memory Per Block 36,864 B, `:169` Block Limit Shared Mem 2, `:172` Theoretical Occupancy 16.67% vs `:349` A9 18,432 B, `:360` 5 blocks, `:363` 33.33%.
  - Evidence 4 (A10a vs A9, energy, % derived): own final run `experiments/final_results/l40s_final/attn10/results.csv` S=1024 `:4` 91.2885 vs `:5` 93.872 mJ (+2.8%), S=2048 `:12` 394.999 vs `:13` 405.351 (+2.6%), S=4096 `:20` 1546.65 vs `:21` 1553.43 (+0.4%), S=8192 `:28` 5816.04 vs `:29` 6054.3 (+4.1%), causal S=4096 `:35` 831.061 vs `:36` 838.837 (+0.9%); `experiments/final_results/l40s_final/attn10/results_d128.csv` causal S=2048 `:2` 435.587 vs `:3` 447.498 (+2.7%), causal S=4096 `:8` 1572.98 vs `:9` 1614.26 (+2.6%), full S=4096 `:14` 2875.92 vs `:15` 2949.12 (+2.5%); peaked S=4096 `experiments/final_results/l40s_final/attn10/results_peaked.csv:2` 1462.64 vs `:3` 1536.5 (+5.0%). keb (medians of 3): S=1024 `experiments/final_results/l40s_keb/attn_d64_2_attn_d64.csv` A9 `:6`, `:12`, `:25` → median 0.090542 J vs A10a `:3`, `:10`, `:22` → median 0.094102 J (+3.9%); S=2048 `experiments/final_results/l40s_keb/attn_d64_3_attn_d64.csv` A9 `:6`, `:12`, `:25` → median 0.39812 vs A10a `:3`, `:10`, `:22` 0.41486 (+4.2%); S=4096 `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv` A9 `:8`, `:25`, `:40` → median 1.5173 vs A10a `:6`, `:28`, `:49` → median 1.5651 (+3.2%); S=8192 `experiments/final_results/l40s_keb/attn_d64_4_attn_d64.csv` A9 `:6`, `:12`, `:25` → median 5.8248 vs A10a `:3`, `:10`, `:22` → median 5.9891 (+2.8%); causal S=4096 `experiments/final_results/l40s_keb/attn_causal_1_attn_d64_causal.csv` A9 `:4`, `:11`, `:21` 0.82701 vs A10a `:7`, `:18`, `:26` 0.85161 (+3.0%); D=128 causal S=2048 `experiments/final_results/l40s_keb/attn_causal_2_attn_d128_causal.csv` A9 `:4`, `:11`, `:21` 0.44331 vs A10a `:7`, `:18`, `:26` → median 0.45782 (+3.3%); D=128 causal S=4096 `experiments/final_results/l40s_keb/attn_causal_3_attn_d128_causal.csv` A9 `:4`, `:11`, `:21` 1.5965 vs A10a `:7`, `:18`, `:26` → median 1.6412 (+2.8%); D=128 full S=4096 `experiments/final_results/l40s_keb/attn_causal_4_attn_d128.csv` A9 `:4`, `:11`, `:21` 2.8485 vs A10a `:7`, `:18`, `:26` → median 2.9586 (+3.9%). Per-row keb values and medians for any keb file (line = pandas index + 2, checked: no multi-line fields): `python -c "import pandas as p,sys;d=p.read_csv(sys.argv[1]);d['line']=d.index+2;print(d.groupby('variant').agg(lines=('line',list),E_J=('energy_per_call_j',list),median_J=('energy_per_call_j','median')).to_string())" experiments/final_results/l40s_keb/attn_d64_2_attn_d64.csv`.
  - Evidence 5 (why A10a doesn't help, ncu final run, D=64 S=4096): A10a restores occupancy (`experiments/final_results/l40s_final/ncu_full/attn_d64_s4096_details.csv:551` Theoretical Occupancy 33.33%) but executes more instructions: `:527` 1,296,760,832 vs A9 `:339` 1,071,611,904 (+21%, derived), and at the fixed ncu clock it is slower: Duration `:481` 5,181,120 ns vs A9 `:292` 4,925,184 ns.

### Attention: `exp2` / `ex2.approx` softmax (A7 → A8, A6 → A9)

- **Claim:** Folding the softmax scale into an FFMA and using `ex2.approx` saves 9–13% energy (A6 → A9: keb −10.7% at S=4096; own final run −9.0% to −13.3% over S=1024–8192; A7 → A8: keb −9.1%, own day 2 −12.8%, all D=64 non-causal); the saving comes from ~32% fewer total warp instructions, **not** from fewer XU/SFU instructions (the XU count is unchanged).
  - Evidence 1 (keb, S=4096 D=64): A6 1.6992 J → A9 1.5173 J (−10.7%); A7 1.8330 J → A8 1.6654 J (−9.1%) (medians listed under "Whole ladder").
  - Evidence 2 (own final run, same session, A6 → A9, % derived): `experiments/final_results/l40s_final/attn10/results.csv` S=1024 `:2` 102.965 → `:4` 91.2885 mJ (−11.3%); S=2048 `:10` 455.5 → `:12` 394.999 (−13.3%); S=4096 `:18` 1699.33 → `:20` 1546.65 (−9.0%); S=8192 `:26` 6637.16 → `:28` 5816.04 (−12.4%). Own day 2 A7 → A8 at S=4096: `experiments/attention/results/day2/results.csv:44` 1821.8 → `:45` 1589.39 (−12.8%).
  - Evidence 3 (ncu, S=4096 D=64): `experiments/attention/results/day2/ncu_metrics_a9.csv:5` A6 warp_inst 1570734080, xu_warp_inst 71368704, tensor_active_pct 66.39 → `:7` A9 warp_inst 1071611904 (−31.8%, derived), xu_warp_inst 71368704 (identical), tensor_active_pct 72.64. Same for A7 → A8: `experiments/attention/results/day2/ncu_metrics.csv:18` xu 71368704 → `:19` xu 71368704, warp_inst 1545863168 → 1042612224.

### Attention: 128-row query tiles (A9 → A10c / A10d / A10e)

- **Claim:** Giving each block 128 query rows (8 warps) is the biggest post-A9 win: −10% to −19% energy vs A9 at D=64 S=4096 and −11% to −19% at D=128, in both harnesses (one exception: keb's A10c build at S=1024 is only −1.1%, see "Agreement between harnesses"); it works by halving L2→SM traffic, which lowers power per cycle so the power-capped SM clock rises — the kernel does **not** need fewer cycles (it needs ~2% more at D=64 and ~10% more at D=128 causal).
  - Evidence 1 (own final run, % derived vs A9 in same session): D=64 non-causal `experiments/final_results/l40s_final/attn10/results.csv` S=1024 A9 `:4` 91.2885 → A10c `:7` 78.5738 mJ (−13.9%); S=2048 `:12` 394.999 → `:15` 339.505 (−14.0%); S=4096 `:20` 1546.65 → `:23` 1249.08 (−19.2%); S=8192 `:28` 5816.04 → `:31` 4972.92 (−14.5%); causal S=4096 `:35` 831.061 → `:38` 709.192 (−14.7%). D=128 `experiments/final_results/l40s_final/attn10/results_d128.csv` causal S=2048 `:2` 435.587 → `:5` 385.72 (−11.4%), A10d `:6` 377.153 (−13.4%); causal S=4096 `:8` 1572.98 → A10d `:12` 1296.77 (−17.6%); full S=4096 `:14` 2875.92 → A10d `:18` 2340.8 (−18.6%).
  - Evidence 2 (keb, medians of 3, A9 → best 128-row variant): D=64 S=4096 A9 1.5173 J → A10c 1.3686 J (median of `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:18` 1.3687, `:22` 1.3684, `:47` 1.3686; −9.8%), A10d 1.3075 J (−13.8%), A10e median of `:3` 1.3043, `:27` 1.3259, `:46` 1.3374 = 1.3259 J (−12.6%); D=64 S=8192 `experiments/final_results/l40s_keb/attn_d64_4_attn_d64.csv` A9 `:6` 5.8248, `:12` 5.8286, `:25` 5.8229 = 5.8248 → A10d `:2` 4.9343, `:11` 4.9334, `:23` 4.9325 = 4.9334 J (−15.3%); D=128 causal S=4096 `experiments/final_results/l40s_keb/attn_causal_3_attn_d128_causal.csv` A9 `:4` 1.5964, `:11` 1.5969, `:21` 1.5965 = 1.5965 → A10d `:3` 1.3357, `:16` 1.3365, `:25` 1.3358 = 1.3358 J (−16.3%); D=128 full S=4096 `experiments/final_results/l40s_keb/attn_causal_4_attn_d128.csv` A9 `:4` 2.8475, `:11` 2.8485, `:21` 2.8485 = 2.8485 → A10d `:3` 2.3791, `:16` 2.3803, `:25` 2.3786 = 2.3791 J (−16.5%).
  - Evidence 3 (why — clock, own final run): `experiments/final_results/l40s_final/attn10/results.csv:20` A9 sm_mhz 1185, power_W 356.733, time_us 4314.8 vs `:23` A10c sm_mhz 1440, power_W 338.3, time_us 3662.38. D=128 causal S=2048: `experiments/final_results/l40s_final/attn10/results_d128.csv:2` A9 sm_mhz 1325, time 1264.02 µs vs `:5` A10c sm_mhz 1690, time 1090.11 µs.
  - Evidence 4 (why — counters at fixed clock, ncu_full, SM ≈ 1065 MHz): D=64 S=4096 `experiments/final_results/l40s_final/ncu_full/attn_d64_s4096_details.csv:289` A9 Elapsed Cycles 5,242,143 vs `:873` A10c 5,349,974 (+2.1%, derived); L2 Cache Throughput `:294` A9 40.76% vs `:878` A10c 20.48%. D=128 causal S=2048 `experiments/final_results/l40s_final/ncu_full/attn_d128_s2048_causal_details.csv:100` A9 1,675,025 cycles vs `:680` A10c 1,839,319 (+9.8%); L2 Cache Throughput `:105` 34.43% vs `:685` 17.55%. keb's ncu gives the byte counts: `experiments/final_results/l40s_keb/ncu/profile_attn_a10_d64.csv:8` A9 l2_bytes 8719060736 vs `:4` A10c 4493197600 (−48.5%, derived).
  - Evidence 5 (cycle/clock consistency, derived): (A10c cycles / A9 cycles) ÷ (A10c clock / A9 clock) = (5,349,974 / 5,242,143) ÷ (1440 / 1185) = 0.840 predicted time ratio vs measured 3662.38 / 4314.8 = 0.849; D=128 causal: (1,839,319 / 1,675,025) ÷ (1690 / 1325) = 0.861 vs measured 1090.11 / 1264.02 = 0.862. The whole time (and, at ~350 W, energy) gain is explained by the higher capped clock.

### Attention: Mechanism under the power cap: fewest cycles ≠ least energy

- **Claim:** Every fused tensor-core kernel and both PyTorch SDPA kernels run pinned at the 350 W cap with the SM clock pulled far below its 2520 MHz maximum, so energy ≈ 350 W × time and time ≈ cycles ÷ (capped clock); a kernel that needs fewer cycles but draws more power per cycle can lose (A10e vs A10c, torch flash vs A10d at D=128).
  - Evidence 1 (cap binds): `experiments/attention/results/day2/quick.log:11` "NVIDIA L40S, 210 MHz, 2520 MHz, 350.00 W, 23" (current clock, max clock, power limit, temperature). All 55 A6–A9 rows in `experiments/attention/results/day2/results.csv` carry throttle_mask 4 at 321–353 W and 1122–2121 MHz (`python -c "import pandas as p;d=p.read_csv('experiments/attention/results/day2/results.csv');m=d[d.variant.str.match('A[6-9]_')];print(len(m),m.power_W.min(),m.power_W.max(),m.throttle_mask.unique(),m.sm_mhz.min(),m.sm_mhz.max())"`), e.g. `:43` A6 346.277 W, 1176 MHz and `:115` A9 344.048 W, 1224 MHz; keb attributes it to the software power cap: `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:8` A9 reasons_seen 4, reason_frac {"SwPowerCap": 1.0}. Median avg_power_w per variant in that keb file is 337.0–351.7 W for every variant except A0 (286.0 W): `python -c "import pandas as p;print(p.read_csv('experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv').groupby('variant').avg_power_w.median().sort_values().round(1).to_string())"`.
  - Evidence 2 (A10e vs A10c, own final run): at the fixed ncu clock A10e needs fewer cycles (`experiments/final_results/l40s_final/ncu_full/attn_d64_s4096_details.csv:1272` 5,095,268 vs `:873` A10c 5,349,974; −4.8%, derived) and keeps the tensor pipe busier (`:1290` "Tensor … (74.2%)" vs `:891` 70.7%; Issue Slots Busy `:1287` 39.58% vs `:888` 31.98%), but under the cap it runs at a lower clock and costs more: `experiments/final_results/l40s_final/attn10/results.csv:25` A10e 1310 MHz, 3780.51 µs, 1313.08 mJ vs `:23` A10c 1440 MHz, 3662.38 µs, 1249.08 mJ (+5.1% energy, derived). Predicted time ratio (5,095,268 / 5,349,974) ÷ (1310 / 1440) = 1.047 vs measured 1.032 (derived).
  - Evidence 3 (torch flash vs ours at D=128 causal S=2048): torch flash needs 27% fewer cycles (`experiments/final_results/l40s_final/ncu_full/torch_flash_d128_s2048_c1_details.csv:4` 1,290,833 vs `experiments/final_results/l40s_final/ncu_full/attn_d128_s2048_causal_details.csv:876` A10d 1,769,135) but has 2.4× the L2 throughput (`experiments/final_results/l40s_final/ncu_full/torch_flash_d128_s2048_c1_details.csv:9` 43.92% vs `experiments/final_results/l40s_final/ncu_full/attn_d128_s2048_causal_details.csv:881` 18.22%) and higher DRAM throughput (`experiments/final_results/l40s_final/ncu_full/torch_flash_d128_s2048_c1_details.csv:6` 23.60% vs `experiments/final_results/l40s_final/ncu_full/attn_d128_s2048_causal_details.csv:878` 17.23%); under the cap it runs at 1200 MHz vs 1660 MHz and loses: `experiments/final_results/l40s_final/attn10/results_torch_d128.csv:3` flash 1109.47 µs, 389.835 mJ, sm_mhz 1200 vs `experiments/final_results/l40s_final/attn10/results_d128.csv:6` A10d 1069.15 µs, 377.153 mJ, sm_mhz 1660. Predicted time ratio (1,769,135 / 1,290,833) ÷ (1660 / 1200) = 0.991 vs measured 0.964 (derived).

### Attention: Our best kernel vs PyTorch SDPA flash and cuDNN

- **Claim:** The best A10 variant beats PyTorch's flash backend only at D=128 causal (−3% to −10% energy), is 0.5–12% worse at D=64 (causal and non-causal) and at D=128 non-causal, and never beats cuDNN SDPA (+3% to +27%); before the A10 step (A9) our kernel was 9–29% worse than flash in every config.
  - Evidence 1 (keb reference, medians of 3, best ours vs flash / cuDNN, % derived): D=128 causal S=4096 `experiments/final_results/l40s_keb/attn_causal_3_attn_d128_causal.csv` A10d 1.3358 J vs flash `:2` 1.4059, `:12` 1.4058, `:28` 1.4197 = 1.4059 J (−5.0%) vs cuDNN `:9` 1.2755, `:19` 1.2749, `:23` 1.2635 = 1.2749 J (+4.8%); D=128 causal S=2048 `experiments/final_results/l40s_keb/attn_causal_2_attn_d128_causal.csv` A10d `:3` 0.37899, `:16` 0.37890, `:25` 0.37569 = 0.3789 J vs flash `:2` 0.39501, `:12` 0.39483, `:28` 0.39491 = 0.39491 J (−4.1%) vs cuDNN `:9` 0.36274, `:19` 0.35931, `:23` 0.35923 = 0.35931 J (+5.5%); D=128 full S=4096 `experiments/final_results/l40s_keb/attn_causal_4_attn_d128.csv` A10d 2.3791 J vs flash `:2` 2.2377, `:12` 2.2388, `:28` 2.2587 = 2.2388 J (+6.3%) vs cuDNN `:9` 2.2220, `:19` 2.2004, `:23` 2.2226 = 2.2220 J (+7.1%); D=64 full S=4096 `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv` A10d 1.3075 J vs flash `:11` 1.2282, `:30` 1.2284, `:52` 1.2285 = 1.2284 J (+6.4%) vs cuDNN `:5` 1.0447, `:35` 1.0542, `:36` 1.0449 = 1.0449 J (+25.1%); D=64 causal S=4096 `experiments/final_results/l40s_keb/attn_causal_1_attn_d64_causal.csv` A10d `:3` 0.71257, `:16` 0.71243, `:25` 0.71262 = 0.71257 J vs flash `:2` 0.64965, `:12` 0.64953, `:28` 0.65552 = 0.64965 J (+9.7%) vs cuDNN `:9` 0.65143, `:19` 0.63945, `:23` 0.64521 = 0.64521 J (+10.4%); D=64 S=1024 `experiments/final_results/l40s_keb/attn_d64_2_attn_d64.csv` best ours A10e `:4` 0.079544, `:15` 0.080774, `:18` 0.079974 = 0.079974 J vs flash `:9` 0.071345, `:16` 0.071424, `:21` 0.073459 = 0.071424 J (+12.0%) vs cuDNN `:8` 0.062886, `:17` 0.062935, `:24` 0.062938 = 0.062935 J (+27.1%).
  - Evidence 2 (own final run agrees in direction, best ours vs flash, % derived): D=128 causal S=2048 `experiments/final_results/l40s_final/attn10/results_d128.csv:6` A10d 377.153 mJ vs `experiments/final_results/l40s_final/attn10/results_torch_d128.csv:3` flash 389.835 (−3.3%), cuDNN `:2` 354.212 (ours +6.5%); D=128 causal S=4096 `experiments/final_results/l40s_final/attn10/results_d128.csv:12` 1296.77 vs `experiments/final_results/l40s_final/attn10/results_torch_d128.csv:5` 1441.08 (−10.0%), cuDNN `:4` 1253.72 (+3.4%); D=128 full S=4096 `experiments/final_results/l40s_final/attn10/results_d128.csv:18` 2340.8 vs `experiments/final_results/l40s_final/attn10/results_torch_d128.csv:7` 2232.1 (+4.9%); D=64 full `experiments/final_results/l40s_final/attn10/results.csv` vs `experiments/final_results/l40s_final/attn10/results_torch.csv`: S=1024 A10c `experiments/final_results/l40s_final/attn10/results.csv:7` 78.5738 vs flash `experiments/final_results/l40s_final/attn10/results_torch.csv:3` 78.194 (+0.5%), S=2048 `experiments/final_results/l40s_final/attn10/results.csv:15` 339.505 vs `experiments/final_results/l40s_final/attn10/results_torch.csv:5` 325.734 (+4.2%), S=4096 `experiments/final_results/l40s_final/attn10/results.csv:23` 1249.08 vs `experiments/final_results/l40s_final/attn10/results_torch.csv:7` 1221.26 (+2.3%), cuDNN `:6` 1042.84 (+19.8%), S=8192 `experiments/final_results/l40s_final/attn10/results.csv:31` 4972.92 vs `experiments/final_results/l40s_final/attn10/results_torch.csv:9` 4661.51 (+6.7%); D=64 causal S=4096 `experiments/final_results/l40s_final/attn10/results.csv:39` A10d 708.873 vs `experiments/final_results/l40s_final/attn10/results_torch.csv:11` 652.349 (+8.7%).
  - Evidence 3 (gap before A10, keb): A9 vs flash +23.5% at D=64 S=4096 (1.5173 vs 1.2284 J), +12.3% at D=128 causal S=2048 (0.44331 vs 0.39491 J; A9 rows `experiments/final_results/l40s_keb/attn_causal_2_attn_d128_causal.csv:4`, `:11`, `:21` = 0.44328, 0.44341, 0.44331), +27.2% at D=128 full S=4096 (2.8485 vs 2.2388 J). Own day 2: A9 `experiments/attention/results/day2/results.csv:115` 1460.73 mJ vs flash `experiments/attention/results/day2/results_torch.csv:18` 1201.03 mJ (+21.6%).
  - Evidence 4 (why cuDNN wins, keb ncu D=64 S=4096): `experiments/final_results/l40s_keb/ncu/profile_attn_a10_d64.csv:9` cuDNN l2_bytes 2282307328, warp_inst 778305536 vs `:10` flash 6083634880, 878526464 vs `:4` A10c 4493197600, 959709184 vs `:5` A10d 4491342368, 865304576. cuDNN moves half the L2 bytes of our best kernel and executes the fewest instructions. At D=64 flash needs 12% fewer cycles than A10c at fixed clock (`experiments/final_results/l40s_final/ncu_full/torch_flash_d64_s4096_c0_details.csv:4` 4,699,150 vs `experiments/final_results/l40s_final/ncu_full/attn_d64_s4096_details.csv:873` 5,349,974) with higher tensor-pipe use (`experiments/final_results/l40s_final/ncu_full/torch_flash_d64_s4096_c0_details.csv:22` 80.5% vs `experiments/final_results/l40s_final/ncu_full/attn_d64_s4096_details.csv:891` 70.7%), and its capped clock is only 8% lower (`experiments/final_results/l40s_final/attn10/results_torch.csv:7` 1330 MHz vs `experiments/final_results/l40s_final/attn10/results.csv:23` 1440 MHz), so flash wins there; at D=128 causal the clock gap (1200 vs 1660 MHz) outweighs its cycle advantage (see "Mechanism under the power cap", Evidence 3). keb ncu D=128 causal S=4096: flash l2_bytes `experiments/final_results/l40s_keb/ncu/profile_attn_a10.csv:17` 8995443904 vs A10d `:9` 4818557888 (A10d moves 46% fewer L2 bytes, derived).

### Attention: Head dimension 64 vs 128

- **Claim:** At S=4096 (non-causal) our best kernel A10d and torch flash deliver 9–12% more GFLOP/J at D=128 than at D=64 (A10c +5%, A9 +8%); for A9 the D=128 advantage appears only at S ≥ 2048 and reverses at S ≤ 1024 (−18.5% GFLOP/J at S=1024); cuDNN goes the other way (−5% at D=128).
  - Evidence 1 (keb, S=4096 full, FLOPs scale with D): A10d D=64 1.3075 J (`experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:17`, `:32`, `:51`) vs D=128 2.3791 J (`experiments/final_results/l40s_keb/attn_causal_4_attn_d128.csv:3`, `:16`, `:25`) for 2× the FLOPs (`experiments/final_results/l40s_final/attn10/results.csv:24` flops 549755813888 vs `experiments/final_results/l40s_final/attn10/results_d128.csv:18` flops 1099511627776) → GFLOP/J ratio 2 × 1.3075 / 2.3791 = 1.099 (+9.9%), i.e. 9.0% less energy per FLOP at D=128 (derived).
  - Evidence 2 (own final run, gflop_per_J, S=4096 full, % derived): A10d `experiments/final_results/l40s_final/attn10/results.csv:24` 420.336 vs `experiments/final_results/l40s_final/attn10/results_d128.csv:18` 469.716 (+11.7%); A10c `experiments/final_results/l40s_final/attn10/results.csv:23` 440.129 vs `experiments/final_results/l40s_final/attn10/results_d128.csv:17` 463.405 (+5.3%); A9 `experiments/final_results/l40s_final/attn10/results.csv:20` 355.45 vs `experiments/final_results/l40s_final/attn10/results_d128.csv:14` 382.316 (+7.6%); torch flash `experiments/final_results/l40s_final/attn10/results_torch.csv:7` 450.156 vs `experiments/final_results/l40s_final/attn10/results_torch_d128.csv:7` 492.591 (+9.4%); cuDNN `experiments/final_results/l40s_final/attn10/results_torch.csv:6` 527.17 vs `experiments/final_results/l40s_final/attn10/results_torch_d128.csv:6` 499.22 (−5.3%).
  - Evidence 3 (own day 2, A9 gflop_per_J D=64 vs D=128, non-causal, % derived): S=512 `experiments/attention/results/day2/results.csv:112` 414.977 vs `experiments/attention/results/day2/results_d128.csv:13` 388.797 (−6.3%); S=1024 `experiments/attention/results/day2/results.csv:113` 407.574 vs `experiments/attention/results/day2/results_d128.csv:25` 332.205 (−18.5%); S=2048 `experiments/attention/results/day2/results.csv:114` 358.231 vs `experiments/attention/results/day2/results_d128.csv:37` 364.597 (+1.8%); S=4096 `experiments/attention/results/day2/results.csv:115` 376.358 vs `experiments/attention/results/day2/results_d128.csv:49` 384.784 (+2.2%); S=8192 `experiments/attention/results/day2/results.csv:116` 376.697 vs `experiments/attention/results/day2/results_d128.csv:61` 404.727 (+7.4%). Torch flash day 2: S=1024 `experiments/attention/results/day2/results_torch.csv:8` 436.482 vs `experiments/attention/results/day2/results_torch_d128.csv:8` 410.567 (−5.9%); S=8192 `experiments/attention/results/day2/results_torch.csv:23` 471.647 vs `experiments/attention/results/day2/results_torch_d128.csv:23` 515.993 (+9.4%).

### Attention: Causal vs non-causal (block skipping)

- **Claim:** Skipping above-diagonal tiles halves the FLOPs but energy falls only to 0.53–0.63 of non-causal at S=4096 (our best kernel A10d 0.54–0.56 and A9 0.57, torch flash 0.53–0.63, cuDNN 0.57–0.62), and the overhead grows at short sequences (A9: 0.65 at S=512 → 0.53 at S=8192); efficiency per useful FLOP is therefore lower causal.
  - Evidence 1 (keb, S=4096, causal/full energy ratio of medians, derived): D=64 A10d 0.71257 / 1.3075 = 0.545; torch flash 0.64965 / 1.2284 = 0.529; cuDNN 0.64521 / 1.0449 = 0.617. D=128 A10d 1.3358 / 2.3791 = 0.561; flash 1.4059 / 2.2388 = 0.628; cuDNN 1.2749 / 2.2220 = 0.574. (Rows listed under "Our best kernel vs PyTorch".)
  - Evidence 2 (own day 2, A9, D=64, causal / full, derived): S=512 `experiments/attention/results/day2/results.csv:128` 13.5419 / `:112` 20.6998 = 0.654; S=1024 `:140` 49.7918 / `:113` 84.3031 = 0.591; S=2048 `:152` 230.765 / `:114` 383.66 = 0.601; S=4096 `:164` 824.737 / `:115` 1460.73 = 0.565; S=8192 `:176` 3090.82 / `:116` 5837.64 = 0.529. FLOP ratio: `:164` flops 274945015808 / `:115` 549755813888 = 0.500. Per useful FLOP: gflop_per_J `:164` 333.373 causal vs `:115` 376.358 full.
  - Evidence 3 (instructions follow FLOPs): `experiments/attention/results/day2/ncu_metrics_causal.csv:13` A9 causal S=4096 warp_inst 549486592 vs `experiments/attention/results/day2/ncu_metrics_a9.csv:7` full 1071611904 → 0.513 (derived), so the extra energy is not from extra instructions.

### Decode: Whole ladder (D0 → D7)

- **Claim:** At L=16384 (keb, default clocks), going down the ladder cuts energy per decode call from 1536.0 mJ (D0) to 448.6 mJ (D4, best fp16 cache; 3.42× less) and to 230.5 mJ (D7, fp8 cache; 6.66× less). Time falls by the same factors (4386.4 → 1283.1 → 658.7 µs), because every rung is memory-bound and runs at roughly the same power (~350 W, at the cap).
  - Evidence 1 (keb medians):
    - D0: `experiments/final_results/l40s_keb/decode.log:62` 4386.4 µs / 1536.004 mJ / 350.1 W. Repeats: `experiments/final_results/l40s_keb/decode_1_decode_gqa.csv:12` 1.52193 J, `:22` 1.53627 J, `:36` 1.53600 J.
    - D4: `experiments/final_results/l40s_keb/decode.log:53` 1283.1 µs / 448.596 mJ / 349.6 W. CSV `experiments/final_results/l40s_keb/decode_1_decode_gqa.csv:11` 0.448611 J, `:15` 0.448596 J, `:28` 0.448583 J.
    - D7: `experiments/final_results/l40s_keb/decode.log:50` 658.7 µs / 230.492 mJ / 349.9 W. CSV `experiments/final_results/l40s_keb/decode_1_decode_gqa.csv:9` 0.230532 J, `:21` 0.230492 J, `:32` 0.230489 J.
    - Ratios: 1536.004/448.596 = 3.42×; 1536.004/230.492 = 6.66×.
  - Evidence 2 (own Oct, fp16 rungs only, same shape): D0 `experiments/energy_knobs_decode/results/results_decode.csv:12` 1418.02 mJ and `:83` 1453.69 mJ, vs D4 `:16` 434.76 mJ and `:87` 434.023 mJ. Means 1435.9 vs 434.4 mJ = 3.31×, the same direction.

### Decode: Kernel fusion (D0 → D1)

- **Claim:** Fusing the 3 decode kernels into one (D1) cuts energy by 57% in GQA (keb, L=16k: 1536.0 → 653.6 mJ, same % in time) and by about 31–33% in MHA (L=4096). The counters show D0's cost is mostly badly coalesced loads, not the extra score traffic.
  - Evidence 1 (keb GQA): D1 `experiments/final_results/l40s_keb/decode.log:61` 1867.5 µs / 653.586 mJ (CSV `experiments/final_results/l40s_keb/decode_1_decode_gqa.csv:2` 0.653554 J, `:16` 0.653738 J, `:39` 0.653586 J) vs D0 `experiments/final_results/l40s_keb/decode.log:62` 1536.004 mJ. That is −57.4%.
  - Evidence 2 (MHA, Hkv=32, L=4096): own Oct D0 `experiments/energy_knobs_decode/results/results_decode.csv:22` 568.955 mJ / `:93` 561.346 mJ vs D1 `:23` 381.459 / `:94` 378.345 mJ, so −32.8% on the means. keb check run (1 repeat, 0.5 s window): D0 `experiments/final_results/l40s_keb/check_4_check_decode_mha.csv:12` 0.547532 J vs D1 `:2` 0.378783 J, so −30.8%.
  - Evidence 3 (why; keb Nsight, `experiments/final_results/l40s_keb/ncu/profile_decode.csv`):
    - D0 (`experiments/final_results/l40s_keb/ncu/profile_decode.csv:2`): `kernels_per_call`=3, `dram_x_min`=1.093 (the score round-trip adds only ~9% DRAM bytes), `dram_gbps`=272.9 (`pct_peak_dram_bw`=31.6), `gld_bytes_used_pct`=23.3, `l1_x_min`=36.2.
    - D1 (`experiments/final_results/l40s_keb/ncu/profile_decode.csv:3`): `gld_bytes_used_pct`=100.0, `dram_gbps`=604.5.

### Decode: 16-byte vectorized loads (D1 → D2)

- **Claim:** 16-byte loads cut energy by 12.5% in GQA (keb, L=16k: 653.6 → 572.1 mJ, −12.4% time). Under GQA the gain comes from fewer load instructions. In MHA the gain is small (−3.6% to −5.1%).
  - Evidence 1 (keb): D2 `experiments/final_results/l40s_keb/decode.log:57` 1635.4 µs / 572.128 mJ (CSV `experiments/final_results/l40s_keb/decode_1_decode_gqa.csv:7` 0.572019 J, `:20` 0.572273 J, `:37` 0.572128 J) vs D1 `experiments/final_results/l40s_keb/decode.log:61` 653.586 mJ.
  - Evidence 2 (why; `experiments/final_results/l40s_keb/ncu/profile_decode.csv:3` D1 vs `:4` D2):
    - `lsu_warp_inst_per_kelem`: 256148 → 112266 (−56%).
    - `gld_sectors_per_request`: 8.0 → 16.0.
    - `warp_inst`: 562.8 M → 407.7 M.
    - `dram_gbps`: 604.5 → 681.5.
  - Evidence 3 (MHA, L=4096):
    - own Oct: D1 `experiments/energy_knobs_decode/results/results_decode.csv:23` 381.459 / `:94` 378.345 mJ vs D2 `:24` 359.513 / `:95` 361.786 mJ, so −5.1%.
    - keb check: D1 `experiments/final_results/l40s_keb/check_4_check_decode_mha.csv:2` 0.378783 J vs D2 `:7` 0.365324 J, so −3.6%. All of D1–D4 are at ~842 GB/s here.

### Decode: Split-KV / Flash-Decoding (D3)

- **Claim:** Split-KV matters only when B×Hq blocks cannot fill the GPU. At B=1, L=32768 it makes decode 7.6× faster and cuts energy by 68.5% (294.3 → 92.8 mJ). At B=16 it does nothing, because the planner picks nsplit=1 and D3 is then the same kernel as D2.
  - Evidence 1 (own Oct, B=1, L=32768):
    - D2 (nsplit=1): `experiments/energy_knobs_decode/results/results_decode.csv:35` 1793.16 µs / 294.325 mJ / 164.137 W / 74.9 GB/s, and `:106` 1795.28 µs / 294.373 mJ.
    - D3 (nsplit=9): `experiments/energy_knobs_decode/results/results_decode.csv:36` 235.359 µs / 92.7251 mJ, and `:107` 235.761 µs / 92.9292 mJ.
    - Mean ratios: time 7.62×, energy −68.5%.
    - D2 uses only 32 blocks (B·Hq = 32) on 142 SMs, which is why its power (164 W) is low and the board sits mostly idle.
  - Evidence 2 (B=16, keb L=16k): D3 `experiments/final_results/l40s_keb/decode.log:58` 1636.7 µs / 571.875 mJ (CSV `experiments/final_results/l40s_keb/decode_1_decode_gqa.csv:8` 0.571875 J, `:19` 0.571800 J, `:30` 0.572340 J) vs D2 `experiments/final_results/l40s_keb/decode.log:57` 1635.4 µs / 572.128 mJ, a 0.0% difference. The own Oct CSV shows `nsplit`=1 for D3 at B=16 (`experiments/energy_knobs_decode/results/results_decode.csv:15`, `:86`).

### Decode: GQA head sharing in the kernel (D3 → D4)

- **Claim:** Reading each KV head once for its 4 query heads (D4) cuts energy and time by 21.6% at B=16, L=16k (keb: 571.9 → 448.6 mJ). It moves DRAM bandwidth from 79% to 97% of peak by removing the 3.4× L2 re-read traffic. DRAM bytes do not change. In MHA (g=1) D4 has nothing to share and gives no gain.
  - Evidence 1 (keb): D4 `experiments/final_results/l40s_keb/decode.log:53` 1283.1 µs / 448.596 mJ vs D3 `:58` 1636.7 µs / 571.875 mJ. keb check at L=4096 (1 repeat): D3 `experiments/final_results/l40s_keb/check_3_check_decode_gqa.csv:8` 0.141509 J vs D4 `:11` 0.107293 J, so −24.2%.
  - Evidence 2 (why; `experiments/final_results/l40s_keb/ncu/profile_decode.csv:5` D3 vs `:6` D4, both at ~2513–2518 MHz):

    | Counter | D3 | D4 |
    |---|---|---|
    | `l2_x_min` | 3.38 | 1.003 |
    | `l2_hit_pct` | 70.43 | 0.32 |
    | `dram_x_min` | 1.003 | 1.004 |
    | `dram_gbps` (`pct_peak_dram_bw`) | 681.0 (78.9) | 835.6 (96.8) |
    | `warp_inst` | 407.7 M | 258.9 M |
  - Evidence 3 (MHA, own Oct L=4096): D3 `experiments/energy_knobs_decode/results/results_decode.csv:25` 359.174 / `:96` 356.66 mJ vs D4 `:26` 355.741 / `:97` 356.249 mJ, so −0.5%.
  - Size caveat: the own Oct run (older kernel code) measured only −5.3% for D3 → D4 at L=16k: `experiments/energy_knobs_decode/results/results_decode.csv:15` 456.191 / `:86` 461.079 mJ vs `:16` 434.76 / `:87` 434.023 mJ. See Caveats.

### Decode: More loads in flight (D6, and D7 = D5 + D6)

- **Claim:** Loading 2 keys per lane before using them changes nothing on all 142 SMs at default clocks (D6 vs D4 within ±0.6%). It helps when SMs or clocks are scarce:
  - on 32 SMs it cuts energy by 9.0% and time by 15.8% (keb GQA L=16k);
  - with fp8 it adds 3–5% at default clocks, and 13% time / 6.5% energy at 900 MHz.
  - Evidence 1 (keb, all SMs, D6 vs D4):
    - L=4k: `experiments/final_results/l40s_keb/decode.log:105` 115.450 vs `:106` 115.712 mJ (−0.2%).
    - L=16k: `experiments/final_results/l40s_keb/decode.log:54` 449.077 vs `:53` 448.596 (+0.1%).
    - L=32k: `experiments/final_results/l40s_keb/decode.log:153` 895.907 vs `:154` 901.679 (−0.6%).
    - MHA: `experiments/final_results/l40s_keb/decode.log:203` 391.565 vs `:202` 392.346 (−0.2%).
  - Evidence 2 (keb, 32 SMs, L=16k):
    - D6/sms32 `experiments/final_results/l40s_keb/decode.log:56` 1467.1 µs / 484.745 mJ (CSV `experiments/final_results/l40s_keb/decode_1_decode_gqa.csv:3` 0.484745 J, `:23` 0.484366 J, `:31` 0.492022 J) vs D4/sms32 `experiments/final_results/l40s_keb/decode.log:60` 1743.0 µs / 532.841 mJ (CSV `experiments/final_results/l40s_keb/decode_1_decode_gqa.csv:10` 0.532311 J, `:27` 0.535410 J, `:35` 0.532841 J).
    - Counters, `experiments/final_results/l40s_keb/ncu/profile_decode.csv:7` D4/sms32 vs `:11` D6/sms32: `pct_peak_dram_bw` 71.4 → 84.9, `long_scoreboard_stall_ratio` 3.11 → 1.79.
    - Own Nov (ncu at ~1065 MHz): DRAM throughput 35.63% (`experiments/final_results/l40s_final/ncu_full/decode_D4_sms32_details.csv:6`) → 40.93% (`experiments/final_results/l40s_final/ncu_full/decode_D6_sms32_details.csv:6`).
  - Evidence 3 (fp8):
    - D7 vs D5 at default: `experiments/final_results/l40s_keb/decode.log:50` 230.492 vs `:51` 237.771 mJ (−3.1%), `:102` 60.422 vs `:103` 62.445 (−3.2%), `:150` 458.672 vs `:151` 483.215 (−5.1%).
    - At a 900 MHz lock: `experiments/final_results/l40s_keb/decode_clk.log:223` 1068.7 µs / 247.607 mJ vs `:224` 1229.7 µs / 264.721 mJ (−13.1% time, −6.5% energy).

### Decode: Fastest vs most energy-efficient; PyTorch SDPA baseline

- **Claim:** At default clocks the fastest decode kernel is also the cheapest: D7 at L=16k takes 658.7 µs and 230.5 mJ. The lowest-energy configuration measured anywhere is D7 locked at 1800 MHz: 214.2 mJ, which is −6.2% vs D7 default for +1.3% time, and −52% vs fp16 D4 at default. For the fp16 cache, the fastest options (D4 and torch SDPA at default) are not the cheapest. Locking to 900 MHz costs 2–5% time and saves about 28% (24–25% in the hotter below-900 MHz re-run; *Below-900 MHz sweep: caveats*).
  - Evidence 1 (keb): D7 default `experiments/final_results/l40s_keb/decode.log:50` 658.7 µs / 230.492 mJ is the lowest time and lowest energy among default-clock rows `:50`–`:62`. In the clock sweep, D7@1800 `experiments/final_results/l40s_keb/decode_clk.log:265` 663.7 µs / 214.168 mJ vs D7 default `:209` 655.0 µs / 228.414 mJ, and vs D4 default `:212` 448.195 mJ.
  - Evidence 2 (own Nov agrees): the minimum of the clock sweep is D7@1800, `experiments/final_results/l40s_final/decode_clk/results_decode_clk.csv:16` 213.057 mJ. The other D7 locks: `:8` 215.597 (2100), `:24` 215.373 (1500).
  - Evidence 3 (torch SDPA, GQA): torch is 1.7–4.1% cheaper than our fp16 D4 at the same time.
    - L=16k: `experiments/final_results/l40s_keb/decode.log:52` 440.990 vs `:53` 448.596 mJ.
    - L=4k: `experiments/final_results/l40s_keb/decode.log:104` 111.120 vs `:106` 115.712.
    - L=32k: `experiments/final_results/l40s_keb/decode.log:152` 882.473 vs `:154` 901.679.
    - Torch issues 3.5× fewer warp instructions (`experiments/final_results/l40s_keb/ncu/profile_decode.csv:14` `warp_inst` 74.6 M vs `:6` 258.9 M) and stays off the cap (343.9 W, 2520 MHz, `experiments/final_results/l40s_keb/decode_1_decode_gqa.csv:13`).
    - D7 is 47.7% below torch at L=16k (230.492 vs 440.990 mJ).
  - Evidence 4 (torch SDPA, MHA L=4k): torch is +14.5% vs D4 (`experiments/final_results/l40s_keb/decode.log:205` 449.192 vs `:202` 392.346 mJ). Torch hits the cap (`experiments/final_results/l40s_keb/decode_4_decode_mha.csv:9` `sm_mhz_mean` 2196.3, `reason_frac` SwPowerCap 1.0); our D4 does not (`:8` 2520 MHz, 309.7 W).

### Decode: GQA vs MHA (model shape)

- **Claim:** At equal Hq=32 and L=4096, the GQA cache (Hkv=8) uses 70.5% less energy and 74.1% less time than MHA (Hkv=32), because it reads 4× fewer KV bytes. At equal KV bytes, GQA costs 14% more energy than MHA (keb; +21% in our harness) at the same time. GQA does 4× the math per byte and is pushed onto the 350 W cap.
  - Evidence 1 (keb, same L): GQA D4 `experiments/final_results/l40s_keb/decode.log:106` 329.8 µs / 115.712 mJ vs MHA D4 `:202` 1274.5 µs / 392.346 mJ.
  - Evidence 2 (keb, same KV bytes, GQA L=16k vs MHA L=4k): `experiments/final_results/l40s_keb/decode.log:53` 1283.1 µs / 448.596 mJ / 349.6 W (SwPowerCap) vs `:202` 1274.5 µs / 392.346 mJ / 307.8 W (no cap).
    - Own Nov: `experiments/final_results/l40s_final/decode8/results_decode.csv:6` 445.788 mJ vs `experiments/final_results/l40s_final/decode8/results_decode_mha.csv:2` 368.518 mJ.
    - Both rows have `bytes_min`=1074003968. `flops` is 4294967296 (GQA) vs 1073741824 (MHA).

### Conv: shared-memory tiling (C0 -> C1)

- **Claim:** Tiling the direct convolution in shared memory (C1) cuts total energy per call 2.29-3.31x (net 2.36-3.51x) against the naive direct kernel (C0, block 256) on all four layers, more than the 2.12-2.90x time saving, because C1 also draws 8-25 W less (L40S, 1200 MHz, FP32, batch 32).
  - Evidence 1: 56: C0 `experiments/conv/results.csv:3` 2732.74 us, 584.161 mJ (net 410.934), 211.705 W; C1 `:4` 941.006 us, 176.665 mJ (net 117.016), 186.795 W -> total 3.31x, net 3.51x, time 2.90x. 28: C0 `:22` 2770.45 us, 567.702 mJ vs C1 `:23` 1229.44 us, 235.789 mJ -> 2.41x energy, 2.25x time. 14: C0 `:41` 2799.74 us, 543.479 mJ vs C1 `:42` 1317.93 us, 233.292 mJ -> 2.33x, 2.12x. 7: C0 `:60` 2931.89 us, 517.355 mJ (net 331.505), 175.398 W vs C1 `:61` 1341.58 us, 225.655 mJ (net 140.613), 166.909 W -> total 2.29x, net 2.36x, time 2.19x. (Ratios = C0/C1.)
  - Evidence 2 (why, Nsight Compute; byte/instruction counts, ncu ran at default clocks): 56: C0 `experiments/conv/ncu_metrics.csv:2` l2_B 2735853216, l1_B 20418396160, lsu_warp_inst 230039552, fma_active_pct 9.72 vs C1 `:3` 418667104, 2060320768, 48470016, 25.96 -> 6.5x fewer L2 bytes, 9.9x fewer L1 bytes, 4.7x fewer load/store instructions, 2.7x higher FP32-pipe use.
  - When the gain is smaller: on 28/14/7 the 8x8 tiles don't divide the image, so C1 executes 1.31x the useful FLOPs (`hw_flops_per_useful` 1.306 at `experiments/conv/ncu_metrics.csv:15`, `:27`, `:39`; 1.0 at `:3`), and the energy gain falls to 2.3-2.4x.
  - **On the RTX PRO 5000:** C1 cuts energy 2.25–3.12x against C0 (block 256), the same factor as time (2.29–3.13x).
    - 56: C0 `results/RTX_5000/conv_rtx/results.csv:3` 1881.83 us, 560.221 mJ vs C1 `:4` 600.591 us, 179.555 mJ (3.12x energy, 3.13x time).
    - 14: C0 `results/RTX_5000/conv_rtx/results.csv:39` 1845.92 us, 549.578 mJ vs C1 `:40` 807.283 us, 244.294 mJ (2.25x, 2.29x).
    - Every whole call there runs at the 300 W cap, so the L40S finding that energy falls more than time (because C1 draws less power) is not testable on the RTX. It is not contradicted.

### Conv: explicit im2col + GEMM (C1 -> C2)

- **Claim:** Unfolding into an explicit im2col buffer and running the tiled SGEMM costs 1.51x *more* energy than C1 on the 56x56 layer at about the same time (0.97x), but uses 0.55-0.80x C1's energy on the three smaller layers, where the buffer is 29-116 MB instead of 231 MB.
  - Evidence 1: 56: C1 `experiments/conv/results.csv:4` 941.006 us, 176.665 mJ, 186.795 W; C2 `:5` 909.544 us, 266.886 mJ, 291.417 W, bytes_ws 231211008. 28: C1 `:23` 235.789 mJ vs C2 `:24` 189.553 mJ (0.80x; bytes_ws 115605504). 14: `:42` 233.292 vs `:43` 137.072 mJ (0.59x). 7: `:61` 225.655 vs `:62` 124.471 mJ (0.55x; bytes_ws 28901376).
  - Evidence 2 (phase rows, one kernel replayed alone): at 56 the im2col kernel alone is `experiments/conv/results.csv:6` 503.294 us, 140.658 mJ and the GEMM alone `:7` 403.689 us, 134.122 mJ, so im2col is about half the phase energy (140.658 / (140.658 + 134.122) = 51%); at 7 it is `:63` 12.3124 mJ vs GEMM `:64` 112.626 mJ (10%).
  - **On the RTX PRO 5000:** same shape. C2 costs 1.25x C1's energy at 56x56 (`results/RTX_5000/conv_rtx/results.csv:5` 224.130 vs `:4` 179.555 mJ), where it is also 1.24x slower (745.801 vs 600.591 us). On the smaller layers it costs 0.68x (28: `results/RTX_5000/conv_rtx/results.csv:23` 157.370 vs `:22` 230.844 mJ), 0.47x (14: `:41` 115.908 vs `:40` 244.294 mJ) and 0.46x (7: `:59` 112.212 vs `:58` 243.766 mJ). The im2col kernel alone is 56% of the phase energy at 56x56 (`results/RTX_5000/conv_rtx/results.csv:6` 125.427 vs GEMM `:7` 98.7759 mJ) and 12% at 7x7 (`:60` 13.4045 vs `:61` 100.194 mJ).

### Conv: removing the im2col buffer (C2 -> C3) and the energy per extra DRAM byte

- **Claim:** Gathering the GEMM's B tile on the fly (C3, same SGEMM, no buffer) uses 2.73x less energy than C2 at 56x56, shrinking to 1.08x at 7x7; dividing the extra net energy by the extra DRAM bytes gives 272-432 pJ per extra DRAM byte.
  - Evidence 1: C2/C3 total energy: 56 `experiments/conv/results.csv:5` 266.886 vs `:8` 97.6072 mJ (2.73x; time 909.544 vs 407.76 us = 2.23x); 28 `:24` 189.553 vs `:27` 97.8826 (1.94x); 14 `:43` 137.072 vs `:46` 102.371 (1.34x); 7 `:62` 124.471 vs `:65` 115.32 (1.08x).
  - Evidence 2: same GEMM: C3 whole call 407.76 us (`experiments/conv/results.csv:8`) vs C2's GEMM phase 403.689 us (`:7`). pJ/byte = (C2 net - C3 net) / (C2 dram_total_B - C3 dram_total_B): 56 (209.23 - 71.7597 mJ, `experiments/conv/results.csv:5`, `:8`) / (438825344 - 39680 B, `experiments/conv/ncu_metrics.csv:4`, `:5`) = 313 pJ/B; 28 (149.541 - 72.7051, `experiments/conv/results.csv:24`, `:27`) / (193463040 - 25216, `experiments/conv/ncu_metrics.csv:16`, `:17`) = 397 pJ/B; 14 (98.7386 - 69.019, `experiments/conv/results.csv:43`, `:46`) / (68873984 - 25216, `experiments/conv/ncu_metrics.csv:28`, `:29`) = 432 pJ/B; 7 (78.6352 - 70.7698, `experiments/conv/results.csv:62`, `:65`) / (28943488 - 25216, `experiments/conv/ncu_metrics.csv:40`, `:41`) = 272 pJ/B. This includes im2col's own instructions, so it is an upper bound on DRAM cost.
  - **On the RTX PRO 5000:** C3 beats C2 on every layer, by a gap that shrinks the same way as on the L40S: 2.34x at 56x56 (`results/RTX_5000/conv_rtx/results.csv:5` 224.130 vs `:8` 95.8995 mJ), 1.71x at 28 (`:23` 157.370 vs `:26` 92.2104), 1.25x at 14 (`:41` 115.908 vs `:44` 92.5744) and 1.08x at 7 (`:59` 112.212 vs `:62` 103.956 mJ). No pJ-per-extra-DRAM-byte figure is computed for the RTX: at the cap the extra energy is just 300 W × the extra time, and the RTX run has no Nsight counters.

### Conv: Winograd F(2x2,3x3) (C3 -> C4)

- **Claim:** Winograd executes 0.45-0.55x the FP32 FLOPs of C3 (ncu), but energy does not fall with the FLOPs: on 14x14 and 7x7 net energy falls only to 0.735-0.748x (total 0.61-0.64x) while time falls to 0.40-0.44x; on 28x28 net energy ties (0.993x); on 56x56 it loses on both (net 1.62x, time 1.45x) because its transform buffers spill from L2 to DRAM.
  - Evidence 1: 56: C3 `experiments/conv/results.csv:8` 407.76 us, 97.6072 mJ (net 71.7597), 237.831 W; C4 `:9` 590.613 us, 153.778 mJ (net 116.339), 258.658 W. 28: C3 `:27` 397.189 us, net 72.7051 vs C4 `:28` 328.158 us, net 72.2085. 14: C3 `:46` 526.146 us, 102.371 mJ (net 69.019), 193.196 W vs C4 `:47` 231.805 us, 65.4194 mJ (net 50.7255), 280.475 W. 7: C3 `:65` 702.813 us, 115.32 mJ (net 70.7698), 162.795 W vs C4 `:66` 277.824 us, 70.5429 mJ (net 52.9319), 252.623 W.
  - Evidence 2 (why): executed FLOPs `flops_ncu` C4/C3: 56 `experiments/conv/ncu_metrics.csv:6` 3378429952 / `:5` 7398752256 = 0.457; 7 `:42` 4321181696 / `:41` 7851737088 = 0.550. DRAM bytes at 56: C3 `:5` 39680 B vs C4 `:6` 327257216 B (C4 workspace bytes_ws 205783040 at `experiments/conv/results.csv:9`, whose l2_kb column is 98304, i.e. the workspace is about twice the 96 MB L2). Where C4 wins on time it draws more power (14: 280.475 vs 193.196 W; 7: 252.623 vs 162.795 W), so its energy saving is smaller than its time saving.
  - **On the RTX PRO 5000:** same pattern.
    - Winograd loses to C3 at 56x56: 1.28x energy (`results/RTX_5000/conv_rtx/results.csv:9` 122.310 vs `:8` 95.8995 mJ).
    - It wins on the smaller layers: 0.74x at 28 (`results/RTX_5000/conv_rtx/results.csv:27` 68.3048 vs `:26` 92.2104 mJ), 0.57x at 14 (`:45` 52.7534 vs `:44` 92.5744) and 0.57x at 7 (`:63` 58.7961 vs `:62` 103.956 mJ).
    - The L40S finding that Winograd's energy falls less than its time is not testable on the RTX: under the 300 W cap the energy ratio tracks the time ratio (0.58x and 0.56x time at 14 and 7: `results/RTX_5000/conv_rtx/results.csv:45` 176.751 vs `:44` 303.134 us; `:63` 197.466 vs `:62` 351.407 us).

### Conv: how close our best rung is to PyTorch/cuDNN

- **Claim:** Our best FP32 rung matches cuDNN-benchmark (K0) on the two small layers (C4 uses 0.955x K0's energy at 14x14 and 0.973x at 7x7) but uses 1.21x (28x28, C4) and 1.45x (56x56, C3) K0's energy on the large layers; against the cheapest forced cuDNN algorithm it uses 1.56-2.36x.
  - Evidence 1: 14: C4 `experiments/conv/results.csv:47` 231.805 us, 65.4194 mJ vs K0 `experiments/conv/results_torch.csv:10` 255.246 us, 68.4891 mJ (0.955x energy, 0.91x time). 7: C4 `experiments/conv/results.csv:66` 277.824 us, 70.5429 mJ vs K0 `experiments/conv/results_torch.csv:14` 268.116 us, 72.4714 mJ (0.973x energy, 1.04x time). 28: C4 `experiments/conv/results.csv:28` 328.158 us, 93.0101 mJ vs K0 `experiments/conv/results_torch.csv:6` 266.354 us, 76.9603 mJ (1.21x, 1.23x). 56: C3 `experiments/conv/results.csv:8` 407.76 us, 97.6072 mJ vs K0 `experiments/conv/results_torch.csv:2` 230.92 us, 67.3013 mJ (1.45x, 1.77x).
  - Evidence 2: cheapest forced cuDNN per layer (total energy, `experiments/conv/results.csv`): 56 `cudnn_winograd` `:19` 62.6389 mJ (our C3 = 1.56x); 28 `cudnn_winograd_nonfused` `:39` 39.3608 mJ (our C4 = 2.36x); 14 `:58` 39.1518 mJ (1.67x); 7 `:77` 43.8467 mJ (1.61x).
  - **On the RTX PRO 5000:** our best rung no longer matches K0 on the small layers.
    - C4 uses 1.20x K0's energy at 14x14 (`results/RTX_5000/conv_rtx/results.csv:45` 52.7534 vs `results/RTX_5000/conv_rtx/results_torch.csv:10` 44.0820 mJ) and 1.29x at 7x7 (`results/RTX_5000/conv_rtx/results.csv:63` 58.7961 vs `results/RTX_5000/conv_rtx/results_torch.csv:14` 45.7529 mJ).
    - On the large layers it uses 1.64x (28, C4 `results/RTX_5000/conv_rtx/results.csv:27` 68.3048 vs `results/RTX_5000/conv_rtx/results_torch.csv:6` 41.7518 mJ) and 1.83x (56, C3 `results/RTX_5000/conv_rtx/results.csv:8` 95.8995 vs `results/RTX_5000/conv_rtx/results_torch.csv:2` 52.3700 mJ).
    - Against the cheapest forced cuDNN algorithm our best rung does better than on the L40S, 1.23–1.87x vs 1.56–2.36x: 56 `cudnn_fft_tiling` `results/RTX_5000/conv_rtx/results.csv:18` 51.4117 mJ; 28 `cudnn_winograd_nonfused` `:37` 41.7791; 14 `:55` 42.8066; 7 `:73` 46.0071 mJ.
    - So what changed is K0, which is within 3% of the cheapest option on the RTX (next section).

### Conv: data layout and production im2col (torch extras)

- **Claim:** `channels_last` (NHWC) tensors cost 5-35% more energy than NCHW K0 on this torch/cuDNN build, and PyTorch's own unfold + cuBLAS GEMM costs 2.07-4.20x K0.
  - Evidence 1: NHWC vs K0 (`experiments/conv/results_torch.csv`): 56 `:3` 90.5949 vs `:2` 67.3013 mJ (+35%); 28 `:7` 81.5574 vs `:6` 76.9603 (+6%); 14 `:11` 72.0724 vs `:10` 68.4891 (+5%); 7 `:15` 78.1609 vs `:14` 72.4714 (+8%). Unfold+GEMM: `:5` 282.68 (4.20x), `:9` 173.859 (2.26x), `:13` 141.486 (2.07x), `:17` 215.63 (2.98x).
  - Evidence 2 (why NHWC costs more): its kernel list adds `nchwToNhwcKernel` / `nhwcToNchwKernel` layout conversions around the same fused Winograd (`experiments/conv/ncu_metrics_torch.csv:3`, `:11`, `:15`) and switches to FFT kernels at 28x28 (`:7`).
  - **On the RTX PRO 5000:** both cost far more than on the L40S.
    - NHWC costs +33% to +229% over K0 (L40S +5% to +35%): 56 `results/RTX_5000/conv_rtx/results_torch.csv:3` 69.5854 vs `:2` 52.3700 mJ; 28 `:7` 60.6664 vs `:6` 41.7518; 14 `:11` 74.2458 vs `:10` 44.0820; 7 `:15` 150.427 vs `:14` 45.7529 mJ.
    - Unfold+GEMM costs 4.0–4.6x K0 (L40S 2.07–4.20x): `results/RTX_5000/conv_rtx/results_torch.csv:5` 232.372, `:9` 193.795, `:13` 176.421, `:17` 185.631 mJ.
    - The kernel lists that explained the NHWC cost on the L40S are not available for the RTX (no Nsight run).

### Transformer layer: Fusion in the prefill layer

- **Claim:** Fusing the prefill layer from 11 to 7 kernels (head split/merge folded into a strided attention, GELU into the up-GEMM epilogue, residual add into the down-GEMM) cuts prefill-layer energy by 6-8% and time by 6-8% at default clocks under the 350 W cap (4x2048 tokens), in both harnesses, with random or real Llama-2-7B weights.
  - Evidence 1 (keb, reference): `experiments/final_results/l40s_keb/layer_1_layer_prefill.csv` unfused_A9 median of `:2` 6.96140 J, `:7` 6.97209 J, `:10` 6.97632 J = 6.97209 J; fused_A9 median of `:4` 6.55773 J, `:5` 6.55486 J, `:8` 6.61797 J = 6.55773 J (-5.9%); fused_A10d_br128_x4 median of `:3` 6.48537 J, `:6` 6.48749 J, `:9` 6.48203 J = 6.48537 J (-7.0%). Time medians: unfused 19971.3 µs vs fused_A10d 18561.2 µs (-7.1%). Same medians printed in `experiments/final_results/l40s_keb/layer.log:20`, `:21`, `:22`.
  - Evidence 2 (own harness, same run each): `experiments/final_results/l40s_final/layer_fused/results_layer_a9_d4.csv:2` prefill native 7023.91 mJ, 20101.3 µs vs `:5` prefill_fused (A9 strided) 6496.53 mJ, 18607.4 µs = -7.5% energy, -7.4% time. `experiments/final_results/l40s_final/layer_fused/results_layer_best_d6.csv:2` 6977.72 mJ, 20052.9 µs vs `:5` prefill_fused (A10d) 6397.58 mJ, 18467.8 µs = -8.3% / -7.9%.
  - Evidence 3 (where the saving comes from, per-kernel, `experiments/final_results/l40s_final/layer_fused/results_kernels_a9_d4.csv`): up_gemm `:9` 1757.28 mJ + gelu `:10` 157.342 mJ = 1914.6 mJ vs up_gemm_gelu `:18` 1514.66 mJ (-400 mJ, the largest piece); split_heads `:4` 158.276 + attention_A9 `:5` 420.911 + merge_heads `:6` 49.6728 = 628.9 mJ vs attention_strided_A9 `:15` 431.26 mJ (-198 mJ); down_gemm `:11` 1679.91 + add_out `:12` 72.8395 = 1752.7 mJ vs down_gemm_residual `:19` 1704.58 mJ (-48 mJ). The fused up-GEMM+GELU kernel is also faster than the plain up GEMM alone: 4292.27 µs at 1341 MHz (`:18`) vs 5074.37 µs at 1146 MHz (`:9`), both ~346-353 W.
  - Evidence 4 (holds with real weights and under clock locks): real Llama-2-7B weights `experiments/final_results/l40s_final/layer_real/results_layer_real.csv:2` 6836.09 mJ vs `:5` 6197.18 mJ (-9.3%); random in the same stage `experiments/final_results/l40s_final/layer_real/results_layer_random.csv:2` 6935.88 vs `:5` 6355.86 (-8.4%); keb real weights `experiments/final_results/l40s_keb/layer_2_layer_prefill_llama.csv` unfused median of `:2` 6.90586, `:7` 6.91136, `:10` 6.96685 = 6.91136 J vs fused_A10d median of `:3` 6.28251, `:6` 6.28214, `:9` 6.22349 = 6.28214 J (-9.1%). Locked 1500 MHz: `experiments/final_results/l40s_final/layer_clk/results_layer.csv:2` 6606.23 vs `:5` 6317.48 mJ (-4.4%); locked 1200 MHz: `:11` 6848.84 vs `:14` 6328.75 mJ (-7.6%).

### Transformer layer: Decode attention kernel inside the decode layer (fp8 KV cache)

- **Claim:** Inside the decode layer (16 seqs, KV 4096, default clock), the fp8-KV-cache attention D7 cuts decode-layer energy by 33% and time by 37% vs D4; D6 vs D4 makes no difference (<1%). Decode attention is ~72% of the decode layer's energy, so the attention kernel choice dominates this phase.
  - Evidence 1 (keb): `experiments/final_results/l40s_keb/layer_3_layer_decode.csv` D4_gqa median of `:2` 0.538981, `:7` 0.535420, `:10` 0.536024 = 0.536024 J (1730.0 µs); D7_fp8_unroll2 median of `:3` 0.361701, `:6` 0.358009, `:9` 0.358695 = 0.358695 J (1098.1 µs) = -33.1% energy, -36.5% time; D6_unroll2 median of `:4` 0.530080, `:5` 0.531301, `:8` 0.536711 = 0.531301 J (-0.9%). Real weights: `experiments/final_results/l40s_keb/layer_4_layer_decode_llama.csv` D7 median 0.355237 J (`:3` 0.354455, `:6` 0.355237, `:9` 0.355992) vs D4 0.532733 J (`:2` 0.535486, `:7` 0.532733, `:10` 0.532369).
  - Evidence 2 (own harness, D4 vs D6 only): `experiments/final_results/l40s_final/layer_fused/results_layer_a9_d4.csv:8` decode D4 509.101 mJ, 1732.52 µs vs `experiments/final_results/l40s_final/layer_fused/results_layer_best_d6.csv:8` decode D6 511.949 mJ, 1731.68 µs (+0.6%).
  - Evidence 3 (share): `experiments/final_results/l40s_final/layer_fused/results_kernels_a9_d4.csv:23` attention_D4 368.974 mJ, 1277.13 µs of the 509.101 mJ / 1732.52 µs layer (`experiments/final_results/l40s_final/layer_fused/results_layer_a9_d4.csv:8`) = 72% of energy, 74% of time.
  - Caveat: every D7 row carries keb's `launch_bound` flag (`experiments/final_results/l40s_keb/layer.log:59`, `:62`, `:65`).

### Transformer layer: Softmax block size

- **Claim:** The best thread-block size for an fp32 softmax grows with row length: at 32768 columns block 1024 uses 24-25% less energy than block 256 (block 256 costs +31-33%), while at 4096 columns block 256 is best by 2-4%; both harnesses agree for the fp32 kernels (S3/S4).
  - Evidence 1 (own, 128 MB input): `experiments/final_results/l40s_final/softmax_blk/results.csv:2` S3 N=4096 b256 114.093 mJ vs `:4` b1024 118.347 mJ (+3.7%); `:20` S3 N=32768 b256 151.385 mJ, 547.7 GB/s, 322.3 W vs `:22` b1024 113.938 mJ, 782.4 GB/s, 346.0 W (b256 +32.9%).
  - Evidence 2 (keb): `experiments/final_results/l40s_keb/softmax_blk_1_softmax_blk.csv` (16384x4096) S3 b256 median of `:4` 0.240405, `:19` 0.242792, `:22` 0.242964 = 0.242792 J vs b1024 median of `:6` 0.250681, `:13` 0.248167, `:30` 0.245680 = 0.248167 J (+2.2%); `experiments/final_results/l40s_keb/softmax_blk_2_softmax_blk.csv` (2048x32768) S3 b256 median of `:4` 0.313913, `:19` 0.313253, `:22` 0.316362 = 0.313913 J vs b1024 median of `:6` 0.239051, `:13` 0.239236, `:30` 0.239173 = 0.239173 J (b256 +31.2%).
  - Why (from the same rows): with 256 threads per long row the kernel does not saturate DRAM (547.7 vs 782.4 GB/s in Evidence 1) and runs longer at lower power, so energy follows time.
  - Exception: the fp16-I/O kernel S8 at 32768 columns disagrees between harnesses (see Caveats).

## 5. Fastest vs most energy-efficient

### Row ops: Fastest vs most energy-efficient

- **Claim:** Within one clock setting, the fastest variant was also the cheapest in 83 of 112 (file, shape, clock) groups; where they differed, the cheapest saved 0.3–29.3% energy. Across clock settings the gap is larger: for softmax 16384×4096 the cheapest config (S8 at 900 MHz) uses 19.3% less energy than the fastest (torch_fp16 at default) for 4.2% more time, and at 128×32768 30.1% less for ~22% more time.
  - Evidence 1 (count): `python -c "import pandas as pd,glob,os; d=pd.concat([pd.read_csv(f).assign(file=os.path.basename(f)) for f in glob.glob('results/NVIDIA_L40S/[slm]*.csv')]); d=d[d.status=='ok']; d['lock']=d.sm_lock_mhz.fillna(0); m=d.groupby(['file','M','N','lock','variant'])[['time_per_call_s','energy_per_call_j']].median().reset_index(); s=m.groupby(['file','M','N','lock']).apply(lambda x: (x.time_per_call_s.idxmin()==x.energy_per_call_j.idxmin(), 100*(1-x.energy_per_call_j.min()/x.energy_per_call_j[x.time_per_call_s.idxmin()]))); print(sum(a for a,b in s), len(s), 'max saving of cheapest vs fastest %.1f' % max(b for a,b in s))"` → `83 112 max saving of cheapest vs fastest 29.3` (pandas prints a DeprecationWarning; harmless).
  - Evidence 2 (softmax 16384×4096): fastest torch_fp16 default `results/NVIDIA_L40S/softmax_clocks.csv:4` 332.3, `:20` 331.9, `:24` 331.7, `:38` 332, `:48` 331.1 (median **331.9 µs**), `results/NVIDIA_L40S/softmax_clocks.csv:4` 114.8, `:20` 114.7, `:24` 114.7, `:38` 117, `:48` 114.6 (median **114.7 mJ**); cheapest S8 at 900 MHz 345.9 µs, 92.56 mJ (rows under SM clock locks) → 92.56/114.7 − 1 = −19.3%, 345.9/331.9 − 1 = +4.2%.
  - Evidence 3 (softmax 128×32768): fastest torch_fp16 default `results/NVIDIA_L40S/softmax_clocks.csv:63` 8.862, `:77` 8.899, `:82` 8.825, `:94` 8.843, `:103` 8.903 (median **8.862 µs**), `results/NVIDIA_L40S/softmax_clocks.csv:63` 3.097, `:77` 3.099, `:82` 3.096, `:94` 3.096, `:103` 3.1 (median **3.097 mJ**); cheapest S8 at 2100 MHz `results/NVIDIA_L40S/softmax_clocks.csv:168` 10.86, `:177` 10.86, `:189` 10.85, `:203` 10.83, `:205` 10.83 (median **10.85 µs**), 2.166 mJ (energy rows under SM clock locks) → 2.166/3.097 − 1 = −30.1% energy, 10.85/8.862 − 1 = +22.4% time.
  - Evidence 4 (largest within-clock gap, MoE 65536×64 at 2100 MHz): fastest R5 `results/NVIDIA_L40S/moe_clocks.csv:172` 31.24, `:183` 31.24, `:199` 31.24, `:202` 31.24, `:221` 31.24 (median **31.24 µs**), `results/NVIDIA_L40S/moe_clocks.csv:172` 10.66, `:183` 10.57, `:199` 10.36, `:202` 10.41, `:221` 10.59 (median **10.57 mJ**); cheapest R2 `results/NVIDIA_L40S/moe_clocks.csv:174` 35.35, `:185` 35.36, `:190` 35.36, `:200` 35.46, `:218` 35.47 (median **35.36 µs**), `results/NVIDIA_L40S/moe_clocks.csv:174` 7.503, `:185` 7.54, `:190` 7.425, `:200` 7.47, `:218` 7.357 (median **7.47 mJ**) → −29.3% energy, +13.2% time; power R2 `results/NVIDIA_L40S/moe_clocks.csv:174` 212.2, `:185` 213.3, `:190` 210, `:200` 210.6, `:218` 207.4 (median **210.6 W**) vs R5 `results/NVIDIA_L40S/moe_clocks.csv:172` 341.2, `:183` 338.5, `:199` 331.6, `:202` 333.1, `:221` 339.2 (median **338.5 W**). R2 runs 107.6 vs 143.7 thread-instructions/element at 26% vs 89% occupancy (`results/NVIDIA_L40S/profile_moe_main.csv:24`, `:48`).
  - Evidence 5 (low power is not low energy): softmax 128×32768 L2, S0 `results/NVIDIA_L40S/softmax_l2.csv:165` 117.4, `:174` 115.5, `:189` 118, `:199` 115.8, `:206` 117.5 (median **117.4 W**) and `results/NVIDIA_L40S/softmax_l2.csv:165` 992.2, `:174` 976.1, `:189` 997.5, `:199` 978.9, `:206` 993.1 (median **992.2 mJ**) vs S7 `results/NVIDIA_L40S/softmax_l2.csv:171` 324.8, `:175` 319.8, `:190` 324.8, `:203` 331.8, `:207` 322.6 (median **324.8 W**) and 5.091 mJ (rows under Precision): 1/2.8 of the power, 195× the energy.

### Attention: Fastest vs most energy-efficient variant

- **Claim:** At the power cap the fastest variant is the most energy-efficient one: in keb, the energy ranking of all variants equals the time ranking in 7 of 8 attention shapes, and the one exception is a 0.15% tie; in the own final run the only rank swaps among our kernels are between variants within 1.1% of each other.
  - Evidence 1 (keb, all 8 shape files, medians): `python -c "import pandas as p,glob;[print(f.split('/')[-1],(lambda g:list(g.energy_per_call_j.sort_values().index)==list(g.time_per_call_s.sort_values().index))(p.read_csv(f).groupby('variant')[['energy_per_call_j','time_per_call_s']].median())) for f in sorted(glob.glob('experiments/final_results/l40s_keb/attn_d64_*.csv')+glob.glob('experiments/final_results/l40s_keb/attn_causal_*.csv'))]"` → True for 7 files, False only for `experiments/final_results/l40s_keb/attn_causal_4_attn_d128.csv`, where A9 (median of `:4` 2.8475, `:11` 2.8485, `:21` 2.8485 = 2.8485 J; time median 8134.0 µs) and A10b (median of `:5` 2.8534, `:13` 2.8260, `:20` 2.8528 = 2.8528 J; time median 8125.7 µs) swap.
  - Evidence 2 (own final run, ours only): D=64 S=1024 fastest is A10d (`experiments/final_results/l40s_final/attn10/results.csv:8` 223.397 µs, 79.1429 mJ) but cheapest is A10c (`:7` 225.284 µs, 78.5738 mJ; 0.7% less energy); D=64 causal S=4096 fastest A10c (`:38` 2036.93 µs, 709.192 mJ), cheapest A10d (`:39` 2042.22 µs, 708.873 mJ; 0.04%). In the other 6 configs the same kernel is fastest and cheapest (A10c at D=64 S=2048/4096/8192 `:15`, `:23`, `:31`; A10d at D=128 `experiments/final_results/l40s_final/attn10/results_d128.csv:6`, `:12`, `:18`); peaked is the third swap: fastest A10c `experiments/final_results/l40s_final/attn10/results_peaked.csv:5` 3565.29 µs / 1257.04 mJ vs cheapest A10d `:6` 3591.95 µs / 1243.75 mJ, 1.1%.
  - Note: *which* 128-row variant is best differs by harness (own: A10c at D=64 non-causal, A10d at D=128 and causal; keb: A10e at D=64 S ≤ 2048, A10d everywhere else) — see "Agreement between harnesses".

### Conv: fastest = cheapest? (and what cudnn.benchmark picks)

- **Claim:** Among 15 FP32 options per layer (C0-C4, 7 forced cuDNN algorithms, torch K0 / NHWC / unfold+GEMM), the fastest option is also the lowest-energy one on 28x28, 14x14 and 7x7 (forced `cudnn_winograd_nonfused`), and on 56x56 the fastest and cheapest differ by 0.1% in energy; yet torch's `cudnn.benchmark` pick (K0) uses 1.65-1.96x that option's energy and is 1.23-1.86x slower.
  - Evidence 1: `cudnn_winograd_nonfused` vs K0: 28 `experiments/conv/results.csv:39` 143.359 us, 39.3608 mJ vs `experiments/conv/results_torch.csv:6` 266.354 us, 76.9603 mJ (1.96x energy, 1.86x time); 14 `experiments/conv/results.csv:58` 168.161 us, 39.1518 mJ vs `experiments/conv/results_torch.csv:10` 255.246 us, 68.4891 mJ (1.75x, 1.52x); 7 `experiments/conv/results.csv:77` 218.559 us, 43.8467 mJ vs `experiments/conv/results_torch.csv:14` 268.116 us, 72.4714 mJ (1.65x, 1.23x). 56: fastest `cudnn_fft_tiling` `experiments/conv/results.csv:18` 218.814 us, 62.701 mJ; cheapest `cudnn_winograd` `:19` 249.806 us, 62.6389 mJ (energy differs by 0.1%, inside the 1-5% trial noise).
  - Evidence 2: rank correlation of time vs total energy over the 15 options is 0.95-0.98 per layer; run from the repo root: `python -c "import pandas as pd;a=pd.read_csv('experiments/conv/results.csv');b=pd.read_csv('experiments/conv/results_torch.csv');d=pd.concat([a[a.phase=='all'],b[b.variant!='torch_cudnn_tf32']]);d=d[~((d.variant=='C0_naive_direct')&(d.block==128))];print(d.groupby(['C','H']).apply(lambda g:(len(g),round(g.time_us.corr(g.energy_mJ,method='spearman'),3))))"` -> (15, 0.979) at 56, (15, 0.975) at 28, (15, 0.961) at 14, (15, 0.95) at 7.
  - Evidence 3 (what K0 runs): `kernel_names` for K0 on every layer are `generateWinogradTilesKernel` + `scudnn_winograd_128x128...` (fused Winograd) at `experiments/conv/ncu_metrics_torch.csv:2`, `:6`, `:10`, `:14`.
  - **On the RTX PRO 5000:** the result holds, and cuDNN's own pick is close to optimal there.
    - The RTX has 14 FP32 options per layer: `cudnn_direct` and fused `cudnn_winograd` are unsupported on every layer (`results/RTX_5000/conv_rtx/check_gpu.log:4-5`, `:34-35`, `:64-65`, `:94-95`).
    - The fastest option is the cheapest on 56x56 (`cudnn_fft_tiling`, `results/RTX_5000/conv_rtx/results.csv:18` 170.671 us, 51.4117 mJ) and on 14x14 (`cudnn_winograd_nonfused`, `:55` 143.961 us, 42.8066 mJ).
    - On 28x28 and 7x7 the fastest (`cudnn_winograd_nonfused`, `results/RTX_5000/conv_rtx/results.csv:37` 139.306 us, 41.7791 mJ; `:73` 154.125 us, 46.0071 mJ) is 0.07% and 0.56% above the cheapest, which is K0 (`results/RTX_5000/conv_rtx/results_torch.csv:6` 140.414 us, 41.7518 mJ; `:14` 154.801 us, 45.7529 mJ).
    - Time vs energy rank correlation is 0.991–1.000 per layer (command CR1 in *GPU generation: conv on the RTX PRO 5000*).
    - Unlike on the L40S, K0 is within 3% of the cheapest option on every layer (1.019x, 1.000x, 1.030x, 1.000x). Which kernels K0 runs on the RTX is not known (no Nsight run), and fused Winograd is not among the options there.

## 6. Number of experts and top-k

k is tied to the expert count in every MoE file (k = 2, 4, 8, 8 for 8, 16, 64, 256 experts), so the two cannot be separated. The real-model counterpart (32 vs 64 experts) is under *Levers with little or no effect → Model/MoE*.

### Row ops: Number of experts / top-k

- **Claim:** At a fixed 256 MB of fp32 logits, the fused R5 kernel costs the same at 8 and 16 experts (174.9 vs 174.8 mJ), 35% more at 64 experts (236.5 mJ) and 7.5% less at 256 experts (161.8 mJ); energy follows instructions per element, not bytes. PyTorch's cost instead falls with the token count M (5009 → 1162 mJ), so the custom kernel's advantage shrinks from 28.6× to 7.2×. k is tied to E (k = 2, 4, 8, 8 for 8, 16, 64, 256 experts), so expert count and top-k cannot be separated in this data.
  - Evidence 1 (R5, DRAM): 8 experts `results/NVIDIA_L40S/moe_dram.csv:3` 174.2, `:18` 175.4, `:31` 174.5, `:42` 174.9, `:53` 175.6 (median **174.9 mJ**); 16 `results/NVIDIA_L40S/moe_dram.csv:66` 174.8, `:69` 174.9, `:81` 174.6, `:99` 174.6, `:109` 174.8 (median **174.8 mJ**); 64 `results/NVIDIA_L40S/moe_dram.csv:120` 236.8, `:126` 234.4, `:142` 236.7, `:151` 234.3, `:161` 236.5 (median **236.5 mJ**); 256 `results/NVIDIA_L40S/moe_dram.csv:172` 161.7, `:186` 163.3, `:193` 161.7, `:206` 163.2, `:219` 161.8 (median **161.8 mJ**).
  - Evidence 2 (torch, DRAM): 8 `results/NVIDIA_L40S/moe_dram.csv:10` 5057, `:21` 4953, `:26` 5009, `:39` 5007, `:46` 5009 (median **5009 mJ**); 16 `results/NVIDIA_L40S/moe_dram.csv:59` 2819, `:74` 2820, `:82` 2846, `:98` 2846, `:103` 2820 (median **2820 mJ**); 64 `results/NVIDIA_L40S/moe_dram.csv:112` 1330, `:125` 1329, `:138` 1329, `:147` 1329, `:157` 1329 (median **1329 mJ**); 256: 1162 mJ (rows under "MoE routing ladder", custom vs PyTorch, Evidence 2).
  - Why (profile, R5 thread-instructions/element): 44.4 (8 experts), 68.6 (16), 143.7 (64), 104.8 (256) (`results/NVIDIA_L40S/profile_moe_main.csv:49`, `:46`, `:42`, `:45`); DRAM traffic is 1.002–1.010× min at all four (same rows).
  - The best fp32 kernel also changes with E: R5 at 8/16/256 experts, R2 at 64 experts (DRAM 231.5 vs R5 236.5 mJ; L2 `results/NVIDIA_L40S/moe_l2.csv:119` 9.906, `:130` 9.968, `:134` 9.834, `:153` 9.936, `:163` 10.07 (median **9.936 mJ**) vs R5 `results/NVIDIA_L40S/moe_l2.csv:120` 10.87, `:126` 10.87, `:142` 10.87, `:151` 10.77, `:161` 10.77 (median **10.87 mJ**)).

## 7. SM clock locks

The per-mix serving table for the real MoE models is under *Batch size, request mix and serving*; the last two sections compare it with the energy model's prediction and explain why the memory clock was not tested. The Row ops, Decode and Transformer layer sections include the below-900 MHz re-measurement (*Below-900 MHz sweep* in the Appendix).

### Row ops: SM clock locks

- **Claim:** For DRAM-bound row ops (softmax and LayerNorm 16384×4096, 256 MB), locking the SM clock to 900 MHz lowers energy per call by 23.5% to 29.2% vs default for every non-naive variant, with time per call changing by only −1.5% to +4.9%; the exception is softmax `torch_fp16` (best at 2100 MHz, −4.8%; +15.8% energy and +79% time at 900 MHz), and the naive one-thread-per-row kernels (S0, S1, L0: best at 2100 MHz, −18.2% to −20.5%).
  - Evidence 1 (S8, softmax 16384×4096): default `results/NVIDIA_L40S/softmax_clocks.csv:11` 123.4, `:23` 121, `:29` 121, `:37` 121, `:51` 121 (median **121 mJ**); 900 MHz `results/NVIDIA_L40S/softmax_clocks.csv:532` 90.93, `:548` 92.46, `:556` 92.56, `:569` 93.29, `:583` 93.03 (median **92.56 mJ**) → −23.5% (92.56/121.0 − 1). Time default `results/NVIDIA_L40S/softmax_clocks.csv:11` 346.7, `:23` 346.6, `:29` 346.7, `:37` 346.8, `:51` 346.7 (median **346.7 µs**); 900 MHz `results/NVIDIA_L40S/softmax_clocks.csv:532` 346.4, `:548` 345.9, `:556` 345.9, `:569` 345.9, `:583` 346 (median **345.9 µs**) → −0.2%.
  - Evidence 2 (softmax `torch_fp16` 16384×4096, the exception): default `results/NVIDIA_L40S/softmax_clocks.csv:4` 114.8, `:20` 114.7, `:24` 114.7, `:38` 117, `:48` 114.6 (median **114.7 mJ**); 2100 MHz `results/NVIDIA_L40S/softmax_clocks.csv:116` 109.2, `:122` 110.3, `:139` 108.5, `:142` 108.4, `:153` 110.4 (median **109.2 mJ**) (−4.8%); 900 MHz `results/NVIDIA_L40S/softmax_clocks.csv:536` 130.7, `:549` 132.9, `:564` 135.9, `:574` 133.4, `:580` 132.8 (median **132.9 mJ**) (+15.8%). Time default `results/NVIDIA_L40S/softmax_clocks.csv:4` 332.3, `:20` 331.9, `:24` 331.7, `:38` 332, `:48` 331.1 (median **331.9 µs**); 900 MHz `results/NVIDIA_L40S/softmax_clocks.csv:536` 594.2, `:549` 594.2, `:564` 594.2, `:574` 594.2, `:580` 594.2 (median **594.2 µs**) (+79.0%). Why: `torch_fp16` runs 75.2 thread-instructions/element vs S8's 51.8 (`results/NVIDIA_L40S/profile_softmax_main.csv:84` vs `:68`), so it becomes instruction-bound at low clocks.
  - Evidence 3 (full table, every variant × lock, % vs default): `python -c "import pandas as pd; d=pd.read_csv('results/NVIDIA_L40S/softmax_clocks.csv'); d=d[d.status=='ok']; d['lock']=d.sm_lock_mhz.fillna(0); m=d.groupby(['M','N','variant','lock']).energy_per_call_j.median().unstack('lock'); print((100*(m.div(m[0],axis=0)-1)).round(1).to_string())"` (replace `softmax_clocks` with `layernorm_clocks`, and `energy_per_call_j` with `time_per_call_s` for time). Output at 16384×4096, 900 MHz: S2 −27.3, S3 −24.2, S4 −25.4, S5 −24.2, S6 −26.3, S7 −27.7, S8 −23.5, torch −27.9, torch_fp16 +15.8, S0 +0.6, S1 −1.4; LayerNorm L1 −28.9, L2 −28.6, L3 −28.9, torch −29.2, torch_fp16 −28.8, L0 +6.0. Time at 900 MHz for the same non-naive variants: −1.5% (softmax torch) to +4.9% (S5).
  - Evidence 4 (LayerNorm L3 16384×4096): default `results/NVIDIA_L40S/layernorm_clocks.csv:6` 206.9, `:8` 208.3, `:16` 213.6, `:24` 207.7, `:27` 208.7 (median **208.3 mJ**); 900 MHz `results/NVIDIA_L40S/layernorm_clocks.csv:305` 148.2, `:313` 147, `:314` 147, `:323` 148.2, `:331` 148.6 (median **148.2 mJ**) (148.2/208.3 − 1 = −28.9%).
  - Re-measured anchors (below-900 MHz session): the 900 MHz-vs-default saving there is 20.1–28.0% for softmax and 24.5–26.8% for LayerNorm, 2.4–4.3 points smaller than above for 10 of these 13 kernels. That session's 900 MHz rows ran 6–10 °C hotter (*Below-900 MHz sweep: caveats*, anchor drift). Example, softmax S2: default `results/NVIDIA_L40S/softmax_clocks_low.csv:3`, `:10`, `:22`, `:33`, `:36` → median 242.196 mJ; 900 MHz `:44`, `:50`, `:62`, `:69`, `:78` → median 184.361 mJ. That is −23.9%, against −27.3% in the earlier sweep.

- **Claim:** Below 900 MHz the energy minimum moves lower for 10 of the 13 DRAM-bound softmax and LayerNorm kernels (16384×4096) that were cheapest at 900 MHz. Measured in one session against that session's own 900 MHz rows, they save a further 1.3–6.2% at 210–600 MHz. Two are flat (within 1%), and PyTorch's fp32 softmax is still cheapest at 900 MHz.
  - **Real gains** (median gain above 1%, and every repeat at the best clock below every repeat at 900 MHz):
    - softmax: S2 −4.8% at 450 MHz (time −0.7%), S4 −3.8% at 450 MHz (+1.7%), S7 −4.3% at 300 MHz (+5.1%), S6 −1.3% at 450 MHz (+5.0%), S5 −3.2% at 210 MHz (+15.3%);
    - LayerNorm: L1 −3.9% at 600 MHz (−0.5%), L2 −5.0% at 450 MHz (−0.1%), L3 −6.2% at 300 MHz (+0.9%), torch −4.3% at 300 MHz (+3.5%), torch_fp16 −5.1% at 450 MHz (−1.3%).
  - **Flat:** softmax S3 −0.8% and S8 −0.9%, both at 600 MHz. The S8 repeats overlap: 96.233–97.401 mJ at 900 MHz (`results/NVIDIA_L40S/softmax_clocks_low.csv:46`, `:52`, `:58`, `:71`, `:80`) against 95.062–96.496 mJ at 600 MHz (`:124`, `:133`, `:145`, `:149`, `:154`).
  - **Still at 900 MHz:** softmax torch. 750 MHz costs +2.8% energy and +4.4% time as bandwidth falls from 771 to 739 GB/s (900 MHz `results/NVIDIA_L40S/softmax_clocks_low.csv:47`, `:56`, `:65`, `:66`, `:77` → median 177.610 mJ; 750 MHz `:89`, `:96`, `:105`, `:107`, `:119` → median 182.597 mJ).
  - Evidence 1 (LayerNorm L3, the largest gain):
    - 900 MHz: `results/NVIDIA_L40S/layernorm_clocks_low.csv:29`, `:33`, `:41`, `:45`, `:51` → median 158.823 mJ, 684.2 µs, 784.7 GB/s.
    - 300 MHz: `results/NVIDIA_L40S/layernorm_clocks_low.csv:131`, `:136`, `:139`, `:142`, `:149` → median 149.033 mJ (−6.2%), 690.6 µs, 777.4 GB/s.
    - 210 MHz: `results/NVIDIA_L40S/layernorm_clocks_low.csv:156`, `:160`, `:162`, `:167`, `:175` → median 168.675 mJ (+6.2%), 872.9 µs (+27.6%), 615.1 GB/s.
  - Evidence 2 (softmax S2):
    - 900 MHz: 184.361 mJ (rows above), 692.5 µs, 775.3 GB/s.
    - 450 MHz: `results/NVIDIA_L40S/softmax_clocks_low.csv:162`, `:176`, `:181`, `:188`, `:198` → median 175.540 mJ (−4.8%), 687.5 µs, 780.9 GB/s.
    - 210 MHz: `results/NVIDIA_L40S/softmax_clocks_low.csv:249`, `:252`, `:261`, `:269`, `:276` → median 242.978 mJ (+31.8%), 1313.4 µs (+89.7%), 408.8 GB/s.
  - Evidence 3 (command LC1, every re-measured kernel). It prints the cheapest lock; energy and time there vs 900 MHz; whether the repeat ranges separate; GB/s at 900 MHz, the best lock and 210 MHz; energy and time at 210 MHz vs 900 MHz; and median `temp_c_max` at 900 MHz and the best lock: `python -c "import pandas as pd;[print(f[:9],v[:16],(lambda m,b:'best %d dE %+.1f%% dT %+.1f%% %s | GB/s 900 %.0f best %.0f 210 %.0f | 210 dE %+.1f%% dT %+.1f%% | tmax 900 %d best %d'%(b,100*(m.E[b]/m.E[900]-1),100*(m.t[b]/m.t[900]-1),'separate' if g[g.lock==b].energy_per_call_j.max()<g[g.lock==900].energy_per_call_j.min() else 'overlap',m.B[900],m.B[b],m.B[210],100*(m.E[210]/m.E[900]-1),100*(m.t[210]/m.t[900]-1),m.c[900],m.c[b]))(m,m.drop(index=0).E.idxmin())) for f in ['softmax_clocks_low','layernorm_clocks_low','moe_clocks_e8_low','decode_clocks_low','layer_decode_clocks_low'] for d in [pd.read_csv(f'results/NVIDIA_L40S/{f}.csv').assign(lock=lambda x:x.sm_lock_mhz.fillna(0).astype(int))] for v,g in d.groupby('variant',sort=False) for m in [g.groupby('lock').agg(E=('energy_per_call_j','median'),t=('time_per_call_s','median'),B=('achieved_gbps','median'),c=('temp_c_max','median'))]]"`
  - **Where the minimum sits:** at the lowest clock whose time per call stays within about 2% of 900 MHz, with bandwidth still 765–781 GB/s (S2, S4, L1, L2, L3, LayerNorm torch_fp16). For S6, S7 and LayerNorm torch it is one step below that, at up to +5.1% time and 727–743 GB/s.
  - **What going lower costs:** below the minimum, time grows faster than power falls. At 210 MHz energy is +6.1% (LayerNorm torch) to +89.4% (softmax torch) above 900 MHz, time +27.6% to +242.9%, and bandwidth drops to 224–615 GB/s.
  - **S5 is the exception.** It does one warp per row and reaches only 507 GB/s at 900 MHz. Its energy is flat from 450 to 210 MHz (−2.7% to −3.2%) while time grows +4.1% to +15.3%.
  - Part of each gain is the GPU running cooler at the lower clock (*Below-900 MHz sweep: caveats*).

- **Claim:** For L2-resident shapes (softmax and LayerNorm 128×32768, 16 MB) the energy minimum is at 2100 MHz for every variant (−13.4% to −27.1% vs default, at +8% to +20% time), and 900 MHz always costs more than 2100 MHz because time grows 93–183%.
  - Evidence 1 (LayerNorm L3 128×32768): default `results/NVIDIA_L40S/layernorm_clocks.csv:35` 4.017, `:42` 3.905, `:48` 3.879, `:51` 3.778, `:56` 3.87 (median **3.879 mJ**); 2100 MHz `results/NVIDIA_L40S/layernorm_clocks.csv:96` 2.829, `:98` 2.831, `:106` 2.855, `:114` 2.833, `:118` 2.781 (median **2.831 mJ**) (−27.0%); 900 MHz `results/NVIDIA_L40S/layernorm_clocks.csv:334` 3.37, `:339` 3.288, `:349` 3.253, `:354` 3.25, `:357` 3.241 (median **3.253 mJ**) (−16.1%). Time default `results/NVIDIA_L40S/layernorm_clocks.csv:35` 13.2, `:42` 13.2, `:48` 13.19, `:51` 13.18, `:56` 13.2 (median **13.2 µs**); 2100 MHz `results/NVIDIA_L40S/layernorm_clocks.csv:96` 15.47, `:98` 15.47, `:106` 15.47, `:114` 15.47, `:118` 15.47 (median **15.47 µs**) (+17.2%); 900 MHz `results/NVIDIA_L40S/layernorm_clocks.csv:334` 25.85, `:339` 25.85, `:349` 25.85, `:354` 25.85, `:357` 25.85 (median **25.85 µs**) (+95.8%).
  - Evidence 2 (softmax S8 128×32768): default `results/NVIDIA_L40S/softmax_clocks.csv:66` 2.933, `:76` 2.904, `:87` 2.895, `:97` 2.856, `:104` 2.922 (median **2.904 mJ**); 2100 MHz `results/NVIDIA_L40S/softmax_clocks.csv:168` 2.19, `:177` 2.166, `:189` 2.167, `:203` 2.088, `:205` 2.078 (median **2.166 mJ**) (−25.4%); 900 MHz `results/NVIDIA_L40S/softmax_clocks.csv:589` 2.713, `:607` 2.575, `:613` 2.564, `:627` 2.542, `:630` 2.581 (median **2.575 mJ**) (−11.3%).
  - Evidence 3: the command above, rows `128 32768`: every variant's minimum is the 2100 column (softmax −13.4 S0 … −27.1 S7; LayerNorm −16.2 L0 … −27.0 L3); the 900 MHz column is higher than the 2100 column for all 16 variants; time at 900 MHz +92.9% (softmax torch) to +182.8% (L0).

- **Claim:** For MoE routing the clock lever depends on expert count. At 8 experts (8388608×8, DRAM) a 900 MHz lock saves 20.0–29.8% for R1/R2/R4/R5/R6 at unchanged time (−0.3% to +2.4%); at 64 and 256 experts (DRAM) the group kernels R3–R6 save at most 1.6% at any lock and cost 14–21% more at 900 MHz (time +54% to +102%).
  - Evidence 1 (R5, 8 experts): default `results/NVIDIA_L40S/moe_clocks_e8.csv:3` 175.2, `:18` 174.6, `:31` 176.1, `:42` 173.6, `:53` 176.2 (median **175.2 mJ**); 900 MHz `results/NVIDIA_L40S/moe_clocks_e8.csv:562` 121.9, `:565` 122.9, `:582` 123.1, `:592` 124.7, `:597` 123.9 (median **123.1 mJ**) (−29.7% from these medians); time default `results/NVIDIA_L40S/moe_clocks_e8.csv:3` 502.5, `:18` 502.5, `:31` 502.6, `:42` 502.8, `:53` 502.5 (median **502.5 µs**), 900 MHz `results/NVIDIA_L40S/moe_clocks_e8.csv:562` 501.4, `:565` 501.2, `:582` 501.2, `:592` 501.2, `:597` 501.4 (median **501.2 µs**).
  - Evidence 2 (R5, 64 experts, 1048576×64): default `results/NVIDIA_L40S/moe_clocks.csv:3` 235.4, `:18` 235.5, `:31` 235.7, `:42` 235.6, `:53` 235.5 (median **235.5 mJ**); 1800 MHz `results/NVIDIA_L40S/moe_clocks.csv:230` 236.6, `:236` 232.4, `:249` 232.3, `:258` 232.2, `:271` 232.5 (median **232.4 mJ**) (−1.3%); 900 MHz `results/NVIDIA_L40S/moe_clocks.csv:562` 268.1, `:565` 269.8, `:582` 271.9, `:592` 273.2, `:597` 273.3 (median **271.9 mJ**) (+15.5%); time 900 MHz `results/NVIDIA_L40S/moe_clocks.csv:562` 1087, `:565` 1087, `:582` 1087, `:592` 1087, `:597` 1087 (median **1087 µs**) vs default 673.8 µs (+61.3%).
  - Evidence 3 (R6, 256 experts, 262144×256): default `results/NVIDIA_L40S/moe_clocks_e256.csv:11` 139.1, `:23` 136.7, `:29` 136.7, `:37` 139.1, `:51` 136.8 (median **136.8 mJ**); 900 MHz `results/NVIDIA_L40S/moe_clocks_e256.csv:552` 160.1, `:568` 166.9, `:576` 164.4, `:589` 164.9, `:603` 164.9 (median **164.9 mJ**) (+20.5%); time 900 MHz `results/NVIDIA_L40S/moe_clocks_e256.csv:552` 793, `:568` 793, `:576` 793, `:589` 793, `:603` 793 (median **793 µs**) vs default 392.8 µs (+101.9%).
  - Evidence 4 (all MoE sweeps): the clock command above with `moe_clocks`, `moe_clocks_e8`, `moe_clocks_e16`, `moe_clocks_e256`. 8388608×8 at 900: R1 −20.0, R2 −28.1, R4 −27.9, R5 −29.8, R6 −20.7 (R0 +5.6, R3 +27.5); 1048576×64: R3–R6 best lock −0.0 to −1.3 vs default, at 900 +14.0 to +17.5; 262144×256: R3–R6 best lock −0.5 to −1.6 (R5 and R6 cheapest at default), at 900 +14.4 to +20.5.
  - Why: at 64 experts R5 is instruction-heavy (143.7 thread-instructions/element vs 44.4 at 8 experts, `results/NVIDIA_L40S/profile_moe_main.csv:42` vs `:49`) and at default it runs power-capped at a mean SM clock of `results/NVIDIA_L40S/moe_dram.csv:120` 1435, `:126` 1454, `:142` 1453, `:151` 1458, `:161` 1454 (median **1454 MHz**), achieving `results/NVIDIA_L40S/moe_dram.csv:120` 492.9, `:126` 498.8, `:142` 498.7, `:151` 499.9, `:161` 498.3 (median **498.7 GB/s**) vs `results/NVIDIA_L40S/moe_dram.csv:3` 801.9, `:18` 801.8, `:31` 802.1, `:42` 802.1, `:53` 801.3 (median **801.9 GB/s**) at 8 experts (`achieved_gbps` column).

- **Claim:** At 8 experts (8388608×8), going below 900 MHz helps only the two group kernels, and only slightly: R4 saves 1.9% and R5 2.4%, both at 600 MHz (time +0.2% and −1.0%). R2 is flat (−0.6% at 750 MHz, repeats overlap), and R1 and R6 are cheapest at 900 MHz. All of this is measured in the below-900 MHz session against its own 900 MHz rows.
  - Evidence 1 (R5): 900 MHz `results/NVIDIA_L40S/moe_clocks_e8_low.csv:28`, `:34`, `:37`, `:43`, `:47` → median 129.283 mJ (repeats 127.329–131.923 mJ, a 3.6% spread); 600 MHz `:79`, `:84`, `:90`, `:95`, `:101` → median 126.118 mJ (123.648–126.463 mJ).
  - Evidence 2 (R6, fp16 I/O, the steepest rise):
    - 900 MHz: `results/NVIDIA_L40S/moe_clocks_e8_low.csv:29`, `:33`, `:41`, `:45`, `:51` → median 88.381 mJ, 309.9 µs, 758.0 GB/s.
    - 750 MHz: `results/NVIDIA_L40S/moe_clocks_e8_low.csv:55`, `:57`, `:65`, `:71`, `:76` → median 94.783 mJ (+7.2%), 365.9 µs (+18.1%), 642.0 GB/s.
  - Evidence 3 (R1): 900 MHz `results/NVIDIA_L40S/moe_clocks_e8_low.csv:30`, `:36`, `:39`, `:44`, `:50` → median 145.965 mJ; 750 MHz `:56`, `:59`, `:64`, `:69`, `:74` → median 148.336 mJ (+1.6%, time +5.2%).
  - What going lower costs: at 210 MHz energy is +57.1% (R5) to +110.6% (R6) above 900 MHz, and time +150.8% to +314.9% (command LC1).
  - Re-measured anchors: in this session 900 MHz saves 16.8–26.1% vs default for these five kernels. That is 2.7–3.7 points less than the 20.0–29.8% above (anchor drift, *Below-900 MHz sweep: caveats*).

- **Claim:** Locked clocks expose instruction savings that the power cap hides at default: at softmax 16384×4096, S7 (fast exp) uses 3.4% less energy than S3 at default but 7.3–8.0% less at every locked clock, at the same time per call.
  - Evidence 1: default S3 `results/NVIDIA_L40S/softmax_clocks.csv:6` 242.3, `:14` 242.2, `:33` 242.2, `:45` 242.4, `:50` 242.3 (median **242.3 mJ**) (all five rows flagged `SwPowerCap`, ~349.6 W) vs S7 `results/NVIDIA_L40S/softmax_clocks.csv:3` 234.2, `:18` 231.1, `:31` 237.5, `:42` 232.2, `:53` 234 (median **234 mJ**); 900 MHz S3 `results/NVIDIA_L40S/softmax_clocks.csv:540` 181.2, `:543` 182.3, `:559` 183.7, `:565` 184.1, `:582` 183.7 (median **183.7 mJ**) vs S7 `results/NVIDIA_L40S/softmax_clocks.csv:542` 167.9, `:545` 168.8, `:562` 169.1, `:572` 170.8, `:577` 170.5 (median **169.1 mJ**) (−7.9%).
  - Evidence 2: `python -c "import pandas as pd; d=pd.read_csv('results/NVIDIA_L40S/softmax_clocks.csv'); d=d[d.status=='ok']; d['lock']=d.sm_lock_mhz.fillna(0); m=d[d.M==16384].groupby(['lock','variant']).energy_per_call_j.median().unstack('variant'); print((100*(m['S7_fastmath/b256']/m['S3_block_shfl/b256']-1)).round(1).to_dict())"` → {0: −3.4, 900: −7.9, 1200: −8.0, 1500: −7.3, 1800: −8.0, 2100: −7.9}. Same for LayerNorm L3 vs L2 (swap file/variants): {0: −6.1, 900: −6.4, 1200: −5.4, 1500: −5.6, 1800: −5.0, 2100: −5.3}.
  - Why: S7 runs 52.5 vs S3 73.4 thread-instructions/element with equal DRAM traffic (0.994× vs 0.995× min) (`results/NVIDIA_L40S/profile_softmax_main.csv:60` vs `:28`).

### Attention: SM clock locks and the 350 W cap

- **Claim:** Locking the SM clock never saved meaningful energy for the compute-bound attention kernels (best case −2.5%, A9 at 1200 MHz in the own harness, within session-to-session spread): locks ≥ 1500 MHz are no-ops for the power-capped mma kernels (the cap already holds them near 1200 MHz), and lower locks cost energy (keb, D=128 causal S=4096, vs default: +10% for A10d at 1200 MHz, +3.5% for A9 and cuDNN, +1.5% for torch flash; own harness D=64 S=4096, 900 vs 2100 MHz: +27% for A5, +22% for A4, +9.7% for torch flash). The memory-bound unfused A2 is flat (−1.4% to +2.5%).
  - Evidence 1 (keb, D=128 causal, S=4096, B=4, medians, `experiments/final_results/l40s_keb/attn_clk_1_attn_clk.csv`): A10d default `:4` 1.3155, `:9` 1.3144, `:13` 1.3377 = 1.3155 J (time median 3796.3 µs); lock 2100 `:17` 1.3384, `:18` 1.3381, `:22` 1.3386 = 1.3384 J (flags sm_clock_off_lock, SwPowerCap; sm_mhz_mean ~1707); lock 1800 `:26` 1.3274, `:32` 1.3503, `:37` 1.3251 = 1.3274 J; lock 1500 `:41` 1.3941, `:44` 1.3664, `:48` 1.3644 = 1.3664 J (+3.9%, avg_power_w 320.7/314.3/313.9, no throttle reason); lock 1200 `:53` 1.4270, `:57` 1.4487, `:60` 1.4481 = 1.4481 J (+10.1%, derived; avg_power_w 263.9/268.0/267.9; time 5406.5/5405.7/5405.7 µs = +42% vs default). Torch flash default `:2` 1.3666, `:6` 1.3875, `:10` 1.3880 = 1.3875 J vs 1200 `:50` 1.4108, `:55` 1.4079, `:58` 1.4030 = 1.4079 J (+1.5%); cuDNN default `:5` 1.2592, `:8` 1.2591, `:11` 1.2585 = 1.2591 J vs 1200 `:52` 1.3028, `:54` 1.3081, `:61` 1.3024 = 1.3028 J (+3.5%); A9 default `:3` 1.5557, `:7` 1.5805, `:12` 1.5807 = 1.5805 J vs 1200 `:51` 1.6258, `:56` 1.6353, `:59` 1.6610 = 1.6353 J (+3.5%).
  - Evidence 2 (own harness, D=64 S=4096 full, `experiments/attention/results/day2/results_clocks.csv`; locks from `experiments/attention/results/day2/clocks.log:1` 2100, `:78` 1800, `:155` 1500, `:232` 1200, `:309` 900 MHz; rows 2–15, 16–29, 30–43, 44–57, 58–71 respectively): A5 `experiments/attention/results/day2/results_clocks.csv:11` 2577.2 (295.764 W, throttle 0) → `:25` 2756.29 → `:39` 2778.52 → `:53` 3042.17 → `:67` 3281.66 mJ (+27.3% at 900 vs 2100, derived); A4 `:10` 6292.52 → `:24` 6444.63 → `:38` 6615.62 → `:52` 7122.63 → `:66` 7680.02 (+22.1%); A2 `:9` 14503.2 → `:23` 14313.5 → `:37` 14301.4 → `:51` 14812.5 → `:65` 14865.9 (range −1.4% to +2.5%); A9 `:15` 1537.08 (sm_mhz 1185, throttle 4 — the 2100 lock is overridden by the cap) → `:29` 1535.33 → `:43` 1548.63 → `:57` 1498.26 (−2.5%) → `:71` 1566.91 (+1.9%); A6 `:12` 1700.13 → `:68` 1760.7 at 900 (+3.6%). Torch flash `experiments/attention/results/day2/results_clocks_torch.csv:4` 1208.76 → `:8` 1218.39 → `:12` 1235.29 → `:16` 1260.98 → `:20` 1326.35 mJ (+9.7%).
  - Evidence 3 (why: the mma kernels are cap-bound, not clock-bound): own day 2 `experiments/attention/results/day2/results_clocks.csv:15` A9 at the 2100 lock runs at sm_mhz 1185 with throttle_mask 4; keb flags every 2100/1800 MHz row with sm_clock_off_lock and SwPowerCap (e.g. `experiments/final_results/l40s_keb/attn_clk_1_attn_clk.csv:17`, `:26`). Only at 1500 MHz and below does A10d leave the cap (`:41` reason_frac {}), and from there energy rises as power falls less than time grows.

### Decode: SM clock lock (decode)

- **Claim:** For the DRAM-bound fp16 decode kernel, energy falls steadily as the SM clock is lowered from default to 900 MHz, the lowest clock in this sweep. A later sweep below 900 MHz (next claim) puts D4's minimum at 900 MHz itself.
  - keb D4, L=16k: 448.2 mJ at default → 353.8 (2100 MHz, −21.1%, +0.1% time) → 328.9 (1200, −26.6%, +1.3%) → 324.5 mJ (900, −27.6%, +4.8%).
  - Most of the saving comes just from leaving the power-capped default (~2.5 GHz at 349 W) for any lock: bandwidth is unchanged.
  - Evidence 1 (keb medians, `experiments/final_results/l40s_keb/decode_clk.log`):

    | Clock | Line | Time (µs) | Energy (mJ) | Power (W) | GB/s |
    |---|---|---|---|---|---|
    | default | `experiments/final_results/l40s_keb/decode_clk.log:212` | 1283.7 | 448.195 | 349.1 | 836.4 (SwPowerCap) |
    | 2100 MHz | `experiments/final_results/l40s_keb/decode_clk.log:282` | 1285.4 | 353.786 | 275.2 | 835.3 |
    | 1800 MHz | `experiments/final_results/l40s_keb/decode_clk.log:268` | 1289.1 | 350.484 | — | — |
    | 1500 MHz | `experiments/final_results/l40s_keb/decode_clk.log:255` | 1293.5 | 339.304 | — | — |
    | 1200 MHz | `experiments/final_results/l40s_keb/decode_clk.log:240` | 1300.9 | 328.910 | — | — |
    | 900 MHz | `experiments/final_results/l40s_keb/decode_clk.log:227` | 1345.7 | 324.498 | 241.1 | 797.9 |

    Per-repeat values (3 per clock, 162 rows) can be recomputed from the repo root with:
    `python -c "import pandas as p; d=p.read_csv('experiments/final_results/l40s_keb/decode_clk_1_decode_clk.csv'); d['lock']=d.sm_lock_mhz.fillna(0).astype(int); g=d.groupby(['variant','lock']).agg(E_mJ=('energy_per_call_j',lambda x: x.median()*1e3), T_us=('time_per_call_s',lambda x: x.median()*1e6)); print(g.round(1).to_string())"`
    It reproduces every log value above. D4 rows are `experiments/final_results/l40s_keb/decode_clk_1_decode_clk.csv:8`, `:15`, `:27` (default), `:34`, `:39`, `:52` (2100) and `:140`, `:150`, `:155` (900).
    torch SDPA and D6 behave the same way: 900 MHz gives −28.8% / +2.6% (torch: `experiments/final_results/l40s_keb/decode_clk.log:226` vs `:211`) and −28.2% / +1.9% (D6: `:225` vs `:213`).
  - Evidence 2 (why, Nsight): D4 is still DRAM-saturated at ~1065 MHz, with SM issue slots mostly idle.
    - Own Nov ncu: DRAM Throughput 95.24% (`experiments/final_results/l40s_final/ncu_full/decode_D4_sms0_details.csv:6`), Issue Slots Busy 32.61% (`:19`), SM Frequency 1,064,973,955 Hz (`:3`).
    - keb ncu at ~2518 MHz: `pct_peak_dram_bw` 96.8, `issue_active_pct` 14.2 (`experiments/final_results/l40s_keb/ncu/profile_decode.csv:6`).
  - Evidence 3 (own harness agrees in direction): `experiments/final_results/l40s_final/decode_clk/results_decode_clk.csv` D4 native gives 335.722 mJ at 2100 (`:2`), 330.091 (`:10`), 323.797 (`:18`), 318.605 (`:26`), and 312.537 mJ at 900 (`:34`). Time is 1286.7 → 1345.48 µs. 2100→900 is −6.9% energy and +4.6% time; keb gives −8.3% and +4.7% for the same step.
    - Own Oct also agrees. D4 L=16k default rows are `experiments/energy_knobs_decode/results/results_decode.csv:16` 434.76, `:87` 434.023, `:38` 433.418, `:109` 434.664 (median 434.34). At 1500 MHz: `:50` 332.167, `:51` 326.866, `:121` 326.341, `:122` 323.92 (median 326.60, −24.8%, +0.8% time). At 900 MHz: `:63` 321.222, `:64` 317.789, `:134` 319.455, `:135` 321.82 (median 320.34, −26.2%, +6.2% time).
  - Re-measured anchors (below-900 MHz session):
    - D4: 900 MHz saves 24.0% vs default (default `results/NVIDIA_L40S/decode_clocks_low.csv:2`, `:7`, `:10` → median 448.538 mJ; 900 MHz `:13`, `:14`, `:17` → median 340.898 mJ). That is 3.6 points less than the 27.6% above.
    - D6 and SDPA: −24.8% and −25.0%, 3.4 and 3.8 points less.
    - The 900 MHz rows ran 9–10 °C hotter in that session (anchor drift, *Below-900 MHz sweep: caveats*).
- **Claim:** Below 900 MHz (re-measured at B=16, L=16k, GQA, keb harness, against the same session's 900 MHz rows), the fp16 decode minimum stays at 900 MHz for D4.
  - D6 (two loads in flight) is flat down to 750 MHz.
  - PyTorch SDPA, which keeps its bandwidth down to 600 MHz, saves 4.1% there.
  - Evidence 1 (D4):
    - 900 MHz: 340.898 mJ, 1345.2 µs, 798.2 GB/s (rows above).
    - 750 MHz: `results/NVIDIA_L40S/decode_clocks_low.csv:22`, `:23`, `:28` → median 358.536 mJ (+5.2%), 1484.2 µs (+10.3%), 723.5 GB/s.
    - 210 MHz: `results/NVIDIA_L40S/decode_clocks_low.csv:57`, `:61`, `:63` → median 655.458 mJ (+92.3%), 4732.9 µs (+251.8%), 226.9 GB/s.
  - Evidence 2 (D6, flat):
    - 900 MHz: `results/NVIDIA_L40S/decode_clocks_low.csv:11`, `:15`, `:19` → median 337.952 mJ, 819.6 GB/s.
    - 750 MHz: `results/NVIDIA_L40S/decode_clocks_low.csv:20`, `:25`, `:26` → median 337.383 mJ (−0.2%), 1337.7 µs (+2.1%), 802.7 GB/s. The repeats overlap: 337.181–337.664 mJ against 337.660–338.105 mJ at 900 MHz.
  - Evidence 3 (torch SDPA, real gain):
    - 900 MHz: `results/NVIDIA_L40S/decode_clocks_low.csv:12`, `:16`, `:18` → median 330.508 mJ, 816.0 GB/s.
    - 600 MHz: `results/NVIDIA_L40S/decode_clocks_low.csv:30`, `:34`, `:37` → median 316.978 mJ (−4.1%), 1303.9 µs (−0.9%), 823.5 GB/s.
    - 450 MHz: `results/NVIDIA_L40S/decode_clocks_low.csv:38`, `:43`, `:44` → median 335.994 mJ (+1.7%), 1545.5 µs (+17.5%), 694.7 GB/s.
  - What going lower costs: at 210 MHz energy is +42.3% (SDPA) to +92.3% (D4) above 900 MHz, and time +151.0% to +251.8% (command LC1 in *Row ops: SM clock locks*).
  - Why: this fits the profile counts above. SDPA issues 3.5× fewer warp instructions than D4 (`experiments/final_results/l40s_keb/ncu/profile_decode.csv:14` 74.6 M vs `:6` 258.9 M), and D6 keeps two loads in flight per lane. Both hold DRAM bandwidth at lower SM clocks than D4, whose bandwidth already falls from 798 to 724 GB/s at 750 MHz.
- **Claim:** The clock-lock saving needs a kernel that already saturates DRAM. The fp8 kernels and the non-GQA D2 lose bandwidth at low clocks, so their energy minimum is at a high clock:
  - D5 is best at 2100 MHz (−7.4%); at 900 MHz it uses +11.7% energy and +82% time.
  - D7 is best at 1800 MHz (−6.2%).
  - D2 (own Oct) at 900 MHz: +4.5% energy, +51% time.
  - Evidence 1 (keb D5, `experiments/final_results/l40s_keb/decode_clk.log`): default `:210` 675.9 µs / 236.896 mJ; 2100 `:280` 694.3 / 219.416; 900 `:224` 1229.7 / 264.721.
  - Evidence 2 (keb D7): default `experiments/final_results/l40s_keb/decode_clk.log:209` 655.0 / 228.414; 1800 `:265` 663.7 / 214.168; 1500 `:251` 708.7 / 214.374; 2100 `:279` 666.3 / 217.702; 1200 `:237` 830.2 / 226.081; 900 `:223` 1068.7 / 247.607.
    - Own Nov agrees: D5 is lowest at 2100 (`experiments/final_results/l40s_final/decode_clk/results_decode_clk.csv:4` 217.48 mJ) and highest at 900 (`:36` 264.04 mJ). D7 is lowest at 1800 (`:16` 213.057).
  - Evidence 3 (why; own Nov ncu at ~1065 MHz, `experiments/final_results/l40s_final/ncu_full/decode_D5_sms0_details.csv`):
    - DRAM Throughput only 58.47% (`experiments/final_results/l40s_final/ncu_full/decode_D5_sms0_details.csv:6`) vs D4's 95.24%.
    - No Eligible 57.36% (`experiments/final_results/l40s_final/ncu_full/decode_D5_sms0_details.csv:42`), Active Warps Per Scheduler 2.69 (`:43`), Issue Slots Busy 41.23% (`:19`).
    - Each fp8 load brings half the bytes, at the same occupancy and with 2× instructions per DRAM sector (keb `experiments/final_results/l40s_keb/ncu/profile_decode.csv:8` 15.80 vs `:6` 7.68). The kernel therefore runs out of bytes in flight or issue slots before DRAM saturates.
  - Evidence 4 (D2, own Oct L=16k, `experiments/energy_knobs_decode/results/results_decode.csv`): default `:14` 470.394 mJ / 1333.93 µs and `:85` 463.622 mJ; 1500 `:49` 441.902 / 1494.05 and `:120` 445.321 / 1489.99; 900 `:62` 484.292 / 2020.63 and `:133` 491.387 / 2019.62. Bandwidth falls 805 → 532 GB/s.

### Transformer layer: One SM clock for the whole layer (clock lock)

- **Claim:** Locking the SM clock to 1200-1800 MHz cuts decode-layer energy by 17-25% for 1-4% more time (decode runs below the power cap at 2520 MHz, and its memory-bound attention barely slows down); for the prefill layer a clock lock gives no reliable saving because the 350 W cap already holds the GEMMs near 1150 MHz (keb: within +/-1%; own harness: -2% to -4%).
  - Evidence 1 (keb decode, same session): `experiments/final_results/l40s_keb/layer_clk_1_layer_clk.csv` D6 default median of `:4` 0.471445, `:5` 0.473816, `:8` 0.481508 = 0.473816 J (1730.1 µs); 1800 MHz median of `:11` 0.391426, `:15` 0.392167, `:19` 0.393277 = 0.392167 J (-17.2%, time 1752.4 µs +1.3%); 1500 MHz median of `:20` 0.387088, `:25` 0.387824, `:26` 0.395196 = 0.387824 J (-18.1%, +2.4%); 1200 MHz median of `:29` 0.383571, `:32` 0.383448, `:36` 0.390989 = 0.383571 J (-19.0%, 1802.9 µs +4.2%). D4: default 0.485482 J (`:2` 0.471449, `:7` 0.485482, `:10` 0.501006) vs 1200 MHz 0.389323 J (`:31` 0.389323, `:33` 0.389314, `:35` 0.389444) = -19.8%. Medians also in `experiments/final_results/l40s_keb/layer_clk.log:72`, `:80`, `:88`, `:96`.
  - Evidence 2 (own harness decode, one session, 6 clocks): `experiments/transformer_layer/results/results_block.csv:9` default 487.519 mJ, 1731.3 µs; `:23` 2100 MHz 382.634 mJ (-21.5%, 1743.34 µs +0.7%); `:37` 1800 MHz 376.372 (-22.8%, +1.4%); `:51` 1500 MHz 369.895 (-24.1%, +2.4%); `:65` 1200 MHz 363.608 (-25.4%, 1803.12 µs +4.1%); `:79` 900 MHz 363.594 (-25.4%, +7.1%).
  - Evidence 3 (why decode: the attention kernel keeps its time): `experiments/transformer_layer/results/results_block_kernels.csv:104` attention_D4 default 1274.34 µs, 349.42 mJ, 274.2 W at 2520 MHz vs `:716` at 1200 MHz 1278.35 µs, 261.042 mJ, 204.2 W (-25.3% energy, +0.3% time). Decode layer at default is not power-capped: `experiments/final_results/l40s_final/layer_fused/results_layer_best_d6.csv:8` 295.636 W, 2520 MHz, throttle_mask 0.
  - Evidence 4 (prefill, keb, same session): `experiments/final_results/l40s_keb/layer_clk_2_layer_clk.csv` default median of `:2` 6.81987, `:3` 6.93178, `:4` 7.03552 = 6.93178 J; 1800 MHz median of `:5` 6.88821, `:6` 6.89791, `:7` 7.02076 = 6.89791 J (-0.5%); 1500 MHz median of `:8` 6.99755, `:9` 6.99537, `:10` 6.99202 = 6.99537 J (+0.9%); 1200 MHz median of `:11` 7.11115, `:12` 6.96940, `:13` 6.97187 = 6.97187 J (+0.6%). All locked rows show sm_mhz_mean 1134-1148 MHz and the flag `sm_clock_off_lock` (the cap keeps the clock below the lock).
  - Evidence 5 (prefill, own harness): `experiments/transformer_layer/results/results_block.csv:2` default 6987.84 mJ, 19889 µs vs `:44` 1500 MHz 6817.53 mJ (-2.4%) and `:58` 1200 MHz 6691.67 mJ, 19380 µs (-4.2%, -2.6% time); `:72` 900 MHz 6957.06 mJ but 24757.9 µs (+24.5% time). Direction disagrees with keb (see Caveats).

- **Claim:** Below 900 MHz the decode layer's minimum is at 900 MHz, but energy is flat from 1200 to 750 MHz, within 0.9% of 900 MHz. This was re-measured on the decode layer (16 sequences × KV 4096, keb harness) in one session with default, 1200 and 900 MHz anchors.
  - Going lower costs energy: 600 MHz is +2.8% to +3.3% for +10.0% to +10.5% time, and 210 MHz is +46.4% to +59.3% for +106.5% to +130.8%.
  - In this session 900 MHz saves 24.1% (D4) and 23.9% (D6) against default clocks, for 7.2–7.3% more time.
  - Evidence 1 (D4):
    - default: `results/NVIDIA_L40S/layer_decode_clocks_low.csv:2`, `:4`, `:7` → median 514.591 mJ, 1731.3 µs;
    - 1200 MHz: `results/NVIDIA_L40S/layer_decode_clocks_low.csv:9`, `:10`, `:12` → median 394.254 mJ (+0.9% vs 900 MHz), 1804.5 µs;
    - 900 MHz: `results/NVIDIA_L40S/layer_decode_clocks_low.csv:15`, `:16`, `:19` → median 390.637 mJ, 1857.2 µs;
    - 750 MHz: `results/NVIDIA_L40S/layer_decode_clocks_low.csv:21`, `:22`, `:24` → median 391.510 mJ (+0.2%), 1917.8 µs (+3.3%);
    - 600 MHz: `results/NVIDIA_L40S/layer_decode_clocks_low.csv:27`, `:29`, `:30` → median 403.384 mJ (+3.3%), 2052.7 µs (+10.5%);
    - 210 MHz: `results/NVIDIA_L40S/layer_decode_clocks_low.csv:44`, `:47`, `:49` → median 622.419 mJ (+59.3%), 4286.6 µs (+130.8%).
  - Evidence 2 (D6):
    - default: `results/NVIDIA_L40S/layer_decode_clocks_low.csv:3`, `:5`, `:6` → median 506.697 mJ;
    - 1200 MHz: `results/NVIDIA_L40S/layer_decode_clocks_low.csv:8`, `:11`, `:13` → median 388.460 mJ (+0.7%);
    - 900 MHz: `results/NVIDIA_L40S/layer_decode_clocks_low.csv:14`, `:17`, `:18` → median 385.838 mJ (repeats 385.121–392.239 mJ);
    - 750 MHz: `results/NVIDIA_L40S/layer_decode_clocks_low.csv:20`, `:23`, `:25` → median 385.984 mJ (+0.0%);
    - 600 MHz: `results/NVIDIA_L40S/layer_decode_clocks_low.csv:26`, `:28`, `:31` → median 396.746 mJ (+2.8%);
    - 210 MHz: `results/NVIDIA_L40S/layer_decode_clocks_low.csv:45`, `:46`, `:48` → median 564.974 mJ (+46.4%).
  - **One flat bottom from 1200 to 750 MHz.** The 1200-vs-900 MHz difference (+0.7% to +0.9%) is inside the D6 900 MHz repeat spread (1.8%). D4 power falls from 297.2 W at default to 218.5 W at 1200 MHz and 210.3 W at 900 MHz, but below 750 MHz time grows faster than power falls.
  - **The `launch_bound` flags** on the 600–1200 MHz rows are a probe artefact and do not affect energy or time (*Below-900 MHz sweep: caveats*).
  - **Default rows drifted up.** This session's default rows are 6.0% (D4) and 6.9% (D6) above the earlier keb sweep's.
    - Earlier D4 default: `experiments/final_results/l40s_keb/layer_clk_1_layer_clk.csv:2`, `:7`, `:10` → median 0.485482 J. Earlier D6 default: `:4`, `:5`, `:8` → median 0.473816 J.
    - The decode layer runs below the power cap at default, so its energy moves with temperature (*Temperature and heat soak*).
    - So this session's 1200 MHz saving vs default is 23.4% (D4: 394.254 vs 514.591 mJ), larger than the earlier sweep's 19.8%.

### Transformer layer: Per-kernel clock vs one clock for the layer (composed from per-kernel measurements, not run as a layer)

- **Claim:** Choosing the best clock per kernel instead of one clock for the whole layer adds little: summed over per-kernel measurements, it beats the best single clock by 0.4% for prefill and by 3.5% for decode at a matched <=2% time budget; no in-layer per-kernel clock switching was measured.
  - Evidence 1: from `experiments/transformer_layer/results/results_block_kernels.csv` (native rows, 6 clocks), sums of per-kernel energy/time: prefill default 7150.6 mJ / 20921.5 µs, single 1200 MHz 6467.1 mJ / 20006.9 µs, per-kernel best (each kernel <=1.02x its default time) 6440.1 mJ / 19502.9 µs (-0.4% vs single 1200); decode default 475.5 mJ / 1707.1 µs, single 1800 MHz 370.3 mJ / 1729.3 µs, per-kernel best 357.4 mJ / 1720.8 µs (-3.5% vs single 1800; single 1200 gives 359.3 mJ but 1777.2 µs). Command (run, output matches):
    `python -c "import pandas as pd;d=pd.read_csv('experiments/transformer_layer/results/results_block_kernels.csv');d=d[d.mech=='native'];[print(ph,d[d.phase==ph].groupby('lock_mhz')[['energy_mJ','time_us']].sum().round(1).to_dict(),(lambda x:(lambda y:(round(y.loc[y.groupby('step').energy_mJ.idxmin()].energy_mJ.sum(),1),round(y.loc[y.groupby('step').energy_mJ.idxmin()].time_us.sum(),1)))(x[x.time_us<=1.02*x.step.map(x[x.lock_mhz==0].set_index('step').time_us)]))(d[d.phase==ph])) for ph in ['prefill','decode']]"`
  - Evidence 2 (per-kernel sums overstate whole-layer clock savings): sum-of-kernels says single 1200 MHz saves 9.6% on prefill (7150.6 -> 6467.1 mJ, command above) but the whole layer measured at 1200 MHz saves 4.2% (`experiments/transformer_layer/results/results_block.csv:2` 6987.84 -> `:58` 6691.67 mJ). Row-op kernels measured alone run at ~2500 MHz (e.g. `experiments/transformer_layer/results/results_block_kernels.csv:72` add_out 2496 MHz), which a lock cuts, but inside the running layer that saving is mostly not seen.

### Conv: SM clock (locked-clock sweep 2100 / 1800 / 1500 / 1200 / 900 MHz)

- **Claim:** For compute-bound whole calls, total energy is lowest at the highest locked clock (2100 or 1800 MHz) and rises 5-26% at 900 MHz while time rises 1.28-2.32x; *net* energy (minus that lock's idle) is instead lowest at 900-1200 MHz for C1, C3, C4, so the "best clock" depends on which metric is reported. Memory-bound Winograd transform kernels take the same time at every clock and use 7-9% less total energy at 900 MHz (56x56).
  - Lock order and idle per lock: `experiments/conv/run_all.log:1206`, `:1279`, `:1352`, `:1425`, `:1498` (2100, 1800, 1500, 1200, 900 MHz); idle `:1209` 70.2214 W, `:1282` 73.8336 W, `:1355` 73.1140 W, `:1428` 71.7494 W, `:1501` 69.9786 W. So `experiments/conv/results_clocks.csv` rows 2-21 = 2100, 22-41 = 1800, 42-61 = 1500, 62-81 = 1200, 82-101 = 900; `experiments/conv/results_clocks_torch.csv` rows 2-3, 4-5, 6-7, 8-9, 10-11 in the same order.
  - Evidence 1 (compute-bound): C3 56x56 total / net (`experiments/conv/results_clocks.csv`): `:6` 263.229 us, 88.4033 / 69.9189 mJ (sm_mhz 2060, throttle 4); `:26` 93.5842 / 72.5235; `:46` 96.9195 / 72.5879; `:66` 96.84 / 67.5863; `:86` 541.485 us, 101.936 / 64.0441 mJ -> total +15% and net -8% from 2100 to 900 MHz, time 2.06x. C1 56x56: `:2` 540.364 us, 153.325 / 115.38 mJ; `:82` 1254.03 us, 193.247 / 105.492 mJ -> total +26%, net -9%, time 2.32x. C4 whole call 56x56: `:7` 153.157 mJ vs `:87` 160.585 mJ (+5%), time 531.434 vs 679.931 us (1.28x).
  - Evidence 2 (memory-bound transforms, 56x56): C4 input_tf `experiments/conv/results_clocks.csv:9` 168.993 us, 41.5403 mJ; `:29` 169.712 us, 42.7849; `:49` 170.854 us, 40.7584; `:69` 171.21 us, 39.5747; `:89` 171.857 us, 38.7021 mJ (-6.8% vs 2100). output_tf `:11` 156.539 us, 36.5145 mJ ... `:91` 157.662 us, 33.2642 mJ (-8.9%).
  - Evidence 3 (cuDNN K0 is nearly clock-insensitive in total energy): 56x56 `experiments/conv/results_clocks_torch.csv:2` 67.0211, `:4` 66.9722, `:6` 67.5543, `:8` 67.7272, `:10` 70.3701 mJ (range 5%) while time goes 193.453 -> 279.752 us.
  - When it doesn't hold cleanly: at the 2100 and 1800 MHz locks several rows still hit the 350 W cap (`throttle_mask` 4) and ran below the lock (e.g. C2 56x56 `experiments/conv/results_clocks.csv:3` sm_mhz 1630; K0 `experiments/conv/results_clocks_torch.csv:2` sm_mhz 1615), so those points are cap-limited, not clock-limited.

### MoE model: Serving clock lock: measured vs the energy model's prediction

- **Claim (measured):** In eager Hugging Face serving of both real MoE models, one 1800 MHz lock is the cheapest single setting in 5 of 6 (model, mix) cases, and 900 MHz does not pay off.
  - Over the whole request batch, 900 MHz changes energy by −4.5% to +6.3% for +42.9% to +68.0% latency.
  - In the decode phase alone it changes energy by −3.3% to +6.5% for +59% to +70% time.
  - This is the opposite of the synthetic Llama-sized decode layer, where 900 MHz cut decode energy by 24.7% for +7.0% time.
  - Evidence 1 (command PS4, measured columns; batch = prefill + G−1 decode steps from `experiments/moe_model/results/predict_serve.csv:2-61`): `python -c "import pandas as pd;d=pd.read_csv('experiments/moe_model/results/predict_serve.csv');G={'prompt':16,'chat':128,'gen':512};T=lambda g,x,c:g[g.phase=='prefill'].set_index('setting')[c]+(G[x]-1)*g[g.phase=='decode'].set_index('setting')[c];[print(m[:7],x,c,(lambda t:(100*(t/t['default']-1)).round(1).to_dict())(T(g,x,c))) for (m,x),g in d.groupby(['model','mix'],sort=False) for c in ['energy_meas_j','energy_pred_j','energy_pred_gpu_only_j','time_meas_s','time_pred_s','time_pred_gpu_only_s']]"`. The measured columns match the serving logs' own summaries (*Batch size, request mix and serving*).
  - Evidence 2 (decode phase only, medians of 3 rounds, command S1): `python -c "import pandas as pd,glob;[print(f.split('serve_')[1][:20], pd.read_csv(f).query('phase==\"decode\" and setting in [\"default\",\"900\",\"1800\"]').groupby(['mix','setting'])[['energy_j','time_s','avg_power_w']].median().round(3).to_string()) for f in sorted(glob.glob('experiments/moe_model/results/serve_*.csv'))]"`

    | Model, mix | Default | 900 MHz | Energy | Time |
    |---|---|---|---:|---:|
    | Granite chat | 447.429 J, 2.463 s, 182.2 W | 476.491 J, 4.177 s, 114.1 W | +6.5% | +69.6% |
    | Granite gen | 1696.440 J, 9.888 s | 1740.073 J, 16.142 s | +2.6% | +63.3% |
    | OLMoE chat | 1092.667 J, 4.291 s | 1057.096 J, 6.823 s | −3.3% | +59.0% |
    | OLMoE gen | 3901.036 J, 15.774 s | 3920.191 J, 26.208 s | +0.5% | +66.1% |

    - At 1800 MHz decode costs less: Granite chat 378.437 J (−15.4%), OLMoE chat 923.648 J (−15.5%).
    - Raw rows, Granite chat decode: default `experiments/moe_model/results/serve_granite-3.0-1b-a400m-base_20261129-155633.csv:25`, `:59`, `:117`; 900 MHz `:15`, `:57`, `:115`. The OLMoE file has the same line numbers.
  - Evidence 3 (the synthetic layer, for contrast): 900 MHz decode measured −24.7% energy and +7.0% time (`results/NVIDIA_L40S/energy_model.csv:1228-1237` vs `:1123-1132`, command LY1 in *Energy model accuracy*).
  - Why (measured): a real decode step slows 1.42–1.70× at 900 MHz (command PS2 in *Energy model accuracy*), against +7.0% for the synthetic layer, so the lower power does not pay for the longer time.
- **Claim:** The energy model, predicting from profiles alone, agrees only partly.
  - It agrees that a lock beats default clocks and that 900 MHz is never the cheapest: in every mix its 900 MHz prediction is 0.2–2.8 points above its own pick.
  - It does not single out 1800 MHz: it predicts batch energy within 0.5–1.5 points across 1200, 1500 and 1800 MHz in every mix. Measured, those three settings differ by 0.9–11.5 points, and 1800 MHz wins in 5 of 6.
  - It predicts 900 MHz saves 10.0–24.0% of batch energy for +16.2% to +26.3% latency. Measured, 900 MHz changes energy by −4.5% to +6.3% for +42.9% to +68.0% latency.
  - Its latency cost of an 1800 MHz lock is +1.0% to +3.4% (PREDICTED), against a measured +6.8% to +15.9%.
  - Evidence (command PS4), batch energy change vs default clocks with latency change in brackets:

    | Model, mix | 1800, measured | 1800, PREDICTED | 900, measured | 900, PREDICTED |
    |---|---|---|---|---|
    | Granite, prompt | −16.1% (+7.0%) | −14.9% (+1.0%) | +0.6% (+45.3%) | −12.7% (+24.7%) |
    | Granite, chat | −13.2% (+11.9%) | −22.6% (+2.1%) | +6.3% (+68.0%) | −20.8% (+24.4%) |
    | Granite, gen | −16.1% (+8.3%) | −25.2% (+1.8%) | +2.6% (+63.3%) | −24.0% (+22.1%) |
    | OLMoE, prompt | −8.5% (+6.8%) | −12.4% (+1.4%) | −4.5% (+42.9%) | −10.0% (+26.3%) |
    | OLMoE, chat | −14.9% (+13.5%) | −17.9% (+2.9%) | −2.8% (+58.0%) | −18.0% (+18.9%) |
    | OLMoE, gen | −14.0% (+15.9%) | −19.5% (+3.4%) | +0.6% (+66.2%) | −20.6% (+16.2%) |

  - Spread across 1200 / 1500 / 1800 MHz (command PS4):
    - PREDICTED: Granite prompt −14.9 / −15.4 / −14.9, chat −23.3 / −23.6 / −22.6, gen −26.7 / −26.7 / −25.2; OLMoE prompt −11.8 / −12.6 / −12.4, chat −18.9 / −18.6 / −17.9, gen −20.8 / −20.3 / −19.5.
    - Measured: Granite prompt −9.4 / −7.2 / −16.1, chat −1.7 / −7.8 / −13.2, gen −6.7 / −12.6 / −16.1; OLMoE prompt −9.4 / −8.5 / −8.5, chat −9.4 / −12.5 / −14.9, gen −7.8 / −11.3 / −14.0.
  - Why: the missed decode slowdown (*Energy model accuracy → End-to-end serving test*) makes low clocks look almost as fast as high ones, so the prediction flattens the energy curve below 1800 MHz.
  - Contrast: on the synthetic transformer layer the same model picked 900 MHz for decode, which was right there. On these models it never picks 900 MHz, but it still lands at 1200–1500 MHz instead of 1800.

### Memory clock

- **Claim:** The memory clock is not a knob on this L40S, so no memory-clock setting was tested. The GPU supports only two memory clocks:
  - 9001 MHz, with every SM clock from 2520 MHz down to 210 MHz;
  - 405 MHz, only with SM clocks of 405 MHz and below.
  - Evidence 1: `results/NVIDIA_L40S/supported_clocks.txt:13` "Memory : 9001 MHz" is followed by SM ("Graphics") clocks from 2520 MHz (`:14`) to 210 MHz (`:168`). `results/NVIDIA_L40S/supported_clocks.txt:169` "Memory : 405 MHz" is followed only by SM clocks from 405 MHz (`:170`) to 210 MHz (`:183`).
  - Evidence 2: every row of the below-900 MHz sweep ran at 9001 MHz (`mem_mhz_min` = `mem_mhz_max` = 9001 in all 741 rows, command LC0 above).

## 8. Clock switching cost

Switching the clock between prefill and decode inside real serving costs about 0.1 s per request; see *Batch size, request mix and serving*, Evidence 3 of the serving claim.

### Decode: Clock-switching cost

- **Claim:** Changing the locked SM clock through `nvidia-smi` takes 50–85 ms per switch (median 76 ms for 2100↔1200 MHz, 70 ms for 1500↔900 MHz). That is about 60 decode calls at L=16k, which is too slow to switch per kernel but fine per phase. The hardware frequency step itself completes within one trace sample (≈0.5 ms; at most 1.03 ms). The delay is the software path, which starts the step 39–72 ms after the switch is issued. Only time was measured, not energy.
  - Evidence 1: `experiments/final_results/l40s_final/clk_switch/clk_switch.csv:2-13` gives 12 events, `call_us` 53588.2–82740.6 (median 76167.1) and `settle_us` 39649.1–64905.0 (median 61142.6). Same values in `experiments/final_results/l40s_final/clk_switch.log:4-15`. `experiments/final_results/l40s_final/clk_switch/clk_switch_small.csv:2-9` gives 8 events, `call_us` 49824.2–85289.3 (median 69549.3) and `settle_us` 40113.0–71740.2 (median 51454.2). Medians:
    `python -c "import csv,statistics as s; r=list(csv.DictReader(open('experiments/final_results/l40s_final/clk_switch/clk_switch.csv'))); print(s.median(float(x['call_us']) for x in r), s.median(float(x['settle_us']) for x in r))"`
    (swap in `experiments/final_results/l40s_final/clk_switch/clk_switch_small.csv` for the second set.)
  - Evidence 2 (trace, 12 events): the step takes 0.43–1.03 ms and starts 38.9–64.1 ms after the event marker.
    ```
    python -c "
    import csv
    r=[(float(a['t_ms']),float(a['sm_mhz']),int(a['event'])) for a in csv.DictReader(open('experiments/final_results/l40s_final/clk_switch/clk_trace.csv'))]
    for e in range(1,13):
      s=[x for x in r if x[2]==e]; o=s[0][1]; n=1200 if o>1650 else 2100
      lo=max(t for t,m,_ in s if abs(m-o)<.02*o); hi=min(t for t,m,_ in s if abs(m-n)<.02*n)
      print(e, 'step starts %.1f ms after event, takes %.2f ms' % (lo-s[0][0], hi-lo))"
    ```
    The median trace spacing is 0.497 ms for `experiments/final_results/l40s_final/clk_switch/clk_trace.csv` and 0.236 ms for `experiments/final_results/l40s_final/clk_switch/clk_trace_small.csv`, which bounds the step resolution. The Oct run found the same order of magnitude: `experiments/energy_knobs_decode/results/knobs.log:128` "avg per switch: 46 ms".

## 9. Power limits and the power cap

### Decode: Power limit vs clock lock (row ops and prefill attention; own Oct "knobs" run)

- **Claim:** For a memory-bound row op (softmax, fp16 16384×4096), a 900 MHz clock lock saves 19.5% energy for +1.2% time. Power limits save less and cost more time: 250 W gives −5.6% at +0% time, 200 W gives −14.1% at +13.4% time, and 150 W gives −3.4% at +54.9% time. For compute-bound prefill attention (B4 H32 S4096 D64), every power limit and the 900 MHz lock raises total energy: from +6% at 300 W to +43% at 150 W for A9 (+38% for torch flash), because static power is paid for longer. Decode itself was not measured under power limits.
  - Evidence 1 (softmax, total `energy_mJ`, 2 rows each, `experiments/energy_knobs_decode/results/knobs/`):
    - default: `experiments/energy_knobs_decode/results/knobs/rows_default.csv:2` 123.624 / `:6` 121.386 mJ, at 423.586 / 423.598 µs.
    - 250 W: `experiments/energy_knobs_decode/results/knobs/rows_pl250.csv:2` 115.598 / `:6` 115.609 mJ.
    - 200 W: `experiments/energy_knobs_decode/results/knobs/rows_pl200.csv:2` 104.882 / `:6` 105.607 mJ, at 478.229 / 482.207 µs.
    - 150 W: `experiments/energy_knobs_decode/results/knobs/rows_pl150.csv:2` 118.164 / `:6` 118.583 mJ, at 656.389 / 655.916 µs.
    - 900 MHz lock: `experiments/energy_knobs_decode/results/knobs/rows_lock900.csv:2` 99.1256 / `:6` 98.0057 mJ, at 428.628 / 428.783 µs.
    - Percentages are computed on the 2-row means.
  - Evidence 2 (A9 attention, `experiments/energy_knobs_decode/results/knobs/`):
    - default: `experiments/energy_knobs_decode/results/knobs/attn_default.csv:2` 1379.96 / `:3` 1420.37 mJ. These rows were already power-capped: `throttle_mask` 4, `sm_mhz` 1285 / 1325.
    - 300 W: `experiments/energy_knobs_decode/results/knobs/attn_pl300.csv:2` 1487.09 / `:3` 1487.11 (+6.2%).
    - 250 W: `experiments/energy_knobs_decode/results/knobs/attn_pl250.csv:2` 1574.25 / `:3` 1595.77 (+13.2%).
    - 200 W: `experiments/energy_knobs_decode/results/knobs/attn_pl200.csv:2` 1734.8 / `:3` 1698.94 (+22.6%).
    - 150 W: `experiments/energy_knobs_decode/results/knobs/attn_pl150.csv:2` 1979.91 / `:3` 2011.34 (+42.5%).
    - 900 MHz lock: `experiments/energy_knobs_decode/results/knobs/attn_lock900.csv:2` 1527.31 / `:3` 1512.68 (+8.6%).
    - torch flash: `experiments/energy_knobs_decode/results/knobs/attn_torch_default.csv:2` 1161.07 / `:3` 1155.76 vs `experiments/energy_knobs_decode/results/knobs/attn_torch_pl150.csv:2` 1587.2 / `:3` 1609.4 (+38.0%) and `experiments/energy_knobs_decode/results/knobs/attn_torch_lock900.csv:2` 1258.79 / `:3` 1245.87 (+8.1%).

### Transformer layer: Power limit for the whole layer

- **Claim:** Lowering the board power limit below 350 W makes the prefill layer cost more energy (+11.6% at 300 W, +20.7% at 250 W, +31.7% at 200 W) and much more time (+29% to +128%); for the decode layer a limit only helps once it falls below decode's ~290 W draw (-13.2% at 250 W for +0.5% time; -20.7% at 200 W for +14.7% time). A decode clock lock reaches -25% at +4% time (other session), so it beats a power limit for decode. (Default clocks, native settings, same session with a 350 W control.)
  - Evidence 1 (prefill): `experiments/transformer_layer/results/results_block_pl350.csv:2` 6667.87 mJ, 19167 µs, 1241 MHz (same-session control); `experiments/transformer_layer/results/results_block_pl300.csv:2` 7444.48 mJ, 24812.3 µs, 943 MHz; `experiments/transformer_layer/results/results_block_pl250.csv:2` 8050.96 mJ, 31995.2 µs, 720 MHz; `experiments/transformer_layer/results/results_block_pl200.csv:2` 8780.26 mJ, 43785.2 µs, 538 MHz. Also `experiments/transformer_layer/results/power_limits.log:42`, `:126`, `:210`, `:294`.
  - Evidence 2 (why prefill gets worse: the time-proportional part dominates): the idle-subtracted column `energy_net_mJ` falls from 5152.23 (`experiments/transformer_layer/results/results_block_pl350.csv:2`) to 4329.45 mJ (`experiments/transformer_layer/results/results_block_pl200.csv:2`, -16.0%) while total rises, i.e. ~100 W of idle/static power (idle_W 79.1-107.0 W in the same rows' files) over a 2.3x longer run outweighs the lower active energy.
  - Evidence 3 (decode): `experiments/transformer_layer/results/results_block_pl350.csv:5` 500.215 mJ, 1731.32 µs, 288.92 W, throttle_mask 0; `experiments/transformer_layer/results/results_block_pl300.csv:5` 514.801 mJ (+2.9%, cap barely touches it: 2495 MHz); `experiments/transformer_layer/results/results_block_pl250.csv:5` 434.278 mJ (-13.2%), 1739.56 µs, 2226 MHz; `experiments/transformer_layer/results/results_block_pl200.csv:5` 396.806 mJ (-20.7%), 1986.09 µs (+14.7%), 724 MHz. Compare clock lock: `experiments/transformer_layer/results/results_block.csv:65` 1200 MHz 363.608 mJ (-25.4% vs `:9` 487.519), 1803.12 µs (+4.1%).

### Row ops: 350 W power cap

- **Claim:** At default settings the 350 W cap was binding in most MoE measurements (213/220 ok rows DRAM, 190/220 L2) and in many softmax/LayerNorm ones (softmax 75/210 DRAM, 130/210 L2; LayerNorm 10/120 DRAM, 49/120 L2); with a lock it never bound for softmax/LayerNorm, but for MoE it still bound at 1500–2100 MHz (up to 23 of 110 rows per lock), where the lock did not hold (`sm_clock_off_lock`).
  - Evidence 1 (counts of `SwPowerCap` / `sm_clock_off_lock` / ok rows per lock): `python -c "import pandas as pd,glob,os; [print(os.path.basename(f), {int(k): (int(g.c.sum()), int(g.o.sum()), len(g)) for k,g in (lambda d: d.assign(c=d['flags'].fillna('').str.contains('SwPowerCap'), o=d['flags'].fillna('').str.contains('sm_clock_off_lock'), lock=d.sm_lock_mhz.fillna(0)))(pd.read_csv(f).pipe(lambda d: d[d.status=='ok'])).groupby('lock')}) for f in sorted(glob.glob('results/NVIDIA_L40S/[slm]*.csv'))]"` → e.g. `moe_clocks.csv {0: (95, 0, 110), 900: (0, 0, 110), 1200: (0, 0, 110), 1500: (10, 10, 110), 1800: (20, 20, 110), 2100: (21, 20, 110)}`; `softmax_clocks.csv {0: (39, 0, 105), 900…2100: (0, 0, 105)}`; `layernorm_clocks.csv {0: (4, 0, 60), others (0, 0, 60)}`.
  - Evidence 2 (MoE R5 1048576×64 locked at 2100 MHz actually ran at ~1450 MHz): `results/NVIDIA_L40S/moe_clocks.csv:121` 1439, `:124` 1454, `:142` 1438, `:153` 1450, `:160` 1452 (median **1450 MHz**); every one of these rows is flagged `SwPowerCap;sm_clock_drift;sm_clock_off_lock`.
  - Evidence 3 (cap throttling changes rankings): softmax 65536×1024 DRAM, S8 runs at `results/NVIDIA_L40S/softmax_dram.csv:11` 1414, `:23` 1418, `:29` 1423, `:37` 1417, `:51` 1427 (median **1418 MHz**) vs torch_fp16 `results/NVIDIA_L40S/softmax_dram.csv:4` 2444, `:20` 2437, `:24` 2437, `:38` 2441, `:48` 2431 (median **2437 MHz**), so S8 is 9.8% slower (`results/NVIDIA_L40S/softmax_dram.csv:11` 374.9, `:23` 374.7, `:29` 373.5, `:37` 375.2, `:51` 372.5 (median **374.7 µs**) vs `results/NVIDIA_L40S/softmax_dram.csv:4` 341.2, `:20` 341.2, `:24` 341.2, `:38` 341.2, `:48` 341.2 (median **341.2 µs**)) and 8.9% costlier (`results/NVIDIA_L40S/softmax_dram.csv:11` 130.4, `:23` 131.7, `:29` 130.4, `:37` 131.7, `:51` 130.5 (median **130.5 mJ**) vs `results/NVIDIA_L40S/softmax_dram.csv:4` 119.8, `:20` 119.8, `:24` 119.8, `:38` 118.6, `:48` 119.8 (median **119.8 mJ**)); S8 runs 123.2 vs 38.3 thread-instructions/element (`results/NVIDIA_L40S/profile_softmax_main.csv:73`, `:89`).

### Decode: 350 W power cap / throttling

- **Claim:** At default clocks, every all-SM decode rung runs against the 350 W software power cap, including the memory-bound ones. D4 averages 2498 MHz and the fp8 rungs drop to 2191–2241 MHz. Rows on 32 SMs, any locked clock, MHA with our kernels, and torch SDPA in GQA run without the cap. Locking the clock is what removes the cap's wasted power.
  - Evidence 1 (keb, L=16k, `experiments/final_results/l40s_keb/decode_1_decode_gqa.csv`, columns `sm_mhz_mean`, `power_w_max`, `reason_frac`):

    | Row | Variant | `sm_mhz_mean` | `power_w_max` | `reason_frac` |
    |---|---|---|---|---|
    | `experiments/final_results/l40s_keb/decode_1_decode_gqa.csv:11` | D4 | 2498.4 | 350.841 W | SwPowerCap 0.89 |
    | `experiments/final_results/l40s_keb/decode_1_decode_gqa.csv:5` | D5 | 2240.8 | — | SwPowerCap 1.0 |
    | `experiments/final_results/l40s_keb/decode_1_decode_gqa.csv:9` | D7 | 2191.35 | — | SwPowerCap 1.0 |
    | `experiments/final_results/l40s_keb/decode_1_decode_gqa.csv:2` | D1 | 2264.3 | — | SwPowerCap 1.0 |
    | `experiments/final_results/l40s_keb/decode_1_decode_gqa.csv:7` | D2 | 2293.8 | — | SwPowerCap 1.0 |
    | `experiments/final_results/l40s_keb/decode_1_decode_gqa.csv:12` | D0 | 2493.6 | — | SwPowerCap 1.0 |
    | `experiments/final_results/l40s_keb/decode_1_decode_gqa.csv:10` | D4/sms32 | 2520 | — | `{}` |
    | `experiments/final_results/l40s_keb/decode_1_decode_gqa.csv:13` | torch SDPA | 2520 | — | `{}` |

    MHA (`experiments/final_results/l40s_keb/decode_4_decode_mha.csv:8`): D4 runs at 2520 MHz with `{}`.
  - Evidence 2 (own Nov, `throttle_mask` 4 = SW power cap per `experiments/energy_knobs_decode/src/energy.cuh:118-119`): `experiments/final_results/l40s_final/decode8/results_decode.csv:6-9` and `:11-13` (L=16k/32k) show mask 4, with `sm_mhz` down to 2337 (`:13`). The L=4k rows `:2-5`, MHA rows, and all locked rows in `experiments/final_results/l40s_final/decode_clk/results_decode_clk.csv` show 0. Over the decode8 window, 81 of 414 one-second `gpu_trace` samples show 0x4 (max 357.86 W). Over the decode_clk window it is 1 of 324 (max 306.24 W):
    `python -c "import csv; r=list(csv.reader(open('experiments/final_results/l40s_final/gpu_trace.csv')))[1:]; w=[x for x in r if '07:44:42'<=x[0][11:19]<='07:51:35']; print(len(w), sum(x[5].strip()=='0x0000000000000004' for x in w), max(float(x[2]) for x in w))"`
    (Use `'08:55:39'`/`'09:01:02'` for the decode_clk window.) The board limit is 350 W: `experiments/final_results/l40s_final/probe/probe.txt:5`.

### Transformer layer: Does the 350 W cap bind?

- **Claim:** Yes for prefill (every default-clock prefill-layer run in `FIN/layer_fused`, `FIN/layer_real` and `KEB/layer_1..2` sits at 343.8-351.4 W with the SW power-cap reason set and the SM clock at ~1140-1240 MHz instead of 2520 MHz) and for co-location at balanced mixes (~350 W), no for decode alone (290-330 W at 2520 MHz, no throttle reason, keb reasons_seen 0); 350 W is also the board maximum, so it cannot be raised. No thermal throttling was seen.
  - Evidence 1: `experiments/final_results/l40s_final/layer_fused/results_layer_a9_d4.csv:2` prefill 349.427 W, 1161 MHz, throttle_mask 4; `:8` decode 293.85 W, 2520 MHz, throttle_mask 0. keb flags `SwPowerCap` on every prefill-layer row (`experiments/final_results/l40s_keb/layer_1_layer_prefill.csv:2` to `:10`) and on no decode-layer row (`experiments/final_results/l40s_keb/layer_3_layer_decode.csv:2` to `:10`). Co-location at the cap: `experiments/final_results/l40s_final/coloc_new/results_mix_d6.csv:7` 349.964 W.
  - Evidence 2 (1 Hz trace of the whole own-harness run): `experiments/final_results/l40s_final/gpu_trace.csv` has 6871 samples; throttle reasons seen are only 0x4 (SW power cap, 3981 samples; 3840 of the 5669 samples with utilisation > 0), 0x0 (2438) and 0x1 (idle, 452); no thermal reason; max power 361.58 W (1055 samples > 350 W), max temperature 78 C. Command:
    `python -c "import pandas as pd;d=pd.read_csv('experiments/final_results/l40s_final/gpu_trace.csv',skipinitialspace=True);d.columns=[c.strip() for c in d.columns];r=d['clocks_throttle_reasons.active'].str.strip();b=d['utilization.gpu']>0;print(len(d),r.value_counts().to_dict(),(b&(r=='0x0000000000000004')).sum(),b.sum(),d['power.draw'].max(),(d['power.draw']>350).sum(),d['temperature.gpu'].max())"`
  - Evidence 3: `experiments/final_results/l40s_final/probe/nvidia-smi-q.txt:211` Max Power Limit 350.00 W; `:205` Default Power Limit 350.00 W.

### RTX PRO 5000: the 300 W cap binds

- **Claim:** The RTX PRO 5000 runs at its 300 W limit for most of these measurements (limit cannot be raised: max = default = 300 W), so on this GPU energy per call is close to 300 W x time and energy rankings follow time rankings; the exceptions are kernels that draw under 300 W even at full clock (A0, A3, the unfused and small-batch decode kernels, SM-restricted runs).
  - Evidence 1: `results/RTX_5000/attention_layer_softmax_runs/probe/nvidia-smi-q.txt:198` Current Power Limit 300.00 W, `:200` Default 300.00 W, `:202` Max Power Limit 300.00 W.
  - Evidence 2 (1-s GPU traces; run from repo root): `for f in results/RTX_5000/attention_layer_softmax_runs/gpu_trace.csv results/RTX_5000/conv_and_bench_logs/gpu_trace.csv; do awk -F', ' 'NR>1 && $7+0>=90 {n++; if($6=="0x0000000000000004") c++; if($3+0>m) m=$3+0} END {print FILENAME, n, c, c/n, m}' $f; done` -> of samples with utilization >= 90%, 3460/4325 (80%) and 6013/7267 (83%) have the SW power-cap reason (0x4) active; max 1-s power.draw 307.88 W and 307.4 W.
  - Evidence 3 (row flags): kernel-energy-bench rows flagged SwPowerCap: RTX 104/126 softmax_dram, 81/126 softmax_l2, 132/132 moe_dram, 106/132 moe_l2 (median avg_power_w 298.7-299.8 W); command: `python -c "import pandas as pd;[print(w,len(d),d['flags'].fillna('').str.contains('SwPowerCap').sum(),d.avg_power_w.median()) for w in ['softmax_dram','softmax_l2','moe_dram','moe_l2'] for d in [pd.read_csv('results/RTX_5000/bench_csv/'+w+'.csv').query('status==\"ok\"')]]"`. Harness rows with `throttle_mask` 4: attention 44/50, torch SDPA 18/18, layer 14/14, co-location 18/18 and repeat 18/18. Energy-counter check under load: `results/RTX_5000/conv_and_bench_logs/keb_checks.log:11` 302.54 W from the counter vs `:12` 300.00 W from power readings.
  - When it doesn't bind: the 6 unthrottled attention rows are A0 at N=1024/2048 (`results/RTX_5000/attention_layer_softmax_runs/attention/results.csv:2` 231.086 W, `:12` 248.821 W) and A3 (`:15`, `:25`, `:35`, `:45`, 253-273 W); A3 is also the kernel that is relatively worse on the RTX.

## 10. SM count per kernel

### Decode: SM count per kernel (decode)

- **Claim:** Running decode on fewer SMs never lowers its energy beyond noise:
  - fp16 GQA needs about 48 SMs to come within 3–4% of full DRAM bandwidth, and at that point energy is within ±2% of the 142-SM run;
  - on 32 SMs energy rises 8–19% (fp16) or 78–94% (fp8);
  - fp8 needs nearly all SMs (48 SMs reach only 465–561 GB/s);
  - only MHA with 2 loads in flight saturates DRAM on 32 SMs (−0.9% energy, within noise).
  - Evidence 1 (keb, L=16k, sms32 vs all SMs):
    - D4: `experiments/final_results/l40s_keb/decode.log:60` 532.841 vs `:53` 448.596 mJ (+18.8%, +35.8% time).
    - D6: `experiments/final_results/l40s_keb/decode.log:56` 484.745 vs `:54` 449.077 (+7.9%).
    - D5: `experiments/final_results/l40s_keb/decode.log:59` 461.738 vs `:51` 237.771 (+94.2%).
    - D7: `experiments/final_results/l40s_keb/decode.log:55` 411.316 vs `:50` 230.492 (+78.5%).
    - Power does fall (D4/sms32 305.7 W vs 349.6 W), but not as fast as time grows.
  - Evidence 2 (own Nov SM sweep, `experiments/final_results/l40s_final/decode8/results_decode_sms.csv`, mean of 5, L=16k):
    - D4: sms=32 `experiments/final_results/l40s_final/decode8/results_decode_sms.csv:4` 504.917 mJ / 616 GB/s; sms=48 `:5` 450.669 mJ / 800 GB/s; sms=142 `:6` 448.576 mJ / 829 GB/s (std 5.14).
    - D6: sms=48 `experiments/final_results/l40s_final/decode8/results_decode_sms.csv:15` 445.359 mJ / 807 GB/s (std 9.43) vs sms=142 `:16` 453.005 mJ / 831 GB/s (std 6.15). That is −1.7%, inside one std.
    - D5: sms=48 `experiments/final_results/l40s_final/decode8/results_decode_sms.csv:10` 371.674 mJ / 465 GB/s vs `:11` 257.619 mJ / 798 GB/s (+44.3%).
    - D7: sms=48 `experiments/final_results/l40s_final/decode8/results_decode_sms.csv:20` 338.385 / 561 GB/s vs `:21` 256.131 / 802 GB/s (+32.1%).
    - Idle SMs still draw power: D4 at 16 SMs uses 230.77 W (`experiments/final_results/l40s_final/decode8/results_decode_sms.csv:2`) vs 346.329 W at 142 (`:6`) while taking 2.6× as long.
  - Evidence 3 (MHA L=4k, keb): D6/sms32 `experiments/final_results/l40s_keb/decode.log:204` 1280.7 µs / 388.089 mJ / 838.4 GB/s vs D6 `:203` 1274.7 µs / 391.565 mJ / 842.4 GB/s. D4/sms32 is `:206` 449.828 mJ (+14.7%). Own Oct D4 L=16k SM sweeps show 142 SMs best, or within 0.8% of the best, at 2520, 1500 and 900 MHz: `experiments/energy_knobs_decode/results/results_decode.csv:39-46` (best sms=64 at `:44` 431.114 vs 142 at `:46` 434.478 mJ), `:52-59` (142 best, `:59` 325.601) and `:65-72` (142 best, `:72` 309.781).

### Decode: SM count per kernel (row ops; own Oct `experiments/energy_knobs_decode/results/results_sm.csv`)

- **Claim:** A persistent softmax on 32 SMs at the default clock uses 13.3% less energy and 20.0% less time than the native launch. Power is actually higher. The gain comes from higher DRAM bandwidth (795 vs 636 GB/s), not from idle SMs saving power. With a 900 MHz lock the knee moves to 64 SMs, and the combination gives −36.3% vs native at default clocks. A plain copy gains at most about 5%.
  - Evidence 1 (`experiments/energy_knobs_decode/results/results_sm.csv`):
    - native: `experiments/energy_knobs_decode/results/results_sm.csv:14` 422.2 µs / 135.536 mJ / 321.009 W / 635.8 GB/s, and `:122` 422.22 / 136.732.
    - sms=32: `experiments/energy_knobs_decode/results/results_sm.csv:18` 337.709 µs / 117.562 mJ / 348.115 W / 794.9 GB/s, and `:126` 337.694 / 118.385.
    - Persistent on all 142 SMs: `experiments/energy_knobs_decode/results/results_sm.csv:25` 126.875 and `:133` 128.007 (−6.4%).
    - LayerNorm on 32 SMs: `experiments/energy_knobs_decode/results/results_sm.csv:30` 116.92 / `:138` 117.464 vs native `:26` 129.755 / `:134` 129.206 (−9.5%).
  - Evidence 2 (900 MHz): softmax sms=64 `experiments/energy_knobs_decode/results/results_sm.csv:92` 86.4385 mJ / 765.3 GB/s and `:200` 87.09 mJ, vs sms=32 `:90` 415.7 GB/s, vs native@900 `:86` 98.6235 / `:194` 98.9612 (−12.2%). Copy: native `:2` 107.984 / `:110` 107.387 vs best sms=16 `:4` 102.232 / `:112` 102.494 (−4.9%).

### Transformer layer: SM count per kernel (green contexts / persistent "pad" launch)

- **Claim:** Giving kernels fewer SMs does not save layer energy: the best per-kernel SM plan is -1.6% for prefill (within the ~1.8% run-to-run spread) and +0.1% for decode at the default clock; giving every prefill kernel the same reduced SM count costs +11% (64 SMs) to +67% (32 SMs) because the GEMMs and attention are compute-bound.
  - Evidence 1 (prefill, default clock): `experiments/transformer_layer/results/results_block.csv:2` native 6987.84 mJ, 19889 µs; `:7` best_tol1.02 6878.15 mJ (-1.6%), 20041.7 µs (+0.8%); `:3` uniform_96 6958.39 (-0.4%); `:4` uniform_64 7791.19 (+11.5%); `:5` uniform_48 9380.27 (+34.2%); `:6` uniform_32 11663.6 mJ (+66.9%), 36986.9 µs (+86.0%).
  - Evidence 2 (decode, default clock): `experiments/transformer_layer/results/results_block.csv:9` native 487.519 mJ; `:14` best_tol1.02 488.021 mJ (+0.1%), 1762 µs (+1.8%); `:13` uniform_32 489.69 mJ (+0.4%).
  - Evidence 3 (why: GEMMs lose more time than they gain clock): `experiments/transformer_layer/results/results_block_kernels.csv:11` qkv_gemm native 1942.31 mJ, 5613.05 µs at 1172 MHz vs `:15` gctx 32 SMs 3298.92 mJ (+69.8%), 10484 µs at 2520 MHz; attention_A9 `:25` 432.812 mJ vs `:29` gctx32 758.568 mJ.

### RTX PRO 5000: SM count (green contexts / SM-restricted launches)

- **Claim:** On the RTX, limiting softmax and LayerNorm (16384x4096) to 48 of 110 SMs cuts energy 7.9% and 6.6% (and time ~8%), the same size of saving the L40S gets at 32 of 142 SMs (7.4% / 6.7%); the bandwidth-bound decode kernel instead needs 96 of 110 SMs on the RTX (6.8% less than 110, much more below 64), whereas on the L40S it is flat from 48 SMs up. Restricting the whole transformer layer never saves meaningful energy on the RTX.
  - Evidence 1 (softmax/LN, `mode` sms, block 1024): RTX `results/RTX_5000/attention_layer_softmax_runs/rows/results_sm.csv:17` softmax 48 SMs 244.285 us, 81.2318 mJ vs `:21` 110 SMs 266.109 us, 88.2162 mJ (-7.9%); `:27` LN 48 SMs 81.0856 mJ vs `:31` 110 SMs 86.8345 mJ (-6.6%); 8 SMs is far worse (`:13` 173.471 mJ). L40S `experiments/energy_knobs_decode/results/results_sm.csv:18` softmax 32 SMs 117.562 and `:126` 118.385 mJ vs `:25` 142 SMs 126.875 and `:133` 128.007 mJ (means of the two runs 117.97 vs 127.44 mJ, -7.4%); LN `:30` 116.92 / `:138` 117.464 vs `:37` 125.393 / `:145` 125.904 mJ (117.19 vs 125.65 mJ, -6.7%). Copy on the RTX is flat from 24 SMs up (`results/RTX_5000/attention_layer_softmax_runs/rows/results_sm.csv:5` 24 SMs 75.1893 mJ ... `:11` 110 SMs 74.9766 mJ).
  - Evidence 2 (decode D4, B=16 Hkv=8 L=16384, nsplit 2): RTX `results/RTX_5000/attention_layer_softmax_runs/decode/results_decode.csv:39` 8 SMs 970.017 mJ, `:42` 32 SMs 417.777, `:43` 48 SMs 368.214, `:44` 64 SMs 322.959, `:45` 96 SMs 931.73 us, 297.901 mJ, 1152.7 GB/s, `:46` 110 SMs 1002.22 us, 319.521 mJ, 1071.62 GB/s. L40S (default clock, nsplit 3) `experiments/energy_knobs_decode/results/results_decode.csv:43` 48 SMs 433.888 mJ vs `:46` 142 SMs 434.478 mJ (repeat `:114` 435.637 vs `:117` 435.157).
  - Evidence 3 (whole layer, green contexts of k SMs): RTX `results/RTX_5000/attention_layer_softmax_runs/layer/results_block.csv:3` prefill uniform_96 energy_vs_native 1.04099, `:6` uniform_32 1.98984, `:7` best_tol1.02 0.987802; decode `:10` uniform_96 0.99742, `:13` uniform_32 1.06582, `:14` best_tol1.02 0.993851.

## 11. Co-location of prefill and decode

### Transformer layer: Co-location of prefill and decode (green-context SM partition)

- **Claim:** Running prefill and decode layers at the same time on disjoint SMs (decode on 32, prefill on 110) uses 17% less energy and 23% less time than taking turns for a work mix with 50% prefill time in the own harness; the keb reference measures the same direction but a smaller gain (-6.4% energy, -15% time). Running both on all SMs without a partition saves only 0.4-3%.
  - Evidence 1 (own harness, fixed work, measured serial): `experiments/final_results/l40s_final/coloc_new/results_mix_d6.csv:5` serial (75 prefill + 864 decode layers) 980.117 J, 3.00096 s; `:6` both_shared 949.485 J (-3.1%); `:7` split_d32 811.362 J (-17.2%), 2.31841 s (-22.7%). Repeated in other stages: `experiments/final_results/l40s_final/dyn_split/results_mix_calib.csv:10` 985.356 vs `:12` 802.446 J (energy_vs_serial 0.814); `experiments/final_results/l40s_final/coloc_tail/results_mix_tail1500.csv:6` 990.36 vs `:8` 832.637 J (0.841); `experiments/final_results/l40s_final/coloc_tail/results_mix_tail1200.csv:6` 990.705 vs `:8` 831.843 J (0.840).
  - Evidence 2 (keb reference, 1 prefill + 12 decode layers per call, ~50% prefill time): `experiments/final_results/l40s_keb/coloc_2_coloc.csv` serial_D6 median of `:4` 11.7723, `:12` 12.0824, `:19` 11.8348 = 11.8348 J; split_d32_D6 median of `:2` 11.0751, `:9` 11.0745, `:18` 11.0705 = 11.0745 J (-6.4%); time 37243.6 -> 31635.9 µs (-15.1%); both_shared_D6 median of `:3` 11.7873, `:10` 11.8564, `:17` 11.7925 = 11.7925 J (-0.4%). Medians in `experiments/final_results/l40s_keb/coloc.log:68`, `:71`, `:72`.
  - Evidence 3 (why: each phase needs only part of the chip, and the 350 W budget is shared): fixed 3 s windows `experiments/final_results/l40s_final/coloc_new/results_coloc_d4.csv:3` decode alone on 142 SMs 577.564 layers/s vs `:10` decode on 32 SMs 561.215/s (-2.8%); `:2` prefill alone 50.008/s at 1144 MHz vs `:9` prefill on 110 SMs 49.7188/s (-0.6%) at 1447 MHz; co-located `:8` split_d32 delivers 34.5072 prefill/s + 338.879 decode/s at 348.312 W. In the fixed-work mix the split draws more power but for less time: `experiments/final_results/l40s_final/coloc_new/results_mix_d6.csv:7` 349.964 W vs `:5` 326.601 W.
  - Evidence 4 (holds with real weights): `experiments/final_results/l40s_final/layer_real/results_mix_real.csv:5` serial 984.027 J vs `:7` split_d32 813.214 J (-17.4%, energy_vs_serial 0.826); keb `experiments/final_results/l40s_keb/coloc_4_coloc_llama.csv` serial_D6 median of `:4` 11.9104, `:8` 11.6590, `:12` 11.7570 = 11.7570 J vs split_d32_D6 median of `:6` 10.8687, `:11` 10.8685, `:14` 10.8761 = 10.8687 J (-7.6%).

### Transformer layer: Dynamic SM split vs a fixed split

- See "Little or no effect" (dynamic = fixed split_d32 within 0.3%).

### Transformer layer: Decode-tail clock drop during co-location

- **Claim:** Dropping the SM clock once prefill finishes (decode tail running alone on its 32 SMs) saves a further 7.4% energy at 1500 MHz (+9.1% time) or 4.2% at 1200 MHz (+16.5% time), but only when the mix leaves a long decode tail (25% prefill); at 50% and 75% prefill it costs 0.4-1.3%.
  - Evidence 1 (25% prefill, decode tail from ~1.04 s to ~2.92 s): `experiments/final_results/l40s_final/coloc_tail/results_mix_tail1500.csv:4` split_d32 860.598 J, 2.72965 s vs `:5` split_d32_tail1500 796.732 J (-7.4%), 2.9782 s (+9.1%), prefill_done 1.04402 s, decode_done 2.92102 s, tail_switches 3; vs serial `:2` 936.725 J this is -14.9%. `experiments/final_results/l40s_final/coloc_tail/results_mix_tail1200.csv:4` 861.877 J, 2.73943 s vs `:5` tail1200 825.85 J (-4.2%), 3.19244 s (+16.5%).
  - Evidence 2 (no tail, no gain): 50% `experiments/final_results/l40s_final/coloc_tail/results_mix_tail1500.csv:8` 832.637 vs `:9` 836.375 J (+0.4%); `experiments/final_results/l40s_final/coloc_tail/results_mix_tail1200.csv:8` 831.843 vs `:9` 836.212 J (+0.5%); 75% `experiments/final_results/l40s_final/coloc_tail/results_mix_tail1500.csv:12` 935.194 vs `:13` 945.056 J (+1.1%, tail_switches 0); `experiments/final_results/l40s_final/coloc_tail/results_mix_tail1200.csv:12` 952.828 vs `:13` 965.3 J (+1.3%).
  - Why 1500 beats 1200: at 1200 MHz the tail stretches further (decode_done 3.14066 s at `experiments/final_results/l40s_final/coloc_tail/results_mix_tail1200.csv:5` vs 2.92102 s at `experiments/final_results/l40s_final/coloc_tail/results_mix_tail1500.csv:5`), so the run pays more time-proportional power. Not measurable in keb (README of keb_integration: keb cannot change clocks inside a window).

### Transformer layer: Attention + softmax pair co-location (kernel-level)

- **Claim:** Co-locating a compute-bound attention kernel (A10d) with a memory-bound softmax on a 110/32 SM split saves 22-28% energy vs taking turns when softmax is >=50% of the time, but only 3-10% when attention dominates; same direction in both harnesses.
  - Evidence 1 (own): `experiments/final_results/l40s_final/pair_coloc/results_pair_mix.csv:2` serial 971.196 J vs `:4` split_d32 736.947 J (-24.1%) at 25% attention time; `:5` 1001.35 vs `:7` 777.353 J (-22.4%) at 50%; `:8` 1027.22 vs `:10` 929.963 J (-9.5%) at 75%.
  - Evidence 2 (keb): 1 attention + 8 softmax `experiments/final_results/l40s_keb/coloc_7_coloc_pair.csv` serial median of `:4` 1.48064, `:8` 1.47350, `:12` 1.48250 = 1.48064 J vs split_d32 median of `:6` 1.07003, `:11` 1.06991, `:14` 1.06971 = 1.06991 J (-27.7%); 1+3 `experiments/final_results/l40s_keb/coloc_6_coloc_pair.csv` serial median of `:4` 0.729095, `:8` 0.729162, `:12` 0.724230 = 0.729095 J vs split_d32 median of `:6` 0.596172, `:11` 0.596024, `:14` 0.596279 = 0.596172 J (-18.2%); 1+1 `experiments/final_results/l40s_keb/coloc_5_coloc_pair.csv` serial median of `:4` 0.471398, `:8` 0.471237, `:12` 0.471500 = 0.471398 J vs split_d16 median of `:2` 0.451428, `:7` 0.455666, `:13` 0.455538 = 0.455538 J (-3.4%) and split_d48 median of `:5` 0.489505, `:10` 0.494378, `:16` 0.494236 = 0.494236 J (+4.8%).

### Transformer layer: Stacking the kernel wins (fused prefill + fp8 decode) with co-location

- **Claim:** With the fused A10d prefill layer and the fp8-cache D7 decode layer, taking turns already saves 18-30% vs the plain A9+D4 layers (keb); co-location on top then adds -6% to +4% depending on the mix, i.e. the two wins do not simply add.
  - Evidence 1 (~75% prefill, 1x4): plain `experiments/final_results/l40s_keb/coloc_1_coloc.csv` serial_D4 median of `:5` 8.48705, `:13` 8.49011, `:14` 8.49573 = 8.49011 J; stacked serial `experiments/final_results/l40s_keb/coloc_stacked_1_coloc_stacked.csv` serial_D7 median of `:4` 7.00331, `:8` 6.93439, `:12` 7.06439 = 7.00331 J (-17.5%); stacked split_d32_D7 median of `:6` 7.30526, `:11` 7.30436, `:14` 7.23141 = 7.30436 J (+4.3% vs stacked serial).
  - Evidence 2 (~50%, 1x12): plain serial_D4 `experiments/final_results/l40s_keb/coloc_2_coloc.csv` median of `:5` 11.8998, `:13` 11.9004, `:14` 11.9533 = 11.9004 J; stacked serial_D7 `experiments/final_results/l40s_keb/coloc_stacked_2_coloc_stacked.csv` median of `:4` 9.59171, `:8` 9.55482, `:12` 9.54212 = 9.55482 J (-19.7%); stacked split_d48_D7 median of `:5` 9.23447, `:10` 9.41174, `:16` 9.23768 = 9.23768 J (-3.3% vs stacked serial; -22.4% vs plain serial_D4).
  - Evidence 3 (~25%, 1x35): plain serial_D4 `experiments/final_results/l40s_keb/coloc_3_coloc.csv` median of `:5` 23.6629, `:13` 23.6561, `:14` 23.5961 = 23.6561 J; stacked serial_D7 `experiments/final_results/l40s_keb/coloc_stacked_3_coloc_stacked.csv` median of `:4` 16.5738, `:8` 16.5429, `:12` 16.7395 = 16.5738 J (-29.9%); stacked split_d32_D7 median of `:6` 15.6060, `:11` 15.6915, `:14` 15.6450 = 15.6450 J (-5.6% vs stacked serial; -33.9% vs plain serial_D4).

### RTX PRO 5000: prefill/decode co-location (and its repeat)

- **Claim:** Running prefill and decode concurrently on split SMs (78 prefill / 32 decode) does the same amount of work for 0.750x the energy of running each alone in turn, and an independent repeat gives 0.747x with the same best split; on the L40S the best split saves less (0.827x). With a fixed work mix, the saving depends on the prefill share and the split: 0.745x at a 50% share with the right split but up to 1.54x with the wrong one.
  - Evidence 1 (fixed 3 s window; `energy_vs_serial` = energy / energy to do the same prefill and decode layers alone, from the alone rows): run 1 `results/RTX_5000/attention_layer_softmax_runs/coloc/results_coloc.csv:11` split_d32 0.749777 (904.373 J; 131 prefill + 1634.67 decode layers); repeat `results/RTX_5000/attention_layer_softmax_runs/coloc_rep/results_coloc.csv:11` 0.747177. Other splits, run 1 (`results/RTX_5000/attention_layer_softmax_runs/coloc/results_coloc.csv`) vs repeat (`results/RTX_5000/attention_layer_softmax_runs/coloc_rep/results_coloc.csv`), same line number in both files: both_shared line `results/RTX_5000/attention_layer_softmax_runs/coloc/results_coloc.csv:4` 0.97381 vs 0.967708; split_d16 line `:5` 0.805451 vs 0.813564; split_d24 line `:8` 0.76039 vs 0.751921; split_d48 line `:14` 0.814083 vs 0.822251; split_d64 line `:17` 0.855771 vs 0.84556 (largest run-to-run gap 0.010).
  - Evidence 2 (L40S, default clocks): `experiments/transformer_layer/results/results_coloc.csv:11` split_d32 0.827492; `:8` split_d24 0.837869; `:14` split_d48 0.837556; `:4` both_shared 0.93454.
  - Evidence 3 (fixed work to completion, RTX `results/RTX_5000/attention_layer_softmax_runs/coloc/results_mix.csv`): prefill share 0.5 split_d32 `:20` 0.745154; share 0.25 best split_d64 `:15` 0.891864; share 0.75 best split_d16 `:25` 0.870323; share 0.1 best split_d64 `:8` 0.982545; share 0.9 best split_d16 `:32` 0.973283; worst cases share 0.9 split_d64 `:36` 1.5414 and share 0.1 split_d16 `:4` 1.29943. L40S share 0.5 split_d32 `experiments/transformer_layer/results/results_mix.csv:20` 0.849491.
  - Why the saving looks like a time saving: all 18 rows of each RTX co-location run have `throttle_mask` 4 and the both_shared/split rows draw 295.6-301.1 W, so `energy_vs_serial` tracks `time_vs_serial` (e.g. `results/RTX_5000/attention_layer_softmax_runs/coloc/results_coloc.csv:11` 299.964 W, 0.749777 vs 0.74428).

## 12. Real vs random inputs (router logits, bf16 bits, real weights, input values)

Attention input distribution (normal vs peaked) is a null result, under *Levers with little or no effect → Attention*.

### MoE model: Real vs random router logits (Granite-3.0-1B-A400M: 32 experts, top-8; OLMoE-1B-7B: 64 experts, top-8)

- **Claim:** Neither model's router is peaked. Real top-8 mass is 0.593 against 0.609 for random (Granite) and 0.409 against 0.427 (OLMoE).
  - Evidence:
    - `experiments/moe_model/results/dump_granite-3.0-1b-a400m-base.log:6-7`: real mean −0.181, std 1.163, top-1 0.143, top-8 0.593; random top-1 0.164, top-8 0.609.
    - `experiments/moe_model/results/dump_OLMoE-1B-7B-0924.log:6-7`: real mean −1.258, std 1.043, top-8 0.409; random 0.427.
    - Model shapes: `experiments/moe_model/results/serve_granite-3.0-1b-a400m-base.log:4` (1.33 B parameters, 24 MoE layers, 32 experts, top-8) and `experiments/moe_model/results/serve_OLMoE-1B-7B-0924.log:4` (6.92 B parameters, 16 MoE layers, 64 experts, top-8).
- **Claim:** On real logits, our R3/R4/R5 routing kernels use 9.1–12.3% less energy than on random fp32 logits at 256 MB. The kernels run at the 350 W cap, and power stays the same (−1.4 to +0.9%). The clock rises 9.5–12.9% and time falls 8.6–11.6%. The effect is the same size at 32 and 64 experts. Where the kernel is uncapped at 2520 MHz (R2 at 16 MB), time is unchanged (+0.3 to +0.7%) and power falls 5.0–5.7%.
  - Evidence 1 (log summaries, medians of 3 repeats):
    - `experiments/moe_model/results/ladder_granite-3.0-1b-a400m-base.log`, 2097152x32: R5 230.314 → 202.036 mJ (−12.3%, `:237`); R4 −11.0% (`:238`); R3 −9.1% (`:240`); R2 −2.2% (`:239`); R6 −2.9% (`:236`).
    - `experiments/moe_model/results/ladder_OLMoE-1B-7B-0924.log`, 1048576x64: R5 −11.7% (`:238`), R4 −11.7% (`:239`), R3 −9.1% (`:240`), R2 +0.1% (`:237`), R6 −1.4% (`:236`).
  - Evidence 2 (mechanism, command RL1): ratios of medians, real over random, same session (Granite run 20261129-160756, OLMoE run 20261129-165314):
    ```
    python -c "
    import pandas as pd
    r='experiments/moe_model/results/ladder_%s_%s_%s.csv'
    def med(i,m,s): return pd.read_csv(r%(i,m,s)).groupby(['M','variant'])[['energy_per_call_j','time_per_call_s','avg_power_w','sm_mhz_mean']].median()
    for m,s in [('granite-3.0-1b-a400m-base','20261129-160756'),('OLMoE-1B-7B-0924','20261129-165314')]: print(m); print(((med('real',m,s)/med('random',m,s)-1)*100).round(1).to_string())
    "
    ```
    → Change vs random (energy / time / power / clock):

    | Model, kernel, size | Energy | Time | Power | Clock |
    |---|---:|---:|---:|---:|
    | Granite R5, 256 MB | −12.3 | −10.9 | −1.4 | +12.0 |
    | Granite R4, 256 MB | −11.0 | −11.6 | +0.9 | +12.5 |
    | Granite R3, 256 MB | −9.1 | −8.6 | −0.4 | +9.5 |
    | OLMoE R5, 256 MB | −11.7 | −10.4 | −1.0 | +12.0 |
    | OLMoE R4, 256 MB | −11.7 | −11.2 | −0.2 | +12.9 |
    | OLMoE R3, 256 MB | −9.1 | −8.8 | −1.0 | +9.5 |
    | Granite R2, 16 MB | −5.0 | +0.7 | −5.7 | 0.0 |
    | OLMoE R2, 16 MB | −4.7 | +0.3 | −5.0 | 0.0 |

    Raw rows:
    - Granite R5 at 256 MB, random: `experiments/moe_model/results/ladder_random_granite-3.0-1b-a400m-base_20261129-160756.csv:3`, `:18`, `:31` (230.1–230.4 mJ, 654–656 µs, 351–352 W, 1322–1326 MHz).
    - Same kernel, real: `experiments/moe_model/results/ladder_real_granite-3.0-1b-a400m-base_20261129-160756.csv:10`, `:16`, `:29` (201.8–205.6 mJ, 582–586 µs, 346–351 W, 1483–1488 MHz).
  - Evidence 3 (R2 at 256 MB gains clock but not time):
    - OLMoE R2_reg_topk, random: `experiments/moe_model/results/ladder_random_OLMoE-1B-7B-0924_20261129-165314.csv:12`, `:15`, `:27` (1936–2071 MHz, 659.9–660.9 µs).
    - Real: `experiments/moe_model/results/ladder_real_OLMoE-1B-7B-0924_20261129-165314.csv:8`, `:20`, `:25` (2226–2228 MHz, 656.3–656.5 µs). Clock +9.1%, time −0.6%, energy +0.1%.
    - This is the same kernel the energy model and the clock predictor misjudge (above): its time does not follow the SM clock.
- **Claim:** The kernel ranking does not change on real logits. Spearman ρ between random and real energy over the 11 variants is 0.973–1.0 at every (model, size). Only near-tied kernels swap places (R5↔R6 at 16 MB; R2 moves from 2nd to 4th on OLMoE at 256 MB). The cheapest PyTorch path stays 4.52–8.14× more expensive than our cheapest kernel on real logits (4.97–8.69× on random, across both sessions).
  - Evidence: the energy medians for both inputs are in the log tables `experiments/moe_model/results/ladder_granite-3.0-1b-a400m-base.log:236-257` and `experiments/moe_model/results/ladder_OLMoE-1B-7B-0924.log:236-257`.
    - OLMoE 256 MB, random: R6 203.194, R2 228.875, R5 235.812, R4 249.112 mJ (lines 236–239).
    - OLMoE 256 MB, real: R6 200.323, R2 229.071, R5 208.225, R4 220.028 mJ.
    - Cheapest torch vs cheapest R kernel, 256 MB, real logits:
      - Granite: torch_logit_topk_fp16 1214.747 (`experiments/moe_model/results/ladder_granite-3.0-1b-a400m-base.log:241`) / R6 192.682 (`:236`) = 6.30×.
      - OLMoE: 906.138 (`experiments/moe_model/results/ladder_OLMoE-1B-7B-0924.log:241`) / 200.323 (`:236`) = 4.52×.
    - ρ was computed with `rank().corr()` over the per-variant medians of `ladder_{random,real,…}_*.csv`.

### MoE model: bf16 bit patterns: the saving comes from zero low bits, not from the router's values

- **Claim:** In one session per model, random logits rounded to bf16 (`random_bf16`) reproduce the real-logit saving. Real logits with their low 16 bits refilled with random bits (`real_fullbits`) lose it. Our R0–R6 kernels move −2.0% to +2.2% with `real_fullbits`, the same band as the session-to-session noise. At the cap, R3/R4/R5 at 256 MB:
  - `random_bf16`: −9.4% to −12.0% (Granite), −9.1% to −11.7% (OLMoE).
  - `real`: −8.6% to −10.2% (Granite), −9.1% to −11.3% (OLMoE).
  - `real_fullbits`: −0.1% to +0.5% (Granite), −0.9% to +0.9% (OLMoE).
  - Evidence 1 (Granite, `experiments/moe_model/results/bits_granite-3.0-1b-a400m-base.log`; random_bf16 / real / real_fullbits vs random):
    - 256 MB: R5 −12.0 / −10.2 / −0.1% (`experiments/moe_model/results/bits_granite-3.0-1b-a400m-base.log:313`); R4 −9.7 / −10.0 / +0.5% (`:314`); R3 −9.4 / −8.6 / +0.5% (`:316`); R2 −1.8 / −3.9 / +0.5% (`:315`); R6 −2.7 / −3.7 / +0.4% (`:312`).
    - 16 MB: R2 −5.8 / −6.6 / −0.5% (`experiments/moe_model/results/bits_granite-3.0-1b-a400m-base.log:326`); R4 −4.2 / −4.0 / −0.1% (`:325`).
  - Evidence 2 (OLMoE, `experiments/moe_model/results/bits_OLMoE-1B-7B-0924.log`, same columns):
    - 256 MB: R5 −11.7 / −9.1 / −0.9% (`experiments/moe_model/results/bits_OLMoE-1B-7B-0924.log:314`); R4 −10.6 / −11.3 / −0.6% (`:315`); R3 −9.1 / −9.1 / +0.9% (`:316`); R2 −0.5 / −0.8 / +0.7% (`:313`); R6 −1.2 / −1.8 / +0.1% (`:312`).
    - 16 MB: R2 −7.5 / −6.0 / +2.2% (`experiments/moe_model/results/bits_OLMoE-1B-7B-0924.log:323`).
  - Evidence 3 (the mechanism is the same for bf16 and real; raw rows, Granite R5 at 256 MB, run 20261129-183706):
    - random: `experiments/moe_model/results/ladder_random_granite-3.0-1b-a400m-base_20261129-183706.csv:3`, `:18`, `:31` (225.4–232.8 mJ, 1318–1348 MHz, 348–354 W).
    - random_bf16: `experiments/moe_model/results/ladder_random_bf16_granite-3.0-1b-a400m-base_20261129-183706.csv:11`, `:14`, `:32` (201.5–205.2 mJ, 1489–1495 MHz, 347–353 W).
    - real_fullbits: `experiments/moe_model/results/ladder_real_fullbits_granite-3.0-1b-a400m-base_20261129-183706.csv:11`, `:16`, `:34` (228.7–233.0 mJ, 1316–1321 MHz).
    - Uncapped R2 at 16 MB (2520 MHz in every row):
      - random 317.6–319.2 W (`experiments/moe_model/results/ladder_random_granite-3.0-1b-a400m-base_20261129-183706.csv:36`, `:56`, `:65`)
      - random_bf16 297.4–301.8 W (`experiments/moe_model/results/ladder_random_bf16_granite-3.0-1b-a400m-base_20261129-183706.csv:45`, `:56`, `:61`)
      - real 295.0–299.1 W (`experiments/moe_model/results/ladder_real_granite-3.0-1b-a400m-base_20261129-183706.csv:37`, `:54`, `:58`)
      - real_fullbits 308.5–316.9 W (`experiments/moe_model/results/ladder_real_fullbits_granite-3.0-1b-a400m-base_20261129-183706.csv:38`, `:51`, `:59`)
      - Time is 39.0–39.6 µs in all four.
  - Evidence 4 (OLMoE R4 at 256 MB, run 20261129-191652):
    - random: `experiments/moe_model/results/ladder_random_OLMoE-1B-7B-0924_20261129-191652.csv:2`, `:17`, `:34` (244.2–248.9 mJ, 1381–1396 MHz)
    - random_bf16: `experiments/moe_model/results/ladder_random_bf16_OLMoE-1B-7B-0924_20261129-191652.csv:3`, `:22`, `:25` (218.4–222.7 mJ, 1547–1560 MHz)
    - real: `experiments/moe_model/results/ladder_real_OLMoE-1B-7B-0924_20261129-191652.csv:7`, `:19`, `:28` (220.5–220.7 mJ, 1554–1565 MHz)
    - real_fullbits: `experiments/moe_model/results/ladder_real_fullbits_OLMoE-1B-7B-0924_20261129-191652.csv:10`, `:21`, `:32` (247.1–251.9 mJ, 1378–1382 MHz)
  - Evidence 5: R6_fp16_io reads fp16 and gains least: −1.2% to −3.7% with `random_bf16`/`real` at 256 MB (`experiments/moe_model/results/bits_granite-3.0-1b-a400m-base.log:312`, `experiments/moe_model/results/bits_OLMoE-1B-7B-0924.log:312`).
- **Claim (exception):** For PyTorch's logit-then-top-k path the values matter, not only the bits. `real_fullbits` keeps most of its saving:
  - torch_logit_topk_fp16 at 256 MB: −5.9% Granite (`experiments/moe_model/results/bits_granite-3.0-1b-a400m-base.log:317`), −8.7% OLMoE (`experiments/moe_model/results/bits_OLMoE-1B-7B-0924.log:317`).
  - On OLMoE, `random_bf16` (random values with the real mean −1.26) gives −13.2% (`experiments/moe_model/results/bits_OLMoE-1B-7B-0924.log:317`), and `random_scaled` gives −13.8% (`experiments/moe_model/results/ladder_OLMoE-1B-7B-0924.log:241`). The change is in time, not power: −13.0% time vs −0.2% power for random_bf16. This comes from command RL1 with `'real'` replaced by `'random_bf16'` and the session set to `20261129-191652` for OLMoE.

### Transformer layer: Real Llama-2-7B weights vs random weights

- **Claim:** Real Llama-2-7B layer-0 weights (with real token embeddings as input) change layer energy by at most ~3%, always downward: fused prefill -2.5% to -3.1% (with ~3-4% shorter time from higher clocks under the cap), unfused prefill -0.9% to -1.4%, decode -0.5% to -1.2% (within run-to-run spread); co-location gains are unchanged. Random-weight results therefore carry over.
  - Evidence 1 (keb): fused_A10d `experiments/final_results/l40s_keb/layer_1_layer_prefill.csv` random median 6.48537 J (`:3`, `:6`, `:9` as above) vs `experiments/final_results/l40s_keb/layer_2_layer_prefill_llama.csv` real median of `:3` 6.28251, `:6` 6.28214, `:9` 6.22349 = 6.28214 J (-3.1%, no overlap of repeats); time 18561.2 -> 17880.7 µs (-3.7%); sm_mhz_mean random 1154-1157 MHz vs real 1200-1208 MHz (same rows). Unfused 6.97209 -> 6.91136 J (-0.9%, repeats overlap: random `experiments/final_results/l40s_keb/layer_1_layer_prefill.csv:2` 6.96140 vs real `experiments/final_results/l40s_keb/layer_2_layer_prefill_llama.csv:10` 6.96685). Decode D6 `experiments/final_results/l40s_keb/layer_3_layer_decode.csv` median 0.531301 J (`:4`, `:5`, `:8`) vs `experiments/final_results/l40s_keb/layer_4_layer_decode_llama.csv` median of `:4` 0.525981, `:5` 0.528411, `:8` 0.534170 = 0.528411 J (-0.5%, repeats overlap).
  - Evidence 2 (own, same stage): `experiments/final_results/l40s_final/layer_real/results_layer_random.csv:2` prefill 6935.88 mJ (std 20.07) vs `experiments/final_results/l40s_final/layer_real/results_layer_real.csv:2` 6836.09 mJ (std 112.3) (-1.4%); `:5` fused 6355.86 vs 6197.18 mJ (-2.5%); `:8` decode 513.145 vs 506.904 mJ (-1.2%; std 5.18 / 2.81).
  - Evidence 3 (why: GEMMs clock higher at the same power cap with real weights): `experiments/final_results/l40s_final/layer_real/results_kernels_real.csv:3` qkv_gemm 1917.3 mJ at 1147 MHz vs `experiments/final_results/l40s_final/layer_real/results_kernels_random.csv:3` 1958.44 mJ at 1121 MHz; up_gemm `experiments/final_results/l40s_final/layer_real/results_kernels_real.csv:9` 1706.77 mJ at 1143 MHz vs `experiments/final_results/l40s_final/layer_real/results_kernels_random.csv:9` 1788.73 mJ at 1117 MHz; down_gemm `experiments/final_results/l40s_final/layer_real/results_kernels_real.csv:11` 1611.17 mJ at 1227 MHz vs `experiments/final_results/l40s_final/layer_real/results_kernels_random.csv:11` 1704.1 mJ at 1155 MHz.
  - Evidence 4 (co-location unchanged): `experiments/final_results/l40s_final/layer_real/results_mix_real.csv:7` energy_vs_serial 0.826414 (real) vs `experiments/final_results/l40s_final/coloc_new/results_mix_d6.csv:7` 0.827822 (random), both 50% prefill, split_d32.
  - Source of weights: `experiments/final_results/l40s_final/layer_real/meta.txt:2` NousResearch/Llama-2-7b-hf, `:1` F16.

### Conv: input data distribution (same work, different values)

- **Claim:** On identical work, all-zero inputs use 0.73-0.92x the total energy of N(0,1) inputs (median 0.81x over 52 variant x layer pairs) at the same time (median time ratio 1.000), while ReLU-style inputs (half exact zeros) use only 0.95-1.02x (median 0.98x): data-dependent switching power is real but needs mostly-zero data to matter.
  - Evidence 1: C3 28x28 (`experiments/conv/results_dist.csv`): normal `:17` 397.201 us, 98.6585 mJ, 246.933 W; relu `:69` 397.204 us, 94.1973 mJ, 235.734 W; zeros `:121` 397.24 us, 72.1509 mJ, 180.597 W -> 0.955x and 0.731x (the largest zero effect). Weakest: C0 7x7 normal `:38` 535.902, relu `:90` 526.192, zeros `:142` 494.512 mJ -> 0.982x, 0.923x.
  - Evidence 2 (all 52 pairs; run from repo root): `python -c "import pandas as pd;d=pd.read_csv('experiments/conv/results_dist.csv');k=['variant','C','H'];n=d[d.dist=='normal'].set_index(k);r=d[d.dist=='relu'].set_index(k);z=d[d.dist=='zeros'].set_index(k);print(len(n),(r.energy_mJ/n.energy_mJ).describe().round(3).to_dict(),(z.energy_mJ/n.energy_mJ).describe().round(3).to_dict(),(z.time_us/n.time_us).median())"` -> relu median 0.98 (min 0.95, max 1.02), zeros median 0.809 (min 0.731, max 0.923), zeros time ratio median 1.0.
  - Correctness side: `experiments/conv/check_normal.csv` and `experiments/conv/check_relu.csv` (52 rows each, correctness only, no energy) pass on every row; e.g. C0 56x56 max_abs_err 4.56351e-06 (`experiments/conv/check_normal.csv:2`) vs 2.13049e-06 (`experiments/conv/check_relu.csv:2`).

## 13. Batch size, request mix and serving

### Transformer layer: Request mix (share of time in prefill) and how it picks the lever

- **Claim:** Co-location helps most when prefill and decode work are balanced (-15% at 50% prefill time) and little at the extremes (-2.7% at 10%, -4.4% at 90%); for decode-heavy mixes a clock lock alone saves far more (-16.9% at 10%), and once co-located a clock lock adds nothing (own harness, fixed work, default / 1500 / 1200 MHz, same layer counts at every clock).
  - Evidence 1 (`experiments/transformer_layer/results/results_mix.csv`, energy vs serial at default clock): 10% prefill: `:2` serial 876.264 J; best co-location `:8` split_d64 852.735 J (-2.7%); `:4` split_d16 959.498 J (+9.5%, wrong split); `:72` serial at 1200 MHz 727.78 J (-16.9%). 25%: `:9` serial 921.839; `:14` split_d48 835.39 (-9.4%); `:79` serial@1200 790.605 (-14.2%); `:85` split_d64@1200 762.077 (-17.3%). 50%: `:16` serial 950.119; `:20` split_d32 807.118 (-15.1%); `:51` serial@1500 882.423 (-7.1%); `:86` serial@1200 886.427 (-6.7%); `:90` split_d32@1200 805.326 (-15.2%). 75%: `:23` serial 1022.5; `:26` split_d24 907.957 (-11.2%); `:93` serial@1200 968.684 (-5.3%). 90%: `:30` serial 1029.29; `:33` split_d24 984.077 (-4.4%); `:65` serial@1500 1047.48 (+1.8%); `:100` serial@1200 1041.65 (+1.2%); `:36` split_d64 1054.82 (+2.5%). These are the numbers hard-coded in `experiments/eval2_figures/make_figs.py` (mix.png).
  - Evidence 2 (final own-harness run, D6, default clock): `experiments/final_results/l40s_final/dyn_split/results_mix_calib.csv` energy_vs_serial for split_d32: `:4` 0.966525 (10%), `:8` 0.898831 (25%), `:12` 0.814372 (50%), `:16` 0.929118 (75%), `:20` 0.981572 (90%).
  - Evidence 3 (keb, smaller but same shape): ~75% prefill `experiments/final_results/l40s_keb/coloc_1_coloc.csv` serial_D6 median of `:4` 8.48435, `:12` 8.50280, `:19` 8.48087 = 8.48435 J vs split_d24_D6 median of `:7` 8.38825, `:11` 8.38681, `:15` 8.38454 = 8.38681 J (-1.1%); ~25% prefill `experiments/final_results/l40s_keb/coloc_3_coloc.csv` serial_D6 median of `:4` 23.6296, `:12` 23.6388, `:19` 23.5257 = 23.6296 J vs split_d48_D6 median of `:6` 22.9419, `:8` 22.9879, `:16` 22.8982 = 22.9419 J (-2.9%); ~50% is -6.4% (previous lever).
  - Evidence 4 (clock lock on top of co-location adds nothing): own `experiments/transformer_layer/results/results_mix.csv:20` split_d32 default 807.118 J vs `:90` split_d32 @1200 MHz 805.326 J (-0.2%); keb `experiments/final_results/l40s_keb/coloc_clk_1_coloc_clk.csv` split_d32 default median of `:3` 10.4551, `:5` 10.6934, `:6` 10.6986 = 10.6934 J vs @1200 MHz median of `:20` 10.9010, `:23` 10.8847, `:25` 10.8951 = 10.8951 J (+1.9%).
  - Batch size: not varied in any layer file (prefill fixed at 4x2048, decode at 16 sequences x KV 4096); only the prefill/decode mix was varied.

### Decode: KV length and batch size

- **Claim:** Decode energy is close to linear in KV length from 4k to 32k. Per 1k cached tokens, D4 costs 28.0–28.9 mJ (3.2% spread) and D7 costs 14.3–15.1 mJ (5.4% spread; keb, B=16). The short L=4k call is the most expensive per token. Batching helps per sequence: at L=32k one sequence costs 64.6 mJ at B=1 vs 52.6 mJ per sequence at B=16 (+23%, own Oct, D4).
  - Evidence 1 (keb D4): `experiments/final_results/l40s_keb/decode.log:106` 115.712 mJ (L=4k), `:53` 448.596 (16k), `:154` 901.679 (32k), giving 28.93 / 28.04 / 28.18 mJ per 1k tokens. D7: `:102` 60.422, `:50` 230.492, `:150` 458.672, giving 15.11 / 14.41 / 14.33.
  - Evidence 2 (own Oct, D4, L=32768): B=1 `experiments/energy_knobs_decode/results/results_decode.csv:37` 179.154 µs / 64.6357 mJ and `:108` 179.127 µs / 64.6397 mJ, vs B=16 `:21` 2581.76 µs / 839.201 mJ and `:92` 2582.21 µs / 843.816 mJ. Mean ÷16 = 52.59 mJ and 161.4 µs per sequence, so B=1 is +22.9% energy and +11.0% time per sequence. B=1 runs at 749 GB/s vs 832 GB/s.

### MoE model: Serving: clock, phase and request mix (eager HF `model.generate`, 3 rounds, medians)

- **Claim:** A single 1800 MHz lock is the best setting in 5 of 6 (model, mix) cases. It saves 13.2–16.1% energy per request batch for 7.0–15.9% more latency. 900 MHz saves nothing (−4.5% to +6.3%) and costs 42.9–68.0% latency. The exception is OLMoE's prompt mix (16×2048×16): 1800/900 at −10.1% and 1200 at −9.4% edge out 1800 at −8.5%, which is inside that mix's noise (below).
  - Evidence 1 (Granite, `experiments/moe_model/results/serve_granite-3.0-1b-a400m-base.log`; energy / latency vs default):
    - prompt: 1800 −16.1% / +7.0% (`experiments/moe_model/results/serve_granite-3.0-1b-a400m-base.log:80`); 900 +0.6% / +45.3% (`:83`)
    - chat: 1800 −13.2% / +11.9% (`experiments/moe_model/results/serve_granite-3.0-1b-a400m-base.log:87`); 900 +6.3% / +68.0% (`:90`)
    - gen: 1800 −16.1% / +8.3% (`experiments/moe_model/results/serve_granite-3.0-1b-a400m-base.log:94`); 900 +2.6% / +63.3% (`:97`)
  - Evidence 2 (OLMoE, `experiments/moe_model/results/serve_OLMoE-1B-7B-0924.log`, same columns):
    - prompt: 1800 −8.5% / +6.8% (`experiments/moe_model/results/serve_OLMoE-1B-7B-0924.log:80`); 1200 −9.4% / +23.5% (`:82`); 900 −4.5% / +42.9% (`:83`); 1800/900 −10.1% / +19.7% (`:84`)
    - chat: 1800 −14.9% / +13.5% (`experiments/moe_model/results/serve_OLMoE-1B-7B-0924.log:87`); 900 −2.8% / +58.0% (`:90`)
    - gen: 1800 −14.0% / +15.9% (`experiments/moe_model/results/serve_OLMoE-1B-7B-0924.log:94`); 900 +0.6% / +66.2% (`:97`)
  - Evidence 3 (switching the clock between phases costs about 0.1 s per request, and 1800/900 never beats 1800 except OLMoE prompt): switch time 0.100–0.105 s in `experiments/moe_model/results/serve_granite-3.0-1b-a400m-base.log:84`, `:91`, `:98` (0.102 / 0.100 / 0.103) and `experiments/moe_model/results/serve_OLMoE-1B-7B-0924.log:84`, `:91`, `:98` (0.100 / 0.105 / 0.100). Granite 1800/900 is −8.7% / +5.3% / +2.0% (lines 84 / 91 / 98) vs 1800 at −16.1% / −13.2% / −16.1%.
- **Claim:** Decode costs about 26–30× more energy per token than prefill at batch 32. Per generated token it costs about 2.4× more at batch 16 (prompt mix, P=2048) than at batch 32 (chat, P=512), at default clocks. This compares mixes, so batch size is confounded with prompt length and generation length.
  - Evidence (log summary columns "J per prompt token" and "J per generated token", default row):

    | Model | Mix (B×P×G) | Per prompt token | Per generated token | Line |
    |---|---|---:|---:|---|
    | Granite | prompt 16×2048×16 | 4.459 mJ | 258.38 mJ | `experiments/moe_model/results/serve_granite-3.0-1b-a400m-base.log:79` |
    | Granite | chat 32×512×128 | 3.658 mJ | 110.10 mJ | `experiments/moe_model/results/serve_granite-3.0-1b-a400m-base.log:86` |
    | Granite | gen 32×128×512 | 3.991 mJ | 103.75 mJ | `experiments/moe_model/results/serve_granite-3.0-1b-a400m-base.log:93` |
    | OLMoE | prompt | 8.782 mJ | 654.83 mJ | `experiments/moe_model/results/serve_OLMoE-1B-7B-0924.log:79` |
    | OLMoE | chat | 8.886 mJ | 268.86 mJ | `experiments/moe_model/results/serve_OLMoE-1B-7B-0924.log:86` |
    | OLMoE | gen | 8.362 mJ | 238.57 mJ | `experiments/moe_model/results/serve_OLMoE-1B-7B-0924.log:93` |

    Derived ratios:
    - decode/prefill per token: 110.10/3.658 = 30.1× and 103.75/3.991 = 26.0× (Granite); 30.3× and 28.5× (OLMoE)
    - batch 16 over batch 32 per generated token: 258.38/110.10 = 2.35× (Granite), 654.83/268.86 = 2.44× (OLMoE)
  - Condition: prefill runs at the cap at default clocks and decode does not. Granite chat prefill: 307.4 / 304.2 / 342.1 W, capped=1.0 (`experiments/moe_model/results/serve_granite-3.0-1b-a400m-base_20261129-155633.csv:24`, `:58`, `:116`). Decode: 182.2 / 180.5 / 188.1 W, capped=0.2 (`:25`, `:59`, `:117`).

## 14. Routing's share of a real model

### MoE model: Routing's share of a real MoE model (one forward pass, the middle MoE layer × layer count)

- **Claim:** Routing (top-k + softmax) is under 1% of a forward pass on both models: 0.18–0.95% with the cheapest PyTorch path, 0.035–0.31% with our best kernel. Swapping it saves at most 0.64% of model energy. The MoE blocks are 51.9–75.1%. Our kernels are 5.06–5.63× cheaper than PyTorch's cheapest path in prefill (16,384 tokens) and 3.11–3.14× in decode (32 tokens).
  - Evidence 1 (logs, the script's summary):
    - Granite, `experiments/moe_model/results/routing_granite-3.0-1b-a400m-base.log`:
      - prefill: blocks 75.1%, routing 0.36% (torch_logit_topk_fp16) vs 0.06% (R6), saving 0.30% (line 31)
      - decode: blocks 51.9%, 0.95% vs 0.31%, saving 0.64% (line 32)
    - OLMoE, `experiments/moe_model/results/routing_OLMoE-1B-7B-0924.log`:
      - prefill: blocks 60.8%, 0.18% vs 0.04% (R5), saving 0.14% (line 31)
      - decode: blocks 67.9%, 0.26% vs 0.08%, saving 0.18% (line 32)
  - Evidence 2 (raw energies; `experiments/moe_model/results/routing_share_granite-3.0-1b-a400m-base_20261129-160607.csv`, same line numbers in the OLMoE file):
    - Granite model: 63.740 J prefill (line 2), 3.4902 J decode (line 3).
    - Granite MoE block: 1.9958 J prefill (line 4), 75.43 mJ decode (line 13).
    - Granite routing, prefill: torch_logit_topk_fp16 9.6526 mJ (line 10), R6 1.7139 mJ (line 12). Decode: torch_logit_topk 1.3800 mJ (line 18), R6 0.4442 mJ (line 21).
    - OLMoE (`experiments/moe_model/results/routing_share_OLMoE-1B-7B-0924_20261129-165127.csv`): model 145.18 J / 8.6923 J (`:2` / `:3`); torch_logit_topk_fp16 16.2726 mJ (line `:10`) vs R5 3.2168 mJ (line `:11`); decode 1.4348 mJ (line `:18`) vs R6 0.4572 mJ (line `:21`).
    - Recompute: `python -c "import pandas as pd,glob;[print(f[-28:],ph,round(100*g[g.part=='block'].energy_j.min()*g.moe_layers.iloc[0]/g[g.part=='model'].energy_j.iloc[0],1),round(100*g[g.part.str.startswith('routing:torch')].energy_j.min()*g.moe_layers.iloc[0]/g[g.part=='model'].energy_j.iloc[0],3),round(100*g[g.part.str.startswith('routing:R')].energy_j.min()*g.moe_layers.iloc[0]/g[g.part=='model'].energy_j.iloc[0],3),round(g[g.part.str.startswith('routing:torch')].energy_j.min()/g[g.part.str.startswith('routing:R')].energy_j.min(),2)) for f in sorted(glob.glob('experiments/moe_model/results/routing_share_*.csv')) for ph,g in pd.read_csv(f).groupby('phase')]"`
  - Condition: eager Hugging Face, prefill 32×512 tokens, decode one step at batch 32. Each part was measured alone, so shares need not add to 100%.

## 15. Temperature and heat soak

### Row ops: Temperature / heat soak

- **Claim:** At a locked 1500 MHz, heating the GPU from 34 to 65 °C raised power by 0.89 W/°C and energy per call by 0.37%/°C (+9.5% over the range) with time per call flat; so a ~20 °C difference is worth ~7% energy for the same kernel.
  - Evidence 1: `results/NVIDIA_L40S/check_temperature.txt:2` (softmax 16384×4096 fp32, SM clock locked at 1500 MHz), `:8` (163 of 163 windows clean), `:11` (34 °C: 227.2 W, 709.9 µs, 161.29 mJ), `:39` (65 °C: 248.8 W, 710.0 µs, 176.61 mJ → 176.61/161.29 − 1 = +9.5%), `:41`–`:44` (+0.89 W per degree, +0.37% energy per degree, +0.00% time per degree).
  - Evidence 2 (the main runs started hot): `temp_c_start` ranges 65–76 °C in `results/NVIDIA_L40S/softmax_dram.csv`, 57–77 °C in `results/NVIDIA_L40S/softmax_l2.csv`, 72–78 °C in `results/NVIDIA_L40S/moe_dram.csv` (`python -c "import pandas as pd; [print(f, (lambda d: (d.temp_c_start.min(), d.temp_c_start.max()))(pd.read_csv('results/NVIDIA_L40S/'+f+'.csv').pipe(lambda d: d[d.status=='ok']))) for f in ['softmax_dram','softmax_l2','layernorm_dram','layernorm_l2','moe_dram','moe_l2']]"`); each shape was preceded by a heat soak (`results/logs/moe_run.log:10` "heat soak: 58 -> 74 C in 80 s (levelled off)").

### Transformer layer: Temperature / heat soak

- **Claim:** Temperature measurably raises layer energy even without thermal throttling: at a fixed 2520 MHz and identical time, decode-layer energy rose 6.3% as the GPU warmed from 51 C to 61 C, and the decode layer cost ~12-14% more when heat-soaked (72-73 C) than at 51-58 C; under the power cap prefill energy rose 3.2% across a 67->70 C warm-up. Heat soak to ~73-75 C before each stage is therefore required for comparable numbers.
  - Evidence 1 (same session, consecutive repeats): `experiments/final_results/l40s_keb/layer_clk_1_layer_clk.csv:2` D4 0.471449 J, 272.3 W, temp_c_start 51; `:7` 0.485482 J, 280.4 W, 57 C; `:10` 0.501006 J, 289.4 W, 61 C; time 1731.1 µs in all three (+6.3% from `:2` to `:10`). D7 `:3` 0.315467 J at 53 C -> `:6` 0.321011 J at 57 C -> `:9` 0.328134 J at 60 C (+4.0%). The soak before these rows stopped at its time limit at 50 C (`experiments/final_results/l40s_keb/layer_clk.log:10`).
  - Evidence 2 (cross-stage, same keb harness): heat-soaked decode layer `experiments/final_results/l40s_keb/layer_3_layer_decode.csv` D4 median 0.536024 J (72-73 C, `:2`, `:7`, `:10`) vs 0.471449 J at 51 C (`experiments/final_results/l40s_keb/layer_clk_1_layer_clk.csv:2`) = +13.7%; D6 0.531301 J (72-73 C) vs 0.473816 J (54-58 C median) = +12.1%. Different window lengths (`--window 5` for layer_clk, `experiments/final_results/l40s_keb/layer_clk.log:1`), so treat as indicative.
  - Evidence 3 (prefill, power-capped): `experiments/final_results/l40s_keb/layer_clk_2_layer_clk.csv:2` 6.81987 J at 67 C, `:3` 6.93178 J at 68 C, `:4` 7.03552 J at 70 C (+3.2%). Co-location 1x12: `experiments/final_results/l40s_keb/coloc_clk_1_coloc_clk.csv` default rows at 59-68 C give serial 11.5506 J and split 10.6934 J (medians above) vs heat-soaked `experiments/final_results/l40s_keb/coloc_2_coloc.csv` (71-75 C) 11.8348 J and 11.0745 J (+2.5% / +3.6%).
  - Evidence 4 (own-harness run temperatures, busy samples only): layer_fused 61/72/77 C (min/median/max), coloc_new 65/73/77, layer_real 61/72/77, coloc_tail 64/73/78, layer_clk 37/63/76 (not soaked). Command:
    `python -c "import pandas as pd;d=pd.read_csv('experiments/final_results/l40s_final/gpu_trace.csv',skipinitialspace=True);d.columns=[c.strip() for c in d.columns];d['t']=d.timestamp.str.slice(11,19);b=d[d['utilization.gpu']>50];[print(n,len(s),s['temperature.gpu'].min(),s['temperature.gpu'].median(),s['temperature.gpu'].max()) for n,a,z in [('layer_fused','07:52:50','08:00:54'),('coloc_new','08:02:09','08:07:58'),('layer_real','08:21:17','08:29:25'),('coloc_tail','08:37:24','08:41:45'),('layer_clk','08:47:08','08:55:13')] for s in [b[(b.t>=a)&(b.t<z)]]]"`
    (stage windows from `experiments/final_results/l40s_final/run.log`; soak results in `experiments/final_results/l40s_final/soak.log:4` to `:10`).

### RTX PRO 5000: cold vs hot GPU

- **Claim:** The same kernel run on a hot RTX (74-81 C) uses 2.8-7.5% more total energy than on a cool one (45-54 C); for power-capped attention the hot GPU also runs slower (lower clock under the same 300 W), while for the memory-bound row ops the time is unchanged and only power rises. Net energy shows the opposite sign because the idle power measured hot is higher.
  - Evidence 1: A9 attention N=4096: cold `results/RTX_5000/attention_layer_softmax_runs/coldhot/attn_cold.csv:2` 45 C, 3672.09 us, 1105.93 mJ (std 30.1067), 300.565 W, 2015 MHz, idle 44.114 W, net 943.939; hot `results/RTX_5000/attention_layer_softmax_runs/coldhot/attn_hot.csv:2` 81 C, 3830.62 us, 1170.47 mJ (std 29.769), 305.004 W, 1910 MHz, idle 77.1983 W, net 874.748 -> total +5.8%, time +4.3%, net -7.3%.
  - Evidence 2: softmax 16384x4096: cold `results/RTX_5000/attention_layer_softmax_runs/coldhot/rows_cold.csv:2` 54 C, 286.683 us, 87.9413 mJ (std 0.660997), 306.755 W vs hot `results/RTX_5000/attention_layer_softmax_runs/coldhot/rows_hot.csv:2` 74 C, 287.526 us, 94.5129 mJ (std 1.02608), 328.711 W (+7.5% at the same time). LayerNorm: `results/RTX_5000/attention_layer_softmax_runs/coldhot/rows_cold.csv:3` 81.4977 mJ, 251.456 us vs `results/RTX_5000/attention_layer_softmax_runs/coldhot/rows_hot.csv:3` 83.8015 mJ, 251.73 us (+2.8%). Decode D4 B=16 Hkv=8 L=16384: `results/RTX_5000/attention_layer_softmax_runs/coldhot/decode_cold.csv:2` 54 C, 984.516 us, 308.746 mJ vs `results/RTX_5000/attention_layer_softmax_runs/coldhot/decode_hot.csv:2` 75 C, 1007.8 us, 319.476 mJ (+3.5%; net 260.555 -> 252.512).
  - Conditions: cooled to 45 C and soaked between runs (`results/RTX_5000/attention_layer_softmax_runs/soak.log:8`-`:12`); 3 trials per row. The attention difference (+64.5 mJ) is about 2 trial standard deviations, so it is the weakest of the four.

## 16. Launch overhead and CUDA graphs

Every row-op measurement replays the kernel from CUDA graphs; no run with graphs off exists, so only the size of the launch overhead is measured, not the effect of graphs.

### Row ops: launch overhead

- **Claim:** Launch overhead is negligible: host time per call is at most 0.15% of GPU time per call in all 4970 ok rows, no row is flagged `launch_bound` (or `GpuIdle`, `other_gpu_processes`), and every row was replayed from CUDA graphs (`graph_calls` 1–249). No `--no-graph` run exists, so the graph-vs-no-graph effect is not measured.
  - Evidence: `python -c "import pandas as pd,glob; fs=[f for f in sorted(glob.glob('results/NVIDIA_L40S/[slm]*.csv')) if not f.endswith('_low.csv')]; d=pd.concat([pd.read_csv(f) for f in fs]); d=d[d.status=='ok']; fl=d['flags'].fillna(''); print(len(d), (d.host_s_per_call/d.time_per_call_s).max(), fl.str.contains('launch_bound').sum(), fl.str.contains('GpuIdle').sum(), fl.str.contains('other_gpu').sum(), d.graph_calls.min(), d.graph_calls.max())"` → `4970 0.001456… 0 0 0 1.0 249.0` (rows, max host/GPU time ratio, launch_bound, GpuIdle, other_gpu_processes, min/max graph_calls); max at `results/NVIDIA_L40S/moe_clocks_e8.csv:388` (torch 524288×8 at 1500 MHz: `results/NVIDIA_L40S/moe_clocks_e8.csv:388` 1334, `:398` 1334, `:415` 1334, `:429` 1334, `:440` 1334 (median **1334 µs**)).
  - The below-900 MHz files (`*_low.csv`) are left out of that command and checked on their own. Their 693 row-op and decode rows have a largest host/GPU time ratio of 0.00145 and no `launch_bound` flag: `python -c "import pandas as pd,glob;d=pd.concat([pd.read_csv(f) for f in sorted(glob.glob('results/NVIDIA_L40S/*_low.csv')) if 'layer_decode' not in f]);print(len(d),(d.host_s_per_call/d.time_per_call_s).max(),d['flags'].fillna('').str.contains('launch_bound').sum())"`. The decode-layer file's 24 `launch_bound` rows at 600–1200 MHz are a probe artefact (*Below-900 MHz sweep: caveats*).

## 17. GPU generation (L40S vs RTX PRO 5000)

### GPU generation: energy per call, L40S vs RTX PRO 5000 (kernel-energy-bench sweeps)

- **Claim:** With both GPUs unlocked and mostly at their power caps, the RTX PRO 5000 uses a median 0.65x the L40S's energy per call for DRAM-bound softmax (42 configs) and 0.81x for DRAM-bound MoE routing (44), but about the same for L2-resident runs (softmax 0.98x, MoE 0.96x); its median power is 0.86-0.88x the L40S's (about 300 W vs 350 W, 300/350 = 0.857), so the energy ratio is mostly the time ratio times the cap ratio.
  - Evidence 1 (all configs; run from repo root, prints n and median / min / max of RTX/L40S per-config medians): `for w in softmax_dram softmax_l2 moe_dram moe_l2; do python -c "import pandas as pd;w='$w';k=['variant','dtype','M','N'];c=['energy_per_call_j','time_per_call_s','avg_power_w'];a=pd.read_csv('results/RTX_5000/bench_csv/'+w+'.csv');b=pd.read_csv('results/NVIDIA_L40S/'+w+'.csv');a=a[a.status=='ok'].groupby(k)[c].median();b=b[b.status=='ok'].groupby(k)[c].median();r=(a/b).dropna();print(w,len(r),r.median().round(3).to_dict(),'min',r.min().round(3).to_dict(),'max',r.max().round(3).to_dict())"; done` -> energy / time / power medians: softmax_dram 42 configs 0.652 / 0.704 / 0.877; softmax_l2 42: 0.979 / 1.146 / 0.861; moe_dram 44: 0.811 / 0.946 / 0.858; moe_l2 44: 0.956 / 1.114 / 0.858. (RTX: 3 repeats per config; L40S: 5.)
  - Evidence 2 (DRAM-bound example, softmax S7_fastmath fp32 65536x1024): RTX `results/RTX_5000/bench_csv/softmax_dram.csv:3` 0.1451009 J, `:18` 0.1450034 J, `:31` 0.1449912 J (median 0.14500 J; 484 us; 299.6-299.8 W; SwPowerCap) vs L40S `results/NVIDIA_L40S/softmax_dram.csv:3` 0.2454549, `:18` 0.2454896, `:31` 0.2456508, `:42` 0.2456722, `:53` 0.2454998 J (median 0.24550 J; 703 us; 349.0-349.3 W) -> 0.591x energy, 0.688x time.
  - Evidence 3 (where RTX is worse, L2-resident, short call): torch_fp16 softmax 128x32768: RTX `results/RTX_5000/bench_csv/softmax_l2.csv:104` 0.0042913, `:117` 0.0042465, `:129` 0.0042495 J (median 0.0042495 J, ~14.1 us) vs L40S `results/NVIDIA_L40S/softmax_l2.csv:173` 0.0031076, `:179` 0.0030750, `:192` 0.0030744, `:198` 0.0030712, `:209` 0.0031076 J (median 0.0030750 J, ~8.8 us) -> 1.38x energy, 1.60x time.
  - Evidence 4 (largest RTX win): MoE R2_reg_topk fp32 262144x256 (DRAM): RTX `results/RTX_5000/bench_csv/moe_dram.csv:107` 0.1799373, `:119` 0.1782261, `:130` 0.1782245 J (median 0.17823 J, 595 us) vs L40S `results/NVIDIA_L40S/moe_dram.csv:174` 0.4129939, `:178` 0.4139360, `:190` 0.4110484, `:200` 0.4138393, `:221` 0.4038752 J (median 0.41299 J, 1219 us) -> 0.43x energy, 0.49x time.

### GPU generation: does the energy ranking of variants hold?

- **Claim:** Mostly yes: across the 32 (workload, dtype, shape) groups of the bench sweeps the most energy-efficient variant is the same on both GPUs in 24; where it differs, the L40S's winner costs at most 8.6% more on the RTX, except one fp16 softmax shape where it costs 1.61x. The attention ladder ranks A9 lowest-energy on both GPUs at every tested shape (rank correlation 0.976-1.0).
  - Evidence 1 (bench; run from repo root): `python -c "import pandas as pd;k=['variant','dtype','M','N'];c='energy_per_call_j';o=[];exec(\"for w in ['softmax_dram','softmax_l2','moe_dram','moe_l2']:\n a=pd.read_csv('results/RTX_5000/bench_csv/'+w+'.csv');b=pd.read_csv('results/NVIDIA_L40S/'+w+'.csv');m=a[a.status=='ok'].groupby(k)[c].median().to_frame('r').join(b[b.status=='ok'].groupby(k)[c].median().to_frame('l')).reset_index()\n for g,x in m.groupby(['dtype','M','N']):o.append((w,)+g+(x.r.corr(x.l,method='spearman'),x.loc[x.r.idxmin(),'variant']==x.loc[x.l.idxmin(),'variant'],x.set_index('variant').r[x.loc[x.l.idxmin(),'variant']]/x.r.min()))\");d=pd.DataFrame(o,columns=['w','dt','M','N','rho','same','pen']);print(len(d),d.same.sum(),d.pen.sort_values().tail(3).round(3).tolist(),d[d.dt=='float32'].rho.median().round(3),d[d.dt=='float32'].rho.min().round(3))"` -> 32 groups, 24 same winner; largest penalties 1.052, 1.086, 1.607; fp32 rank correlation median 0.951, min 0.600 (the min is DRAM-bound softmax 65536x1024 where several kernels tie at the bandwidth floor).
  - Evidence 2 (the 1.61x exception, softmax_dram fp16 16384x4096): RTX torch_fp16 `results/RTX_5000/bench_csv/softmax_dram.csv:35` 0.117188, `:54` 0.117275, `:64` 0.117239 J (~392 us) vs our S8_fp16_io `:41` 0.072922, `:55` 0.072946, `:66` 0.072941 J (~243 us); on the L40S torch_fp16 wins: `results/NVIDIA_L40S/softmax_dram.csv:62` 0.115095, `:78` 0.116236, `:87` 0.116219, `:93` 0.116199, `:104` 0.116223 J vs S8 `:65` 0.121149, `:77` 0.121070, `:85` 0.121050, `:92` 0.119938, `:110` 0.121058 J. All rows at the power cap (SwPowerCap), so the flip is a time flip: torch's fp16 softmax is 1.6x slower on Blackwell at this one shape only (its other three shapes take 236-245 us, e.g. `results/RTX_5000/bench_csv/softmax_dram.csv:4`).
  - Evidence 3 (attention ladder A0-A9, B=4 H=32 D=64, fp16; RTX `results/RTX_5000/attention_layer_softmax_runs/attention/results.csv` vs L40S `experiments/attention/results/results.csv`, A3/A4 at block 128 on both; run from repo root): `python -c "import pandas as pd;a=pd.read_csv('results/RTX_5000/attention_layer_softmax_runs/attention/results.csv');b=pd.read_csv('experiments/attention/results/results.csv');b=b[~(b.variant.isin(['A3_fused_row','A4_fused_tiled'])&(b.block==64))];k=['variant','N','causal'];m=a.groupby(k).energy_mJ.median().to_frame('r').join(b.groupby(k).energy_mJ.median().to_frame('l'),how='inner').reset_index();print([(g,round(x.r.corr(x.l,method='spearman'),3),x.loc[x.r.idxmin(),'variant'],x.loc[x.l.idxmin(),'variant']) for g,x in m.groupby(['N','causal'])])"` -> N=1024 0.976, 2048 1.0, 4096 1.0, 4096 causal 1.0, 8192 0.988; A9_exp2_sync lowest on both everywhere. E.g. N=4096 non-causal A9: RTX `results/RTX_5000/attention_layer_softmax_runs/attention/results.csv:31` 1139.36 mJ vs L40S `experiments/attention/results/results.csv:115` 1460.73 mJ.
  - Evidence 4 (decode ladder D0-D4, B=16 Hq=32 Hkv=8): order of energy is D4 < D3/D2 < D1 < D0 on both GPUs at L = 1024-32768 (D2 and D3 swap places between GPUs at some L), e.g. L=16384 RTX `results/RTX_5000/attention_layer_softmax_runs/decode/results_decode.csv:12` D0 1249.27, `:13` D1 570.713, `:14` D2 392.177, `:15` D3 387.358, `:16` D4 320.669 mJ; L40S `experiments/energy_knobs_decode/results/results_decode.csv:12` 1418.02, `:13` 635.23, `:14` 470.394, `:15` 456.191, `:16` 434.76 mJ. Where the winner differs (Hkv=32, no GQA, nsplit 1) D2/D3/D4 do the same work and tie within 1.5% on the RTX (L=16384: `results/RTX_5000/attention_layer_softmax_runs/decode/results_decode.csv:29` 1024.74, `:30` 1023.35, `:31` 1009.36 mJ).
  - When it doesn't hold: the two production attention backends (B=4 H=32 D=64 fp16, non-causal) swap. L40S: flash uses 15-23% more energy than cuDNN SDPA at every N (`experiments/attention/results/results_torch.csv:7` 64.1724 vs `:8` 78.7197; `:12` 273.291 vs `:13` 327.185; `:17` 1041.05 vs `:18` 1201.03; `:22` 3994.22 vs `:23` 4662.44 mJ). RTX: cuDNN uses 3.1-4.5% more than flash at N >= 2048 (`results/RTX_5000/attention_layer_softmax_runs/attention/results_torch.csv:6` cudnn 255.06 vs `:7` flash 245.437; `:10` 980.679 vs `:11` 938.38; `:14` 3740.61 vs `:15` 3628.16 mJ) while flash uses 6.6% more at N=1024 (`:2` 58.8317 vs `:3` 62.7102). These RTX gaps are near the noise of 3-trial rows.

### GPU generation: attention ladder kernels individually

- **Claim:** At the same shape (B=4 H=32 D=64 fp16), the RTX uses 0.70-0.87x the L40S's energy for the tensor-core kernels A6-A9 and 0.64-0.79x for the unfused A1/A2, but 1.01-1.15x for the CUDA-core fused-row kernel A3 and 1.06-1.21x for the WMMA kernel A5 (median over 50 variant x shape pairs 0.81x).
  - Evidence 1 (per-variant min/max of RTX/L40S over N = 1024, 2048, 4096, 8192 and 4096 causal; run from repo root): `python -c "import pandas as pd;a=pd.read_csv('results/RTX_5000/attention_layer_softmax_runs/attention/results.csv');b=pd.read_csv('experiments/attention/results/results.csv');b=b[~(b.variant.isin(['A3_fused_row','A4_fused_tiled'])&(b.block==64))];k=['variant','N','causal'];m=a.groupby(k).energy_mJ.median().to_frame('r').join(b.groupby(k).energy_mJ.median().to_frame('l'),how='inner');m['x']=m.r/m.l;print(len(m),m.x.median().round(3));print(m.groupby('variant').x.agg(['min','max']).round(3))"` -> 50 pairs, median 0.807; A1 0.638-0.691, A2 0.703-0.794, A3 1.015-1.149, A4 0.950-1.046, A5 1.062-1.209, A6 0.730-0.801, A7 0.702-0.818, A8 0.735-0.848, A9 0.738-0.870, A0 0.871-0.952. (L40S causal N=4096 has two runs; the command takes their median.)
  - Evidence 2 (A3, N=4096 non-causal): RTX `results/RTX_5000/attention_layer_softmax_runs/attention/results.csv:25` 65531.1 us, 17903 mJ, 272.67 W, sm 2567 MHz, throttle 0 vs L40S `experiments/attention/results/results.csv:39` 44874.9 us, 15632 mJ, 346.756 W, throttle 4 -> RTX 1.46x slower, 1.15x energy, not power-capped. A1 at N=2048: RTX `results/RTX_5000/attention_layer_softmax_runs/attention/results.csv:13` 20794.5 us, 6355.68 mJ vs L40S `experiments/attention/results/results.csv:25` 29386.3 us, 9965.61 mJ (0.64x energy).
  - Why (partial, counters at default clocks, not comparable in time): A3 reaches `sm_pct` 48.24 on RTX (`results/RTX_5000/attention_layer_softmax_runs/ncu/ncu_metrics_pro5000.csv:3`) vs 81.3 on L40S (`experiments/attention/results/ncu_metrics.csv:14`) with the same `warps_active_pct` (24.47 vs 24.21) and registers per thread (165 vs 166), i.e. the same occupancy but a less busy SM on the RTX. The counters collected don't show the cause, and they don't explain A5.

### GPU generation: decode, transformer layer and row ops

- **Claim:** For the serving-path kernels the RTX uses 0.65-0.84x the L40S's energy at the same shape: decode ladder median 0.835x (36 configs), full transformer layer 0.669x (prefill) and 0.744x (decode), and the row ops softmax 0.69x, LayerNorm 0.65x, copy 0.70x. For decode the RTX uses less energy in 35 of 36 configs even though it is slower in 15 of them (up to 1.30x), because it draws less power; the one exception is D4 at B=16, L=1024 (1.005x).
  - Evidence 1 (layer; same 11-kernel prefill and 10-kernel decode with identical flops and bytes per kernel on both GPUs, check from repo root: `python -c "import pandas as pd;a=pd.read_csv('results/RTX_5000/attention_layer_softmax_runs/layer/results_block_kernels.csv');b=pd.read_csv('experiments/transformer_layer/results/results_block_kernels.csv');a=a[a.mech=='native'];b=b[(b.mech=='native')&(b.lock_mhz==0)];m=a.merge(b,on=['phase','idx','step']);print(len(m),(m.flops_x==m.flops_y).all(),(m.bytes_x==m.bytes_y).all())"` -> 21 True True): RTX `results/RTX_5000/attention_layer_softmax_runs/layer/results_block.csv:2` prefill native 15638.7 us, 4675.19 mJ, 298.95 W, throttle 4; `:9` decode native 1214.99 us, 362.668 mJ, 298.494 W, throttle 4. L40S `experiments/transformer_layer/results/results_block.csv:2` prefill native 19889 us, 6987.84 mJ, 351.341 W, throttle 4; `:9` decode native 1731.3 us, 487.519 mJ, 281.592 W, throttle 0 -> prefill 0.669x energy / 0.786x time; decode 0.744x / 0.702x.
  - Evidence 2 (row ops, 16384x4096, `bytes_min` 268435456 B, native launch): softmax RTX `results/RTX_5000/attention_layer_softmax_runs/rows/results_sm.csv:12` 289.167 us, 94.1819 mJ vs L40S `experiments/energy_knobs_decode/results/results_sm.csv:14` 422.2 us, 135.536 mJ and `:122` 422.22 us, 136.732 mJ (0.69x); LayerNorm RTX `results/RTX_5000/attention_layer_softmax_runs/rows/results_sm.csv:22` 252.45 us, 83.8128 mJ vs L40S `experiments/energy_knobs_decode/results/results_sm.csv:26` 129.755 mJ and `:134` 129.206 mJ (0.65x); copy RTX `results/RTX_5000/attention_layer_softmax_runs/rows/results_sm.csv:2` 247.239 us, 75.7895 mJ, 1085.73 GB/s vs L40S `experiments/energy_knobs_decode/results/results_sm.csv:2` 359.319 us, 107.984 mJ, 747.067 GB/s and `:110` 107.387 mJ (0.70x).
  - Evidence 3 (decode; RTX `results/RTX_5000/attention_layer_softmax_runs/decode/results_decode.csv` rows 2-37 vs L40S `experiments/energy_knobs_decode/results/results_decode.csv` rows 2-37 and 73-108, native, unlocked; run from repo root): `python -c "import pandas as pd;a=pd.read_csv('results/RTX_5000/attention_layer_softmax_runs/decode/results_decode.csv');b=pd.read_csv('experiments/energy_knobs_decode/results/results_decode.csv');a['ln']=a.index+2;b['ln']=b.index+2;a=a[(a['mode']=='native')&(a.ln<=37)];b=b[(b['mode']=='native')&(b.lock_mhz==0)&((b.ln<=37)|((b.ln>=73)&(b.ln<=108)))];k=['variant','B','Hkv','L'];m=a.groupby(k)[['energy_mJ','time_us']].median()/b.groupby(k)[['energy_mJ','time_us']].median();print(len(m),m.median().round(3).to_dict(),'E<1:',(m.energy_mJ<1).sum(),'t>1:',(m.time_us>1).sum(),'maxE',m.energy_mJ.max().round(3),'maxT',m.time_us.max().round(3))"` -> 36 configs, energy 0.835, time 0.975, E<1 in 35, t>1 in 15, max energy ratio 1.005, max time ratio 1.3. D4 L=16384 B=16 Hkv=8: RTX `results/RTX_5000/attention_layer_softmax_runs/decode/results_decode.csv:16` 1005.37 us, 320.669 mJ vs L40S `experiments/energy_knobs_decode/results/results_decode.csv:16` 1284.45 us, 434.76 mJ and `:87` 434.023 mJ (0.74x). D0 L=16384: RTX `results/RTX_5000/attention_layer_softmax_runs/decode/results_decode.csv:12` 4945.06 us, 1249.27 mJ, 252.629 W vs L40S `experiments/energy_knobs_decode/results/results_decode.csv:12` 4352.42 us, 1418.02 mJ, 325.802 W (1.14x slower, 0.88x energy).

### GPU generation: conv on the RTX PRO 5000

Conditions are in the conventions (*RTX conv conditions*): RTX at default clocks under its 300 W cap, L40S locked at 1200 MHz. Within each GPU, energy ratios are directly comparable. Across GPUs only rankings are clean, and any energy ratio mixes GPU and clock.

- **Claim:** The convolution ladder has the same shape on the RTX PRO 5000 as on the L40S.
  - C0 is the costliest of our rungs on every layer.
  - C2 beats C1 except at 56x56, where C2 costs 1.25x.
  - C3 beats C2 on every layer: 2.34x, 1.71x, 1.25x and 1.08x at 56, 28, 14 and 7.
  - Winograd loses to C3 at 56x56 (1.28x) and wins at 28, 14 and 7 (0.74x, 0.57x and 0.57x).
  - The energy ranking of the 14 FP32 options common to both GPUs correlates 0.877–0.943 between the GPUs.
  - Evidence 1 (ladder):
    - Our rungs' whole-call energy at 56x56: C0 `results/RTX_5000/conv_rtx/results.csv:3` 560.221 mJ, C1 `:4` 179.555, C2 `:5` 224.130, C3 `:8` 95.8995, C4 `:9` 122.310.
    - The same at 7x7: C0 `results/RTX_5000/conv_rtx/results.csv:57` 555.099, C1 `:58` 243.766, C2 `:59` 112.212, C3 `:62` 103.956, C4 `:63` 58.7961 mJ.
    - 28 and 14 are in the per-rung lines of §4 (*On the RTX PRO 5000*).
    - C0 is not the costliest option overall at 7x7: forced `cudnn_fft_tiling` costs 771.428 mJ there (`results/RTX_5000/conv_rtx/results.csv:72`).
  - Evidence 2 (command CR2: per layer, the number of common options, the RTX-vs-L40S energy rank correlation, and the ratio of the cheapest option's energy): `python -c "import pandas as pd;L=lambda p,q:(lambda d:d[~((d.variant=='C0_naive_direct')&(d.block==128))])(pd.concat([pd.read_csv(p).query('phase==\"all\"'),pd.read_csv(q).query('variant!=\"torch_cudnn_tf32\"')]));r=L('results/RTX_5000/conv_rtx/results.csv','results/RTX_5000/conv_rtx/results_torch.csv');l=L('experiments/conv/results.csv','experiments/conv/results_torch.csv');[print(H,(lambda a,b:(len(a.index.intersection(b.index)),round(a[a.index.intersection(b.index)].rank().corr(b[a.index.intersection(b.index)].rank()),3),round(a.min()/b.min(),2)))(r[r.H==H].set_index('variant').energy_mJ,l[l.H==H].set_index('variant').energy_mJ)) for H in (56,28,14,7)]"` → (14, 0.895), (14, 0.925), (14, 0.943) and (14, 0.877) at 56, 28, 14 and 7.
  - The same command gives cheapest-option energy RTX/L40S of 0.82x, 1.06x, 1.09x and 1.04x. These cross-GPU ratios mix GPU and clock: the RTX ran at default clocks under its cap, the L40S locked at 1200 MHz.
- **Claim:** On the RTX the fastest option is the cheapest, or within 0.6% of it, on all four layers (rank correlation 0.991–1.000). cudnn.benchmark's pick, K0, is within 3% of the cheapest option on every layer. On the L40S, forced non-fused Winograd used 0.51–0.61x K0's energy on 28, 14 and 7 (K0 1.65–1.96x, *Conv: fastest = cheapest?*). So our C4, which matched K0 on the L40S at 14 and 7 (0.955x and 0.973x), costs 1.20x and 1.29x K0 on the RTX.
  - Evidence 1 (command CR1: per layer, options, rank correlation, fastest, cheapest, K0 / cheapest): `python -c "import pandas as pd;a=pd.read_csv('results/RTX_5000/conv_rtx/results.csv');b=pd.read_csv('results/RTX_5000/conv_rtx/results_torch.csv');d=pd.concat([a[a.phase=='all'],b[b.variant!='torch_cudnn_tf32']]);d=d[~((d.variant=='C0_naive_direct')&(d.block==128))];[print(H,len(g),round(g.time_us.corr(g.energy_mJ,method='spearman'),3),g.loc[g.time_us.idxmin(),'variant'],g.loc[g.energy_mJ.idxmin(),'variant'],round(g.set_index('variant').energy_mJ['torch_cudnn_fp32']/g.energy_mJ.min(),3)) for H,g in d.reset_index(drop=True).groupby('H',sort=False)]"` → 56: 14, 0.996, `cudnn_fft_tiling` = `cudnn_fft_tiling`, 1.019. 28: 14, 0.991, `cudnn_winograd_nonfused` vs `torch_cudnn_fp32`, 1.0. 14: 14, 1.0, `cudnn_winograd_nonfused` = `cudnn_winograd_nonfused`, 1.03. 7: 14, 0.996, `cudnn_winograd_nonfused` vs `torch_cudnn_fp32`, 1.0.
  - Evidence 2 (rows):
    - Fastest and cheapest: see *Conv: fastest = cheapest?* (§5).
    - K0: `results/RTX_5000/conv_rtx/results_torch.csv:2` 52.3700, `:6` 41.7518, `:10` 44.0820, `:14` 45.7529 mJ.
    - C4: `results/RTX_5000/conv_rtx/results.csv:45` 52.7534 and `:63` 58.7961 mJ.
  - Why the K0 gap closed is not known: the RTX run has no Nsight counters, and fused Winograd, which K0 ran on the L40S, is unsupported there (`results/RTX_5000/conv_rtx/check_gpu.log:5`, `:35`, `:65`, `:95`).
- **Claim:** The production paths compare differently on the RTX.
  - TF32 saves less: 0.62–0.84x K0's energy (L40S 0.48–0.73x).
  - NHWC costs far more: +33% to +229% over K0 (L40S +5% to +35%).
  - Unfold+GEMM costs 4.0–4.6x K0 (L40S 2.07–4.20x).
  - Evidence: `results/RTX_5000/conv_rtx/results_torch.csv:2-17`; the values are in the *On the RTX PRO 5000* lines of *Conv: tensor cores* (§1) and *Conv: data layout and production im2col* (§4).
- **Claim:** Three L40S conv findings depend on energy and time moving differently, so they are not testable on the RTX:
  - C1 drawing less power than C0, so that energy falls more than time;
  - Winograd's energy falling less than its time;
  - net vs total energy across locked clocks.

  The RTX contradicts none of them. Every RTX whole call runs at the cap, so energy ≈ 300 W × time.
  - Evidence: all 48 whole-call rows of `results/RTX_5000/conv_rtx/results.csv` (phase `all`) and all 16 rows of `results/RTX_5000/conv_rtx/results_torch.csv` have `throttle_mask` 4 at 292.2–304.8 W. Command: `python -c "import pandas as pd;d=pd.concat([pd.read_csv('results/RTX_5000/conv_rtx/results.csv').query('phase==\"all\"'),pd.read_csv('results/RTX_5000/conv_rtx/results_torch.csv')]);print(len(d),d.throttle_mask.unique(),d.power_W.min(),d.power_W.max(),d.sm_mhz.min(),d.sm_mhz.max())"`.
- **Not measured on the RTX:**
  - Input data. The run stopped inside step 4/4: `results/RTX_5000/conv_rtx/run_rtx.log:705` starts it, and the log ends mid-line at `:750`. `results/RTX_5000/conv_rtx/results_dist.csv` holds only normal inputs for 56x56 and 28x28 (`results/RTX_5000/conv_rtx/results_dist.csv:2-23`), with no relu or zeros rows.
  - Nsight Compute counters.
  - The clock sweep (no root).
  - Correctness is covered: all 48 rows pass in each of `results/RTX_5000/conv_rtx/check_gpu.csv`, `results/RTX_5000/conv_rtx/check_normal.csv` and `results/RTX_5000/conv_rtx/check_relu.csv` (command: `python -c "import pandas as pd;[print(f,len(d),d['pass'].unique()) for f in ['check_gpu','check_normal','check_relu'] for d in [pd.read_csv(f'results/RTX_5000/conv_rtx/{f}.csv')]]"`).

## 18. Energy model accuracy (and the other predictors)

Every number produced by `scripts/energy_model.py`, `experiments/profiling/predict_clock.py` or a fit is marked (PREDICTED); the values it is compared against are measured.

### Energy model: held-out accuracy (leave one workload out)

- **Claim:** The model predicts energy from one profile for a workload it never saw. Over all 1,325 (kernel, clock) rows the median |energy error| is 7.7%, the 90th percentile 20.0% and the worst row 49.6% (PREDICTED vs measured). Per workload the median ranges from 4.5% (softmax) to 12.1% (attention).
  - Evidence 1 (command C1, `results/NVIDIA_L40S/energy_model.csv`, `energy_pred_j` (PREDICTED) vs `energy_j`):
    `python -c "import pandas as pd;d=pd.read_csv('results/NVIDIA_L40S/energy_model.csv');e=(d.energy_pred_j/d.energy_j-1).abs()*100;print(e.groupby(d.workload).agg(['count','median',lambda x:x.quantile(.9)]).round(1));print('all',len(e),round(e.median(),1),round(e.quantile(.9),1),round(e.max(),1))"`
    → Median |error| (90th percentile) by workload, with row count n:

    | Workload | n | Median (90th pct) |
    |---|---:|---|
    | attention | 183 | 12.1% (19.4%) |
    | conv | 50 | 9.3% (19.6%) |
    | decode | 67 | 8.2% (33.0%) |
    | layer | 148 | 11.9% (22.1%) |
    | layernorm | 108 | 8.1% (25.6%) |
    | moe | 560 | 6.4% (17.5%) |
    | softmax | 209 | 4.5% (23.6%) |
    | all | 1325 | 7.7% (20.0%), max 49.6% |
  - Evidence 2 (command C2): the time and power predicted from the profile, and whether the cap state was right.
    `python -c "import pandas as pd;d=pd.read_csv('results/NVIDIA_L40S/energy_model.csv');t=(d.time_pred_s/d.time_s-1).abs()*100;p=(d.power_pred_w/d.power_w-1).abs()*100;c=(d.capped==d.capped_pred)*100;print(pd.DataFrame({'time':t,'power':p,'cap_right':c}).groupby(d.workload).agg({'time':'median','power':'median','cap_right':'mean'}).round(1));print('all',round(t.median(),1),round(p.median(),1),round(c.mean(),1))"`
    → Median |time error|: attention 7.0, conv 2.7, decode 2.1, layer 13.0, layernorm 2.1, moe 3.6, softmax 2.2; all 4.2% (PREDICTED).
    → Median |power error| at the predicted clock: 3.0–9.2%; all 5.9% (PREDICTED).
    → Cap state predicted right: conv 82.0%, layer 87.8%, attention 90.7%, moe 95.4%, decode 95.5%, softmax 95.7%, layernorm 97.2%; all 93.6%.
  - Evidence 3: on the keb rerun's own rows, attention is worse than in our own harness. Median |energy error| is 17.2% on 53 rerun rows against 7.6% on 130 own-harness rows. Softmax is the reverse: 2.6% (20 rerun rows) against 4.9% (189 own-harness rows). The layer is 7.8% (22 rerun rows) against 12.7% (126 own-harness rows). Source: command C6, `python -c "import pandas as pd;d=pd.read_csv('results/NVIDIA_L40S/energy_model.csv');e=(d.energy_pred_j/d.energy_j-1).abs()*100;print(e.groupby([d.workload,d.source]).agg(['size','median']).round(1))"`.

### Energy model fails at the power cap on tensor-core-heavy kernels

- **Claim:** On capped rows of attention, conv and the transformer layer, the model under-predicts energy by 12.5–15.8% (median signed error). The capped clock is the cause: power is pinned at the cap, the model puts the clock 78–270 MHz too high (median), and the time comes out 6.5–16.1% too short. Capped rows of the row ops and decode are close: median |error| 0.9–7.5%.
  - Evidence 1 (command C3): `python -c "import pandas as pd;d=pd.read_csv('results/NVIDIA_L40S/energy_model.csv');d['e']=(d.energy_pred_j/d.energy_j-1)*100;d['t']=(d.time_pred_s/d.time_s-1)*100;d['f']=d.f_pred-d.f_meas;print(d.groupby(['workload','capped']).agg(n=('e','size'),E_abs=('e',lambda x:x.abs().median()),E_bias=('e','median'),T_bias=('t','median'),f_bias=('f','median')).round(1))"`
    → Capped rows (median signed energy error / time error / predicted − measured clock, all PREDICTED):

    | Workload | Capped rows | Energy error | Time error | Clock error |
    |---|---:|---:|---:|---:|
    | attention | 100 | −15.8% | −15.2% | +269.5 MHz |
    | layer | 39 | −15.3% | −16.1% | +119 MHz |
    | conv | 10 | −12.5% | −6.5% | +77.5 MHz |
    | moe | 131 | −1.9% (\|err\| 5.3%) | | |
    | softmax | 57 | +0.5% (\|err\| 3.8%) | | |
    | layernorm | 12 | +7.5% | | |
    | decode | 12 | +0.4% (\|err\| 0.9%) | | |

    → Uncapped attention rows (83): |err| 5.3%.
  - Evidence 2, one row: `results/NVIDIA_L40S/energy_model.csv:1026`, attention A9_exp2_sync@4x4096, keb rerun, default clocks, capped.
    - Measured: power 349.0 W, clock 1367 MHz, time 4.529 ms, energy 1.5805 J.
    - PREDICTED: power 350.0 W, clock 1744 MHz, time 3.638 ms, energy 1.2734 J.
    - Error −19.4%. Same pattern at `results/NVIDIA_L40S/energy_model.csv:1011` (A9@4x2048: measured 1328 MHz, PREDICTED 1712 MHz, −20.5%).
  - Evidence 3, the counter-case: decode at default clocks, also capped, is predicted almost exactly.
    - `results/NVIDIA_L40S/energy_model.csv:1269`, D4_gqa@16x16384: measured 0.4486 J at 2497 MHz, PREDICTED 0.4516 J at 2508 MHz (+0.7%).
    - `results/NVIDIA_L40S/energy_model.csv:1263`, D5_fp8_kv@16x16384: measured 0.2378 J, PREDICTED 0.2372 J (−0.2%).

### Energy model fails where time does not follow the roofline time model

- **Claim:** The largest errors come from kernels whose time scales with clock differently from what the DRAM/SM busy shares imply.
  - Decode confined to 32 SMs: energy under-predicted by 16.2% (fp16) and 27.9% (fp8), median.
  - fp8 decode on all SMs at low clocks: −10.9% at 1200 MHz, −20.0% at 900 MHz.
  - R2_reg_topk: picks the wrong clock (15.5% regret).
  - torch_fp16 softmax: picks the wrong clock (21.6% regret).
  - Real MoE serving decode steps at 900 MHz: energy −11.6% to −33.0%, time −19.8% to −29.9% (see *End-to-end serving test on real MoE models*).
  - Evidence 1 (decode, 32 SMs), PREDICTED time is flat while the measured time doubles:
    - `results/NVIDIA_L40S/energy_model.csv:1282` (D5_fp8_kv/sms32@16x16384, 2100 MHz): measured 2.000 ms, PREDICTED 1.719 ms.
    - `results/NVIDIA_L40S/energy_model.csv:1325` (same kernel, 900 MHz): measured 4.098 ms, PREDICTED 1.719 ms; energy error −48.4%.
    - `results/NVIDIA_L40S/energy_model.csv:1285` / `:1326` (D4_gqa/sms32, 2100 / 900 MHz): measured 2.012 / 4.088 ms, PREDICTED 1.749 / 1.749 ms; error −10.8% / −40.0%.
    - Group medians (command C5): `python -c "import pandas as pd;d=pd.read_csv('results/NVIDIA_L40S/energy_model.csv');d=d[d.workload=='decode'];d['grp']=d.kernel.str.contains('sms32').map({True:'32 SMs',False:'all SMs'})+d.kernel.str.contains('fp8').map({True:' fp8',False:' fp16'});d['e']=(d.energy_pred_j/d.energy_j-1)*100;d['t']=(d.time_pred_s/d.time_s-1)*100;print(d.groupby('grp').agg(n=('e','size'),E_abs=('e',lambda x:x.abs().median()),E_bias=('e','median'),T_bias=('t','median')).round(1))"`

      | Group | n | Energy error (median) | Time error (median) |
      |---|---:|---:|---:|
      | 32 SMs, fp16 | 14 | −16.2% | −22.9% |
      | 32 SMs, fp8 | 14 | −27.9% | −25.1% |
      | all SMs, fp16 | 25 | +4.0% | −0.0% |
      | all SMs, fp8 | 14 | −0.1% | −4.3% |
  - Evidence 2 (fp8 decode on all SMs at low clocks):
    - `results/NVIDIA_L40S/energy_model.csv:1309` (D5_fp8_kv@16x16384, 1200 MHz): measured 0.972 ms, PREDICTED 0.678 ms, −10.9%.
    - `results/NVIDIA_L40S/energy_model.csv:1320` (D5, 900 MHz): measured 1.230 ms, PREDICTED 0.678 ms, −20.0%.
    - `results/NVIDIA_L40S/energy_model.csv:1319` (D7_fp8_unroll2, 900 MHz): −15.3%.
    - D4_gqa (fp16) on all SMs slows only from 1.285 ms (`results/NVIDIA_L40S/energy_model.csv:1287`, 2100 MHz) to 1.346 ms (`:1321`, 900 MHz), measured.
  - Evidence 3 (R2_reg_topk/b256@1048576x64): the model has its time inverted.
    - Measured time at 2100 vs 900 MHz: 0.668 ms (`results/NVIDIA_L40S/energy_model.csv:132`) vs 0.736 ms (`:226`). PREDICTED: 0.758 vs 1.768 ms.
    - Measured energy is lowest at 900 MHz: 0.2009 J (`results/NVIDIA_L40S/energy_model.csv:226`) against 0.2320 J at 2100 (`:132`). The model picks 2100, a 15.5% regret (0.2320/0.2009 − 1).
    - At 900 MHz the energy error is +28.8% (`results/NVIDIA_L40S/energy_model.csv:226`).
  - Evidence 4 (softmax torch_fp16@16384x4096):
    - Measured time 0.334 ms at 2100 MHz (`results/NVIDIA_L40S/energy_model.csv:699`) vs 0.594 ms at 900 MHz (`:779`). PREDICTED 0.334 ms at both clocks.
    - Measured best is 2100 (0.1092 J, `results/NVIDIA_L40S/energy_model.csv:699`; 900 MHz costs 0.1329 J, `:779`). The model picks 900, a 21.6% regret.

### Energy model over-predicts small L2-resident row-op shapes

- **Claim:** For softmax and LayerNorm at 128×32768 (16 MB of fp32 input), energy is over-predicted by +14.5% (softmax) and +20.6% (LayerNorm), median signed. At 16384×4096 the bias is +0.7% and +6.3%. The error grows as the clock falls, because the time model overstates the slowdown (time error +22.4% at 900 MHz vs +1.6% at default for this shape, PREDICTED).
  - Evidence 1 (command C4): `python -c "import pandas as pd;d=pd.read_csv('results/NVIDIA_L40S/energy_model.csv');d=d[d.workload.isin(['softmax','layernorm'])&(d.source=='earlier')];d['shape']=d.kernel.str.split('@').str[1];d['e']=(d.energy_pred_j/d.energy_j-1)*100;d['t']=(d.time_pred_s/d.time_s-1)*100;print(d.groupby(['workload','shape']).agg(n=('e','size'),E_bias=('e','median'),T_bias=('t','median')).round(1))"`
    → Energy bias (time bias) by shape:
    - layernorm 128x32768, n=36: +20.6% (+6.5%)
    - layernorm 16384x4096, n=36: +6.3% (−0.9%)
    - softmax 128x32768, n=60: +14.5% (+7.4%)
    - softmax 16384x4096, n=66: +0.7% (−1.4%)
  - Evidence 2 (the worst rows):
    - `results/NVIDIA_L40S/energy_model.csv:70` (L3_block_vec4@128x32768, 900 MHz): measured 25.8 µs, PREDICTED 37.6 µs; +49.6%.
    - `results/NVIDIA_L40S/energy_model.csv:787` (S8_fp16_io@128x32768, 900 MHz): measured 20.7 µs, PREDICTED 27.4 µs; +43.3%.
  - Why it fails: a hypothesis only. The shape fits in L2 and the kernels are 9–83 µs. The data shows the time model is wrong there; it does not show the cause.

### Energy model on the transformer layer: decode clock right, prefill savings missed

- **Claim:** The model never saw layer data. For decode it picks the same single clock as the full sweep (900 MHz), which measured −24.7% energy and +7.0% time against default. For prefill it picks 1800 MHz (measured −7.6%) where the best is 1200 MHz (measured −9.6%). It predicts that locking barely changes prefill energy (−1.7% to +0.4% at 1200–2100 MHz, PREDICTED), while measured savings are −4.3% to −9.6%.
  - Evidence 1 (command LY1; the sum of the 10 decode or 11 prefill kernels, each measured alone; `results/NVIDIA_L40S/energy_model.csv:1112-1237`, source `earlier`):
    `python -c "import pandas as pd;d=pd.read_csv('results/NVIDIA_L40S/energy_model.csv');d=d[(d.workload=='layer')&(d.source=='earlier')];d['ph']=d.kernel.str.split(':').str[0];s=d.groupby(['ph','lock'])[['energy_j','energy_pred_j','time_s']].sum();print((s/s.xs('default',level=1).reindex(s.index,level=0).values-1).mul(100).round(1))"`
    → decode, measured energy / PREDICTED energy / measured time vs default:
      - 900: −24.7 / −22.1 / +7.0%
      - 1200: −24.4 / −21.4 / +4.1%
      - 2100: −20.1 / −18.0 / +0.7%
    → prefill, same columns:
      - 900: −5.8 / +5.4 / +19.1%
      - 1200: −9.6 / +0.4 / −4.4%
      - 1500: −8.4 / −1.5 / −6.5%
      - 1800: −7.6 / −1.7 / −5.3%
      - 2100: −4.3 / −1.6 / −3.5%
    → The PREDICTED minimum is decode 900 and prefill 1800. The measured minimum is decode 900 and prefill 1200.
  - Evidence 2 (command C7): the per-kernel bias on the layer differs by phase.
    - Decode kernels, uncapped (n=60): energy over-predicted by +15.6% (median signed) while time is nearly right (+2.7%).
    - Prefill uncapped (n=34): −7.6% energy, −13.9% time.
    - Prefill capped (n=32): −14.4% energy, −15.7% time.
    - Command: `python -c "import pandas as pd;d=pd.read_csv('results/NVIDIA_L40S/energy_model.csv');d=d[(d.workload=='layer')&(d.source=='earlier')];d['phase']=d.kernel.str.split(':').str[0];d['e']=(d.energy_pred_j/d.energy_j-1)*100;d['t']=(d.time_pred_s/d.time_s-1)*100;print(d.groupby(['phase','capped']).agg(n=('e','size'),E_bias=('e','median'),T_bias=('t','median')).round(1))"`
    - Example: decode at default clocks sums to 0.4755 J measured against 0.5495 J PREDICTED (`results/NVIDIA_L40S/energy_model.csv:1123`–`:1132`).

### Energy model: picking the best locked clock per kernel

- **Claim:** Among the 5 locked clocks, the model's pick is the measured-cheapest for 12/12 LayerNorm, 20/21 softmax and 73/88 MoE kernels. It does worse on 13/26 attention, 5/10 conv, 12/21 layer and 3/9 decode kernels. Worst regrets: decode 43.2%, layer 24.7%, softmax 21.6%, MoE 15.5%, attention 10.3%, conv 3.8%, LayerNorm 0.0%.
  - Evidence 1 (command BC1): for each kernel with all 5 locks, the clock with the lowest PREDICTED energy against the clock with the lowest measured energy. Regret is the measured energy at the predicted pick over the measured minimum.
    `python -c "import pandas as pd;d=pd.read_csv('results/NVIDIA_L40S/energy_model.csv');d=d[d['lock'].astype(str).isin(['2100','1800','1500','1200','900'])];r=[(w,k,x.loc[x.energy_j.idxmin(),'lock'],x.loc[x.energy_pred_j.idxmin(),'lock'],100*(x.loc[x.energy_pred_j.idxmin(),'energy_j']/x.energy_j.min()-1)) for (w,k),x in d.groupby(['workload','kernel']) if x['lock'].nunique()==5];t=pd.DataFrame(r,columns=['w','k','best','pick','regret']);print(t.groupby('w').apply(lambda g:pd.Series({'hits':f'{(g.best==g.pick).sum()}/{len(g)}','worst':round(g.regret.max(),1)}),include_groups=False))"`
    → attention 13/26 (worst 10.3%), conv 5/10 (3.8%), decode 3/9 (43.2%), layer 12/21 (24.7%), layernorm 12/12 (0.0%), moe 73/88 (15.5%), softmax 20/21 (21.6%).
  - Evidence 2, misses with regret above 5% (best measured line vs predicted-pick line):
    - D7_fp8_unroll2/sms32: best 2100 (`results/NVIDIA_L40S/energy_model.csv:1284`), pick 900 (`:1323`), 43.2%.
    - D6_unroll2/sms32: best 2100 (`results/NVIDIA_L40S/energy_model.csv:1283`), pick 900 (`:1324`), 42.1%.
    - D5_fp8_kv/sms32: best 2100 (`results/NVIDIA_L40S/energy_model.csv:1282`), pick 900 (`:1325`), 38.9%.
    - D4_gqa/sms32: best 2100 (`results/NVIDIA_L40S/energy_model.csv:1285`), pick 900 (`:1326`), 38.8%.
    - layer decode:o_gemm: best 1800 (`results/NVIDIA_L40S/energy_model.csv:1169`), pick 900 (`:1232`), 24.7%. Measured time 44.8 → 80.6 µs; PREDICTED flat at 43.7 µs.
    - softmax torch_fp16@16384x4096: best 2100 (`results/NVIDIA_L40S/energy_model.csv:699`), pick 900 (`:779`), 21.6%.
    - D5_fp8_kv: best 2100 (`results/NVIDIA_L40S/energy_model.csv:1289`), pick 900 (`:1320`), 20.6%.
    - D7_fp8_unroll2: best 1800 (`results/NVIDIA_L40S/energy_model.csv:1291`), pick 900 (`:1319`), 15.6%.
    - R2_reg_topk@1048576x64: best 900 (`results/NVIDIA_L40S/energy_model.csv:226`), pick 2100 (`:132`), 15.5%.
    - A6_mma_regs@N1024c: best 2100 (`results/NVIDIA_L40S/energy_model.csv:952`), pick 1800 (`:964`), 10.3%.

### Energy model under power limits

- **Claim:** The model's power-limit predictions are **not in any committed result file**. They appear only as a table printed by `scripts/energy_model.py` section 5, transcribed into `experiments/profiling/README.md`. The measured counterpart is in the repo. At default clocks, summing each layer kernel run alone, lowering the limit from 350 W:
  - Prefill costs both energy and time: +17.0% / +25.0% / +38.5% energy and +31.7% / +67.6% / +131.5% time at 300 / 250 / 200 W.
  - Decode: +1.2% / −12.5% / −14.0% energy, with time +0.1% / +1.2% / +22.1%.
  - Evidence 1 (measured; sums over the `mech==native` rows, lines 2–22 of each file):
    `python -c "import pandas as pd;[print(pl,ph,round(g.energy_mJ.sum(),2),round(g.time_us.sum(),1),round((g.sm_mhz*g.time_us).sum()/g.time_us.sum())) for pl in [350,300,250,200] for ph,g in pd.read_csv(f'experiments/transformer_layer/results/results_block_kernels_pl{pl}.csv').query('mech==\"native\"').groupby('phase')]"`
    → Energy (mJ), time (µs) and time-weighted clock (MHz) per limit:

    | Limit | Prefill | Decode |
    |---|---|---|
    | 350 W | 6312.78 mJ, 18736.1 µs, 1431 MHz | 485.05 mJ, 1707.0 µs, 2520 MHz |
    | 300 W | 7383.31, 24673.5, 1091 | 490.96, 1708.1, 2475 |
    | 250 W | 7889.78, 31401.0, 828 | 424.32, 1727.5, 2031 |
    | 200 W | 8744.78, 43383.0, 568 | 417.34, 2083.6, 588 |

    → Ratios against 350 W give the percentages in the claim.
  - Evidence 2 (measured, the whole layer back to back; `native` row):
    - Prefill: 6667.87 mJ / 19167 µs at 350 W (`experiments/transformer_layer/results/results_block_pl350.csv:2`), 7444.48 / 24812.3 at 300 W (`experiments/transformer_layer/results/results_block_pl300.csv:2`), 8050.96 / 31995.2 at 250 W (`experiments/transformer_layer/results/results_block_pl250.csv:2`), 8780.26 / 43785.2 at 200 W (`experiments/transformer_layer/results/results_block_pl200.csv:2`). That is +11.6% / +20.7% / +31.7% energy.
    - Decode: 500.215 mJ / 1731.32 µs at 350 W (`experiments/transformer_layer/results/results_block_pl350.csv:5`), 514.801 / 1732.11 at 300 W (`experiments/transformer_layer/results/results_block_pl300.csv:5`), 434.278 / 1739.56 at 250 W (`experiments/transformer_layer/results/results_block_pl250.csv:5`), 396.806 / 1986.09 at 200 W (`experiments/transformer_layer/results/results_block_pl200.csv:5`). That is +2.9% / −13.2% / −20.7% energy and +0.05% / +0.5% / +14.7% time.
    - The whole-layer and sum-of-kernels numbers differ by up to 6 points (e.g. decode at 200 W: −20.7% vs −14.0%).
  - Evidence 3 (measured, attention A9_exp2_sync, N=4096, D=64, median of 2 rows each, lines 2–3):
    - Energy: 1400.165 mJ at default (`experiments/energy_knobs_decode/results/knobs/attn_default.csv`), 1487.1 at 300 W (`experiments/energy_knobs_decode/results/knobs/attn_pl300.csv`), 1585.01 at 250 W (`experiments/energy_knobs_decode/results/knobs/attn_pl250.csv`), 1716.87 at 200 W (`experiments/energy_knobs_decode/results/knobs/attn_pl200.csv`), 1995.625 at 150 W (`experiments/energy_knobs_decode/results/knobs/attn_pl150.csv`).
    - That is +6.2% / +13.2% / +22.6% / +42.5% energy, with time 4045.7 → 4994.3 / 6387.1 / 8512.3 / 13281.1 µs (+23.4% / +57.9% / +110.4% / +228.3%).

### End-to-end serving test on real MoE models (`experiments/moe_model/predict_serve.py`)

Setup: the main energy-model fit, which has never seen these models, predicts every kernel of one prefill call and one decode step of each serving mix from that step's Nsight profile, at each clock, and sums them. The only serving measurement it uses is each phase's time at default clocks, to fit one CPU cost per launch (`experiments/moe_model/predict_serve.py:71-92`). Measured values are the serving runs' medians over 3 rounds, per prefill call or per decode step (`experiments/moe_model/predict_serve.py:54-68`). In `experiments/moe_model/results/predict_serve.csv`, the rows are Granite prompt `:2-11`, chat `:12-21`, gen `:22-31` and OLMoE prompt `:32-41`, chat `:42-51`, gen `:52-61`; each block holds prefill then decode, at default, 1800, 1500, 1200 and 900 MHz. Rerunning the script with `--out` pointed elsewhere reproduces the committed CSV exactly (61 rows, no differing cell).

- **Claim:** Prefill is predicted well at every clock: over all 30 (model, mix, clock) prefill rows, energy per call is off by +0.9% to +17.7% (median +7.0%) and time by −0.6% to +13.7% (median +5.2%), PREDICTED vs measured. It is an over-prediction of similar size at every clock, so it barely moves which clock looks cheapest.
  - Evidence 1 (command PS1): `python -c "import pandas as pd;d=pd.read_csv('experiments/moe_model/results/predict_serve.csv');d['E']=(d.energy_pred_j/d.energy_meas_j-1)*100;d['T']=(d.time_pred_s/d.time_meas_s-1)*100;d['clk']=d.setting.map(lambda s:{'default':'default/1800','1800':'default/1800','900':'900'}.get(s,'1500/1200'));print(d.groupby(['phase','clk'])[['E','T']].agg(['min','median','max']).round(1).to_string());print(d.groupby('phase')[['E','T']].median().round(1).to_string())"`
    → Prefill energy / time error (PREDICTED vs measured), min to max:
    - default and 1800 MHz: +2.6% to +17.7% / +0.8% to +13.7%
    - 1500 and 1200 MHz: +2.5% to +13.2% / −0.6% to +10.8%
    - 900 MHz: +0.9% to +10.1% / +0.6% to +12.0%
  - Evidence 2 (the extremes):
    - Largest: Granite chat prefill at default clocks, `experiments/moe_model/results/predict_serve.csv:12`: measured 59.926 J / 0.19494 s, PREDICTED 70.536 J / 0.21331 s (+17.7% / +9.4%).
    - Smallest: OLMoE chat prefill at 900 MHz, `experiments/moe_model/results/predict_serve.csv:46`: measured 146.572 J / 0.64757 s, PREDICTED 147.895 J / 0.66300 s (+0.9% / +2.4%).
- **Claim:** Decode is predicted well at default and 1800 MHz (energy −7.0% to +10.0%, time −10.4% to +2.1%) but not at low clocks. At 900 MHz energy is under-predicted by 11.6–33.0% and time by 19.8–29.9% (PREDICTED vs measured). The model misses how much a decode step slows down: from default clocks to 900 MHz the measured step takes 1.42–1.70× as long, the predicted one 1.12–1.23×.
  - Evidence 1 (command PS1, decode rows), error min to max (median):
    - default and 1800 MHz: energy −7.0% to +10.0% (+2.0%), time −10.4% to +2.1% (−2.5%)
    - 1500 and 1200 MHz: energy −23.7% to +4.3% (−8.1%), time −22.0% to −9.0% (−16.1%)
    - 900 MHz: energy −33.0% to −11.6% (−17.3%), time −29.9% to −19.8% (−25.7%)
  - Evidence 2 (rows, chat mix):
    - Granite decode at default, `experiments/moe_model/results/predict_serve.csv:17`: measured 3.5231 J / 0.019391 s, PREDICTED 3.8186 J / 0.019391 s.
    - Granite decode at 900 MHz, `experiments/moe_model/results/predict_serve.csv:21`: measured 3.7519 J / 0.032889 s, PREDICTED 2.9352 J / 0.023814 s (−21.8% / −27.6%).
    - OLMoE decode at default, `experiments/moe_model/results/predict_serve.csv:47`: measured 8.6037 J / 0.033788 s, PREDICTED 9.1823 J / 0.034475 s.
    - OLMoE decode at 900 MHz, `experiments/moe_model/results/predict_serve.csv:51`: measured 8.3236 J / 0.053726 s, PREDICTED 7.3558 J / 0.040114 s (−11.6% / −25.3%).
  - Evidence 3 (command PS2): `python -c "import pandas as pd;d=pd.read_csv('experiments/moe_model/results/predict_serve.csv');d=d[d.phase=='decode'].set_index(['model','mix','setting']);[print(m[:7],x,'meas %.2fx'%(d.time_meas_s[m,x,'900']/d.time_meas_s[m,x,'default']),'pred %.2fx'%(d.time_pred_s[m,x,'900']/d.time_pred_s[m,x,'default']),'P900 meas %.1f W pred %.1f W'%(d.energy_meas_j[m,x,'900']/d.time_meas_s[m,x,'900'],d.energy_pred_j[m,x,'900']/d.time_pred_s[m,x,'900']),'kernels %d, %.1f us/kernel'%(d.kernels[m,x,'default'],1e6*d.time_pred_gpu_only_s[m,x,'default']/d.kernels[m,x,'default'])) for m,x in dict.fromkeys((a,b) for a,b,_ in d.index)]"`
    → Decode step time at 900 MHz over default clocks, measured vs PREDICTED:
    - Granite: prompt 1.60× vs 1.18×, chat 1.70× vs 1.23×, gen 1.63× vs 1.22×.
    - OLMoE: prompt 1.42× vs 1.12×, chat 1.59× vs 1.16×, gen 1.66× vs 1.16×.
  - Evidence 4 (power at 900 MHz, energy ÷ time, command PS2):
    - Granite: measured 107.8–146.7 W, PREDICTED 117.3–132.9 W (−9.4% to +8.8%).
    - OLMoE: measured 149.6–181.7 W, PREDICTED 179.9–196.1 W (+7.9% to +20.3%).
    - So for OLMoE an over-predicted power partly cancels the time miss. Its energy error at 900 MHz (−11.6% to −15.7%) is smaller than Granite's (−18.8% to −33.0%).
  - Evidence 5 (what a decode step is, command PS2): 2,868–3,121 kernel launches per step (`kernels` column, e.g. `experiments/moe_model/results/predict_serve.csv:7` 2924, `:47` 3121). Predicted GPU time at default clocks is 5.5–6.2 µs per kernel for Granite and 10.0–13.8 µs for OLMoE. The miss is in the same direction as the decode-on-32-SMs and fp8-decode misses above: measured time grows faster at low clocks than the time model allows.
- **Claim:** Over a whole request batch (one prefill plus G−1 decode steps), the model picks the measured-cheapest single clock in 0 of 6 (model, mix) cases.
  - It picks 1500 or 1200 MHz. The measured best is 1800 MHz in 5 of 6 cases (1200 MHz for OLMoE prompt).
  - Regret is 1.0–11.2% of measured energy (median 6.8%).
  - Its picks still save 6.7–9.4% against default clocks (measured), against 9.4–16.1% at the measured best.
  - Evidence (command PS3; G = 16, 128, 512 for prompt, chat, gen from `experiments/moe_model/predict_serve.py:31`): `python -c "import pandas as pd;d=pd.read_csv('experiments/moe_model/results/predict_serve.csv');G={'prompt':16,'chat':128,'gen':512};T=lambda g,x,c:g[g.phase=='prefill'].set_index('setting')[c]+(G[x]-1)*g[g.phase=='decode'].set_index('setting')[c];[print(m[:7],x,'best',b,'pick',p,'regret %.1f%%'%(100*(e[p]/e[b]-1)),'| kernels-only pick',q,'regret %.1f%%'%(100*(e[q]/e[b]-1)),'| measured change vs default: pick %.1f%%, best %.1f%%'%(100*(e[p]/e['default']-1),100*(e[b]/e['default']-1))) for (m,x),g in d.groupby(['model','mix'],sort=False) for e in [T(g,x,'energy_meas_j')] for b,p,q in [(e.idxmin(),T(g,x,'energy_pred_j').idxmin(),T(g,x,'energy_pred_gpu_only_j').idxmin())]]"`

    | Model, mix | Measured best (measured change vs default) | Model's pick (measured change vs default) | Regret | Pick without the CPU term | Regret |
    |---|---|---|---:|---|---:|
    | Granite, prompt | 1800 (−16.1%) | 1500 (−7.2%) | 10.5% | 1500 | 10.5% |
    | Granite, chat | 1800 (−13.2%) | 1500 (−7.8%) | 6.2% | 1500 | 6.2% |
    | Granite, gen | 1800 (−16.1%) | 1200 (−6.7%) | 11.2% | 1500 | 4.2% |
    | OLMoE, prompt | 1200 (−9.4%) | 1500 (−8.5%) | 1.0% | 1500 | 1.0% |
    | OLMoE, chat | 1800 (−14.9%) | 1200 (−9.4%) | 6.4% | 1200 | 6.4% |
    | OLMoE, gen | 1800 (−14.0%) | 1200 (−7.8%) | 7.2% | 1200 | 7.2% |

    The script's own printed table gives the same picks and regrets.
- **Claim:** The CPU-launch term matters only for Granite's decode, and there it does not help.
  - It makes Granite's default decode time match by construction, but raises the default decode energy error from −4.3% to +0.4% without it to +1.8% to +10.0% with it.
  - It changes one clock pick, for the worse: Granite gen picks 1200 MHz (11.2% regret) instead of 1500 MHz (4.2% regret).
  - Evidence 1 (where it is fitted): `cpu_per_launch_s` is non-zero only for Granite decode.
    - Values: 3.93 µs (`experiments/moe_model/results/predict_serve.csv:7`), 4.24 µs (`:17`), 4.77 µs (`:27`).
    - It is 0.0 for every prefill row (e.g. `experiments/moe_model/results/predict_serve.csv:2`) and every OLMoE row (e.g. `:37`, `:47`, `:57`).
    - At default clocks the kernels alone cover 85–90% of Granite's measured decode step. Kernels-only PREDICTED vs measured time: 0.018159 vs 0.020129 s (`experiments/moe_model/results/predict_serve.csv:7`), 0.017176 vs 0.019391 s (`:17`), 0.016503 vs 0.019350 s (`:27`).
    - For OLMoE they cover 100–102%: 0.039657 vs 0.038826 s (`experiments/moe_model/results/predict_serve.csv:37`), 0.034475 vs 0.033788 s (`:47`), 0.031021 vs 0.030869 s (`:57`). So OLMoE gets no CPU term.
  - Evidence 2 (Granite decode energy at default clocks, PREDICTED vs measured):
    - With the term: 4.2089 vs 4.1341 J (`experiments/moe_model/results/predict_serve.csv:7`, +1.8%), 3.8186 vs 3.5231 J (`:17`, +8.4%), 3.6503 vs 3.3198 J (`:27`, +10.0%).
    - Without it (`energy_pred_gpu_only_j`, same lines): 3.9577, 3.5361 and 3.2874 J (−4.3%, +0.4%, −1.0%).
  - Evidence 3: the pick table above (command PS3). The other five picks are the same with or without the term. With the term, the PREDICTED batch slowdown at 1200 MHz for Granite gen shrinks from +22.3% to +9.4%, further from the measured +35.8% (command PS4, next section).

### Earlier linear energy fit and rank correlations (`report.txt`)

- **Claim:** The earlier single-class linear power fit (`scripts/profile_report.py`) has high R² (0.982–0.998), but its per-byte costs are not physical. At default clocks, L2 costs about 3× DRAM per byte (185.4 vs 62.4 pJ/B). At every locked clock the DRAM cost comes out negative (−40.2 to −118.4 pJ/B). The worst row error is 189–333%.
  - Evidence 1 (default clock, 102 uncapped rows): `report.txt:6` gives R² 0.982, worst error 189%. P_static 134.461 W (`:7`), DRAM 62.381 pJ/B (`:8`), L2 185.417 pJ/B (`:9`), instr −7.854 pJ/thread inst (`:10`).
  - Evidence 2 (locked clocks, 33 uncapped rows each):

    | Clock | R², worst error | DRAM | L2 | Lines |
    |---|---|---:|---:|---|
    | 1200 | 0.998, 288% | −76.138 pJ/B | 199.882 pJ/B | `report.txt:32`, `:34`, `:35` |
    | 1500 | 0.997, 253% | −41.330 | 177.213 | `report.txt:58`, `:60`, `:61` |
    | 1800 | 0.996, 272% | −53.716 | 181.427 | `report.txt:84`, `:86`, `:87` |
    | 2100 | 0.996, 264% | −40.234 | 174.470 | `report.txt:110`, `:112`, `:113` |
    | 900 | 0.998, 333% | −118.418 | 242.069 | `report.txt:136`, `:138`, `:139` |
  - Evidence 3 (P_static, the fitted constant, rises with clock): 67.425 W at 900 (`report.txt:137`), 70.137 at 1200 (`:33`), 74.045 at 1500 (`:59`), 76.765 at 1800 (`:85`), 80.818 at 2100 (`:111`), 134.461 at default (`:7`). The default fit uses a different row set (102 vs 33 rows), so the jump to 134 W is not a clean like-for-like comparison.
  - Evidence 4 (a later fit has DRAM above L2): `experiments/rigor_checks/final_figures/model.json:1` (attention-only keb fit, `experiments/rigor_checks/final_figures/make_figs_final.py` lines `:52-61`). Coefficients in J per unit: DRAM 1.7327e-10 (173 pJ/B), L2 2.8205e-11 (28.2 pJ/B), so DRAM ≈ 6.1× L2. Also idle 108.39 W and clock 0.0305 W/MHz.
- **Claim (rank correlations, default clock, n=102):** power ranks best with activity and rates, energy with total bytes moved. Highest Spearman ρ with power: sm_active_pct 0.81 (`report.txt:13`), sms_with_work 0.81 (`:14`), dram_gbps 0.78 (`:15`). Highest ρ with energy: l1_bytes 0.81 (`:27`), l2_bytes 0.81 (`:28`), dram_bytes 0.80 (`:26`). Throughput rates anti-correlate with energy: l2_gbps −0.73 (`:20`), ginst_per_s −0.67 (`:17`).
  - Evidence: at locked clocks, dram_gbps has the highest ρ(power): 0.91 at 1200 (`report.txt:39`), 0.90 at 1500 (`:65`), 0.88 at 1800 (`:91`), 0.85 at 2100 (`:117`), 0.92 at 900 (`:143`).

### Clock predictor (`experiments/profiling/predict_clock.py`, roofline time model + one calibration power curve)

- **Claim:** The roofline form picks the measured energy-optimal locked clock in 98 of 115 (shape, variant) cases (PREDICTED picks), against 88/115 for the serial form. The median regret is 0.0% on every workload. The worst regret is 21.6% (torch_fp16 softmax) and 15.5% (R2_reg_topk at 64 experts).
  - Evidence 1 (command CP1): `python -c "import pandas as pd,glob;[print(f,len(d:=pd.read_csv(f)),d.roofline_hit.sum(),d.serial_hit.sum(),d['roofline_regret_%'].median(),d['roofline_regret_%'].max(),d['serial_regret_%'].max(),d['roofline_time_err_%'].median()) for f in sorted(glob.glob('results/NVIDIA_L40S/clock_prediction_*.csv'))]"`
    → Cases, hits (roofline / serial), worst regret (roofline / serial), median time error (PREDICTED):

    | Workload | Cases | Hits | Worst regret | Time error |
    |---|---:|---|---|---:|
    | layernorm | 11 | 11 / 7 | 0.0 / 8.7% | 6.7% |
    | moe (64 experts) | 21 | 17 / 16 | 15.5 / 16.6% | 4.0% |
    | moe_e16 | 21 | 15 / 17 | 4.8 / 14.4% | 3.4% |
    | moe_e256 | 21 | 17 / 16 | 6.6 / 7.5% | 1.7% |
    | moe_e8 | 21 | 19 / 19 | 0.4 / 7.8% | 1.9% |
    | softmax | 20 | 19 / 13 | 21.6 / 8.7% | 5.9% |

    → Sums: roofline 11+17+15+17+19+19 = 98; serial 7+16+17+16+19+13 = 88; cases 115.
  - Evidence 2 (the two big misses are clock-insensitive kernels):
    - `results/NVIDIA_L40S/clock_prediction_moe.csv:4`: R2_reg_topk 1048576x64, measured_opt 900, roofline_opt 2100 (PREDICTED), regret 15.5%, time error 54.3% (PREDICTED).
    - `results/NVIDIA_L40S/clock_prediction_softmax.csv:21`: torch_fp16 16384x4096, measured_opt 2100, roofline_opt 900 (PREDICTED), regret 21.6%. The serial form gets this one right (serial_opt 2100, serial_hit True).
    - R2_reg_topk also misses at 256 experts (`results/NVIDIA_L40S/clock_prediction_moe_e256.csv:15`, regret 6.6%) and at 4194304x16 (`results/NVIDIA_L40S/clock_prediction_moe_e16.csv:15`, regret 4.8%).
  - Condition: these are scored on the locked clocks only (2100–900 MHz); default clocks are excluded (`experiments/profiling/predict_clock.py` line `:30`). Power comes from one calibration kernel per workload, so the predictor's energies are not real joules. Only the ranking is tested.

### Clock predictor (PREDICTED)

- **Claim (PREDICTED):** The "roofline" clock predictor picks the measured energy-optimal locked clock for 98 of 115 variant×shape cases (mean regret 0.57%, worst 21.6%); the "serial" predictor for 88 of 115 (mean regret 1.38%, worst 16.6%).
  - Evidence: `python -c "import pandas as pd,glob; d=pd.concat([pd.read_csv(f) for f in glob.glob('results/NVIDIA_L40S/clock_prediction_*.csv')]); print(len(d), d.roofline_hit.sum(), d['roofline_regret_%'].mean().round(2), d['roofline_regret_%'].max(), d.serial_hit.sum(), d['serial_regret_%'].mean().round(2), d['serial_regret_%'].max())"` → `115 98 0.57 21.6 88 1.38 16.6`. Worst roofline miss: `results/NVIDIA_L40S/clock_prediction_softmax.csv:21` (torch_fp16 16384×4096: measured 2100, predicted 900, regret 21.6%). Note `measured_opt` is chosen among locked clocks only (e.g. `results/NVIDIA_L40S/clock_prediction_moe_e256.csv:18` says 1800 for R5 262144×256, but the unlocked default was cheaper: default `results/NVIDIA_L40S/moe_clocks_e256.csv:3` 160.4, `:18` 163.2, `:31` 160.4, `:42` 160.4, `:53` 160.4 (median **160.4 mJ**) vs 1800 MHz `results/NVIDIA_L40S/moe_clocks_e256.csv:230` 161.1, `:236` 161.1, `:249` 161.1, `:258` 160.9, `:271` 161.1 (median **161.1 mJ**)).

### Rigor checks (`experiments/rigor_checks/`)

- **Claim:** Only one rigor output is committed. `experiments/rigor_checks/final_figures/model.json:1` holds an attention-only power model on the keb rerun (attention variants excluding A0–A4, every clock; `experiments/rigor_checks/final_figures/make_figs_final.py` lines `:41-54`). It is written by `experiments/rigor_checks/final_figures/make_figs_final.py` line 265. Its median |power error| is 1.06% in-sample and 1.34% leave-one-variant-out.
  - Evidence: `experiments/rigor_checks/final_figures/model.json:1` contains `"model_median_err_pct": 1.056409121588242, "lovo_median_pct": 1.3409622749662176`. Coefficients: idle 108.39 W, 0.03052 W/MHz, DRAM 173 pJ/B, L2 28.2 pJ/B, 5.22 pJ/thread instruction, 1898 pJ/HMMA, 366 pJ/shared-memory wavefront.
  - Condition: this is power at the measured time and clock, on attention only, with the test variants sharing harness and workload with the training ones. It is not comparable to the energy model's 7.7% energy-from-profile error above.
- **No result file found** for:
  - `experiments/rigor_checks/rigor/ci.py` (paired per-repeat ranges and CVs)
  - `experiments/rigor_checks/rigor/model_test.py` (leave-one-workload-out and default→locked tests)
  - `experiments/rigor_checks/rigor/predict_cap.py` (predicting the capped clock from locked-clock fits)
  - `experiments/rigor_checks/rigor/fp8_emul.py` (fp8 KV-cache error emulation)
  - `experiments/rigor_checks/fp8_quality/fp8kv_quality.py`

  A search of the repo for their printed strings ("paired per-repeat", "leave one kernel variant out", "|E err| median", "norm err fp8") matches only the scripts themselves.

## 19. Measurement validity and harness agreement

### Row ops: Measurement validity

- **Claim:** Energy per call scales linearly with call count: E(2n)/E(n) median 2.011 (long call) and 1.9955 (short call), with a fixed offset of −1.07% and +0.46% of E(n).
  - Evidence: `results/NVIDIA_L40S/linearity.txt:6`–`:9` (rounds 2.0158, 1.9883, 2.0308, 2.0061), `:10` (8192×8192: median 2.0110, offset −18.23 J = −1.07%), `:13`–`:16` (1.9740, 2.0075, 1.9835, 2.0097; all flagged SwPowerCap, sm_clock_drift), `:17` (1024×4096: median 1.9955, offset +8.07 J = +0.46%).
- **Claim:** The background sampler changes results by less than 1%.
  - Evidence: `results/NVIDIA_L40S/check_sampler_overhead.txt:5` (long kernel time −0.02%), `:6` (energy −0.77%), `:9` (short kernel time +0.00%), `:10` (energy +0.08%).
- **Claim:** Under load (torch softmax 16384×4096 fp32) the energy counter and the averaged power readings agree within 1.1–1.5%; at idle the counter reads 18.3–23.4% below the power readings.
  - Evidence: `results/NVIDIA_L40S/check_energy.txt:10`–`:12` (load: counter 287.01 W vs readings 283.90 W, +1.1%); `results/NVIDIA_L40S/check_energy_load.txt:3`–`:4` (289.34 vs 285.13 W, +1.5% derived); `results/NVIDIA_L40S/check_energy.txt:5`–`:7` (idle: 49.35 vs 60.38 W, −18.3%); `results/NVIDIA_L40S/check_energy_repeats.txt:3`–`:4`, `:7`–`:8`, `:11`–`:12` (idle counter 50.50/51.48/50.78 W vs readings 63.21/63.16/66.27 W → −20.1%, −18.5%, −23.4%, derived as counter/readings − 1); `results/NVIDIA_L40S/check_energy.txt:2` (counter updates about every 100 ms).
- **Claim:** Repeat-to-repeat spread is small: (max − min)/median energy over the 5 rounds is 2.0% median over 994 (file, variant, shape, clock) groups, 4.3% at the 90th percentile, above 10% in only 6 groups (max 13.1%, S0 at softmax 128×32768, 1200 MHz).
  - Evidence: `python -c "import pandas as pd,glob,os; d=pd.concat([pd.read_csv(f).assign(file=os.path.basename(f)) for f in glob.glob('results/NVIDIA_L40S/[slm]*.csv')]); d=d[d.status=='ok']; d['lock']=d.sm_lock_mhz.fillna(0); g=d.groupby(['file','variant','M','N','lock']).energy_per_call_j; s=(g.max()-g.min())/g.median(); print(len(s), s.median().round(4), s.quantile(0.9).round(4), s.max().round(4), (s>0.05).sum(), (s>0.10).sum(), s.idxmax())"` → `994 0.0196 0.0428 0.1315 64 6 ('softmax_clocks.csv', 'S0_naive/b256', 128, 32768, 1200.0)`.
- **Claim:** Every measured kernel output passed the correctness check; fp16 I/O raises the worst error from ~1e-7–1e-6 to ~1e-3.
  - Evidence: 0 `failed` rows in any of the 13 CSVs: `python -c "import pandas as pd,glob,os; print({os.path.basename(f): pd.read_csv(f).status.value_counts().to_dict() for f in sorted(glob.glob('results/NVIDIA_L40S/[slm]*.csv'))})"` → only `ok`, plus `skipped` 2/2/6 in `softmax_dram`/`softmax_l2`/`softmax_clocks`; `results/NVIDIA_L40S/check_kernels.txt:24` ("All variants correct.", softmax and LayerNorm only), `:13` (S8 max_rel_err 2.25e-03); `results/NVIDIA_L40S/softmax_dram.csv:120` (S8 4096×16384 `max_rel_err` 2.39e-03) vs `:66` (S7 1.17e-06); `results/NVIDIA_L40S/moe_dram.csv:116` (R6 1048576×64 `max_weight_err` 7.67e-04) vs `:120` (R5 1.77e-07); `results/logs/moe_run.log:9` ("11 variants passed the correctness check").

### Attention: Agreement between harnesses (own final run vs keb)

- **Claim:** The two harnesses agree within ±2% on A6, A8, A9, A10a, A10d and A10e at D=64 S=4096 and agree in direction on every A10-vs-A9 and ours-vs-torch finding, but they disagree on the ordering within the 128-row family at D=64 non-causal (own run: A10c best at every S; keb: A10c worst of A10c/d/e at every S) because the two builds compiled A10b/A10c/A10d with different register allocations.
  - Evidence 1 (energy, D=64 S=4096, own final / keb median − 1, derived): A6 `experiments/final_results/l40s_final/attn10/results.csv:18` 1699.33 mJ vs 1.6992 J (0.0%); A8 `:19` 1652.58 vs 1.6654 (−0.8%); A9 `:20` 1546.65 vs 1.5173 (+1.9%); A10a `:21` 1553.43 vs 1.5651 (−0.7%); A10d `:24` 1307.9 vs 1.3075 (0.0%); A10e `:25` 1313.08 vs 1.3259 (−1.0%); A10b `:22` 1541.19 vs 1.4750 (median of `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:10` 1.4750, `:34` 1.4749, `:44` 1.4751; +4.5%); A10c `experiments/final_results/l40s_final/attn10/results.csv:23` 1249.08 vs 1.3686 (−8.7%).
  - Evidence 2 (ordering disagreement, % A10d vs A10c, derived): own final D=64 non-causal S=1024/2048/4096/8192: +0.7% / +3.6% / +4.7% / +1.1% (`experiments/final_results/l40s_final/attn10/results.csv:7`/`:8`, `:15`/`:16`, `:23`/`:24`, `:31`/`:32`); keb same shapes: −4.2% / −3.9% / −4.5% / −4.9% (A10c medians `experiments/final_results/l40s_keb/attn_d64_2_attn_d64.csv:7`, `:13`, `:20` → median 0.089545 J; `experiments/final_results/l40s_keb/attn_d64_3_attn_d64.csv:7`, `:13`, `:20` → median 0.37594 J; `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:18`, `:22`, `:47` 1.3686 J; `experiments/final_results/l40s_keb/attn_d64_4_attn_d64.csv:7`, `:13`, `:20` → median 5.1865 J; A10d medians `experiments/final_results/l40s_keb/attn_d64_2_attn_d64.csv:2`, `:11`, `:23` 0.085814 J; `experiments/final_results/l40s_keb/attn_d64_3_attn_d64.csv:2`, `:11`, `:23` 0.3613 J; 1.3075 J; 4.9334 J). At S=1024 keb's A10c is only −1.1% vs A9 (0.089545 vs 0.090542 J) where the own harness shows −13.9%.
  - Evidence 3 (why, ncu): own build `experiments/final_results/l40s_final/ncu_full/attn_d64_s4096_details.csv:936` A10c Registers Per Thread 128, `:949` Block Limit Registers 2, `:892` Local Memory Spilling Requests 2,129,920; `:1138` A10d 128 registers, `:1151` limit 2, `:1094` 14,942,208 spill requests; `:734` A10b 128 registers, `:691` 10,747,904 spill requests. keb build `experiments/final_results/l40s_keb/ncu/profile_attn_a10_d64.csv:4` A10c launch__registers_per_thread 134, launch__occupancy_limit_registers 1, `:5` A10d 141 / 1, `:3` A10b 141 / 3, no spills (derived__local_spilling_requests 0). The keb A10c needs 1.57× the own build's cycles (gpc__cycles_elapsed.max `:4` 8409707 vs Elapsed Cycles `experiments/final_results/l40s_final/ncu_full/attn_d64_s4096_details.csv:873` 5,349,974), while A9 (`experiments/final_results/l40s_keb/ncu/profile_attn_a10_d64.csv:8` 5329045 vs `experiments/final_results/l40s_final/ncu_full/attn_d64_s4096_details.csv:289` 5,242,143) and A10e (`experiments/final_results/l40s_keb/ncu/profile_attn_a10_d64.csv:6` 5221320 vs `experiments/final_results/l40s_final/ncu_full/attn_d64_s4096_details.csv:1272` 5,095,268) match within 2.5% (derived). keb's A10c compensates by running at a higher capped clock: sm_mhz_mean `experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:18` 2116.96, `:22` 2113.88, `:47` 2117.10 vs A9 `:8` 1203.42, `:25` 1204.21, `:40` 1209.03 — cycle ratio 1.578 ÷ clock ratio 1.758 = 0.898 predicted vs 3898.0 / 4353.8 = 0.895 measured time ratio (derived).

## 20. Levers with little or no effect

### Row ops: little or no effect

- **Claim:** Warp shuffles (S2→S3) and float4 loads (S3→S4) do not change softmax energy from DRAM at the default clock (+0.1% to +1.6%; −1.6% to +1.8% over the 4 DRAM shapes); S6's shared-memory row cache neither (+1.1%, +1.2%).
  - Evidence 1 (16384×4096): S2 241.7 mJ (rows under the S1→S2 claim), S3 242.3 mJ (rows under DRAM/L2 traffic), S4 `results/NVIDIA_L40S/softmax_dram.csv:63` 241.6, `:72` 241.7, `:86` 241.6, `:94` 241.6, `:105` 241.5 (median **241.6 mJ**), S6 `results/NVIDIA_L40S/softmax_dram.csv:64` 245.3, `:76` 245.2, `:89` 245.2, `:95` 247.7, `:101` 245.2 (median **245.2 mJ**) → S2→S3 +0.3%, S3→S4 −0.3%, S3→S6 +1.2%.
  - Evidence 2: Softmax ladder command (all shapes).
- **Claim:** LayerNorm warp shuffles (L1→L2) change DRAM energy by only −0.5% to −3.8%; MoE float4 loads (R4→R5) by −0.5% to −5.3% (DRAM).
  - Evidence 1: LayerNorm 16384×4096 L1 `results/NVIDIA_L40S/layernorm_dram.csv:36` 224.8, `:43` 224.8, `:47` 224.7, `:53` 226.6, `:58` 222.3 (median **224.8 mJ**) vs L2 220.6 mJ (rows under the L2→L3 claim) (−1.9%); MoE 8 experts R4 `results/NVIDIA_L40S/moe_dram.csv:2` 175.9, `:17` 175.7, `:34` 175.8, `:41` 175.9, `:55` 174 (median **175.8 mJ**) vs R5 174.9 mJ (rows under Precision) (−0.5%).
  - Evidence 2: LayerNorm and MoE ladder commands (all shapes).
- **Claim:** fp16 I/O barely changes PyTorch's MoE routing energy: −1.2% to −3.8% (DRAM), −0.0% to +1.9% (L2).
  - Evidence: rows and command under Precision (third claim).
- **Claim:** Clock locks barely change MoE group kernels R3–R6 at 64/256 experts (DRAM): best saving 0.0–1.6% vs default; for R5/R6 at 262144×256 the unlocked default is already the cheapest.
  - Evidence: rows and command under SM clock locks (third claim, Evidence 2–4).
- **Claim:** R3→R4 at 256 experts: +1.4% (DRAM) and −0.5% (L2), because both use 32 lanes per token there.
  - Evidence: rows and profile lines under the R3→R4 claim.
- **Claim:** The background sampler changes energy by −0.77% to +0.08%.
  - Evidence: `results/NVIDIA_L40S/check_sampler_overhead.txt:6`, `:10`.

### Attention: little or no effect

- **Claim:** `ldmatrix.x4` (A9 → A10b) changes energy by less than 4% in either direction, and the direction depends on the harness (keb −2% to −3%; own final run −3.5% to +4.1%).
  - Evidence 1 (keb, medians, % vs A9, derived): S=1024 `experiments/final_results/l40s_keb/attn_d64_2_attn_d64.csv:5`, `:14`, `:19` → median 0.088191 J (−2.6%); S=2048 `experiments/final_results/l40s_keb/attn_d64_3_attn_d64.csv:5`, `:14`, `:19` → median 0.38909 J (−2.3%); S=4096 1.4750 J (−2.8%); S=8192 `experiments/final_results/l40s_keb/attn_d64_4_attn_d64.csv:5`, `:14`, `:19` → median 5.7152 J (−1.9%); causal `experiments/final_results/l40s_keb/attn_causal_1_attn_d64_causal.csv:5`, `:13`, `:20` → median 0.80044 J (−3.2%); D=128 causal S=2048 `experiments/final_results/l40s_keb/attn_causal_2_attn_d128_causal.csv:5`, `:13`, `:20` 0.4348 J (−1.9%); D=128 causal S=4096 `experiments/final_results/l40s_keb/attn_causal_3_attn_d128_causal.csv:5`, `:13`, `:20` → median 1.5619 J (−2.2%); D=128 full `experiments/final_results/l40s_keb/attn_causal_4_attn_d128.csv:5`, `:13`, `:20` 2.8528 J (+0.2%).
  - Evidence 2 (own final run, % vs A9, derived): `experiments/final_results/l40s_final/attn10/results.csv` S=1024 `:6` 92.8822 (+1.7%), S=2048 `:14` 405.187 (+2.6%), S=4096 `:22` 1541.19 (−0.4%), S=8192 `:30` 6053.08 (+4.1%), causal `:37` 837.43 (+0.8%); `experiments/final_results/l40s_final/attn10/results_d128.csv` `:4` 427.857 (−1.8%), `:10` 1549.41 (−1.5%), `:16` 2774.65 (−3.5%). ncu: A10b executes 9% fewer instructions than A9 (`experiments/final_results/l40s_final/ncu_full/attn_d64_s4096_details.csv:727` 976,060,416 vs `:339` 1,071,611,904) but spills (`:691` 10,747,904 requests) and is slower at fixed clock (Duration `:675` 5,177,280 ns vs `:292` 4,925,184 ns).

- **Claim:** Input distribution (normal vs "peaked", Q×4) does not raise energy: for A9/A10/torch flash at D=64 S=4096 the peaked run is between −5.4% and +0.6% of the normal run (separate invocations, within run-to-run spread); it does raise numerical error, more for the unfused rungs (which round S and P to fp16 in memory), but every row still passes.
  - Evidence 1 (energy, own final run, peaked `experiments/final_results/l40s_final/attn10/results_peaked.csv` vs normal `experiments/final_results/l40s_final/attn10/results.csv`, % derived): A9 `experiments/final_results/l40s_final/attn10/results_peaked.csv:2` 1462.64 vs `experiments/final_results/l40s_final/attn10/results.csv:20` 1546.65 (−5.4%); A10a `experiments/final_results/l40s_final/attn10/results_peaked.csv:3` 1536.5 vs `experiments/final_results/l40s_final/attn10/results.csv:21` 1553.43 (−1.1%); A10b `experiments/final_results/l40s_final/attn10/results_peaked.csv:4` 1513.48 vs `experiments/final_results/l40s_final/attn10/results.csv:22` 1541.19 (−1.8%); A10c `experiments/final_results/l40s_final/attn10/results_peaked.csv:5` 1257.04 vs `experiments/final_results/l40s_final/attn10/results.csv:23` 1249.08 (+0.6%); A10d `experiments/final_results/l40s_final/attn10/results_peaked.csv:6` 1243.75 vs `experiments/final_results/l40s_final/attn10/results.csv:24` 1307.9 (−4.9%); A10e `experiments/final_results/l40s_final/attn10/results_peaked.csv:7` 1265.83 vs `experiments/final_results/l40s_final/attn10/results.csv:25` 1313.08 (−3.6%); torch flash `experiments/final_results/l40s_final/attn10/results_torch_peaked.csv:2` 1173.29 vs `experiments/final_results/l40s_final/attn10/results_torch.csv:7` 1221.26 (−3.9%). For comparison, the S=4096 rows' trial std (energy_mJ_std) reaches 44.6775 mJ (`experiments/final_results/l40s_final/attn10/results.csv:19`, ~2.7%) and 40.4558 mJ (`experiments/final_results/l40s_final/attn10/results_peaked.csv:3`).
  - Evidence 2 (accuracy, same config N=2048, D=128, causal): peaked `experiments/attention/results/day2/check_peaked.csv:426` A0 max_abs_err 0.0114622, mean_abs_err 0.000522158 (same max at `:427` A1, `:428` A2) vs `:437` A9 0.00404086 / 0.000280004 (same max for every fused rung A3–A8 at `:429`–`:436`) → unfused 2.8× the fused max error, 1.9× the mean (derived). With normal inputs the gap disappears: `experiments/attention/results/day2/check_normal.csv:426` A0 0.000995722 vs `:437` A9 0.000968218. So peaked inputs raise A9's max error 4.2× and A0's 11.5× (derived). The largest fused error anywhere in the peaked file is 0.00515914 (`experiments/attention/results/day2/check_peaked.csv:233`, A9, N=512, D=64, full). All 598 rows in each file have pass=1 and nan_found=0: `python -c "import pandas as p;[print(f,len(d),d['pass'].unique(),d.nan_found.unique()) for f in ['normal','peaked'] for d in [p.read_csv('experiments/attention/results/day2/check_'+f+'.csv')]]"`. Final-run checks: `experiments/final_results/l40s_final/check/attn_check.csv` 112 rows, all pass=1 (A8, A9, A10a–e; normal + peaked; D=64/128; full + causal).

- **Claim:** Sequence length (S=512–8192) and batch (B=1–8) move per-FLOP efficiency of the fused kernels by ≤ ~15% with no monotonic trend, with one exception: B=8, S=1024 is ~24% worse than B=4, S=1024 for A9 (and 12% worse for torch flash). The cause of that dip was not profiled.
  - Evidence 1 (own day 2, A9 gflop_per_J, B=4 D=64 full): `experiments/attention/results/day2/results.csv:112` 414.977 (S=512), `:113` 407.574 (1024), `:114` 358.231 (2048), `:115` 376.358 (4096), `:116` 376.697 (8192). Own final A10c: `experiments/final_results/l40s_final/attn10/results.csv:7` 437.292, `:15` 404.822, `:23` 440.129, `:31` 442.199 (S=1024–8192). Torch flash day 2: `experiments/attention/results/day2/results_torch.csv:3` 417.161, `:8` 436.482, `:13` 420.065, `:18` 457.738, `:23` 471.647 (S=512–8192). S=2048 is the least efficient point for A9 and A10c; for torch flash it is a local dip (420.065 vs 436.482 at S=1024 and 457.738 at S=4096).
  - Evidence 2 (batch, A9 gflop_per_J, D=64 full): S=4096 `experiments/attention/results/day2/results_b1.csv:25` 387.167 (B=1), `experiments/attention/results/day2/results.csv:115` 376.358 (B=4), `experiments/attention/results/day2/results_b8.csv:25` 363.441 (B=8); S=1024 `experiments/attention/results/day2/results_b1.csv:13` 384.521, `experiments/attention/results/day2/results.csv:113` 407.574, `experiments/attention/results/day2/results_b8.csv:13` 310.669 (sm_mhz 1089 vs 1551 at B=4, `experiments/attention/results/day2/results.csv:113`). Torch flash S=1024: `experiments/attention/results/day2/results_torch_b1.csv:3` 444.006, `experiments/attention/results/day2/results_torch.csv:8` 436.482, `experiments/attention/results/day2/results_torch_b8.csv:3` 386.055.

- **Claim:** Block size of the CUDA-core fused rungs matters little at D=64 (A3 64 vs 128 rows: within 2.4%; A4: 128 rows 8.6% cheaper at S=4096).
  - Evidence 1: `experiments/attention/results/day2/results.csv:38` A3 block 64 15270.9 vs `:39` block 128 15632 mJ (+2.4%, derived); `:40` A4 block 64 6712.44 vs `:41` block 128 6133.02 (−8.6%).

### Decode: little or no effect

- **Claim:** Split-KV (D3) at B=16 changes nothing (0.0%), because nsplit=1.
  - Evidence: `experiments/final_results/l40s_keb/decode.log:58` 571.875 mJ vs `:57` 572.128 mJ. `nsplit`=1 at `experiments/energy_knobs_decode/results/results_decode.csv:15`.
- **Claim:** More loads in flight (D6) on all SMs at default clocks changes energy by ≤0.6% for both GQA and MHA.
  - Evidence: `experiments/energy_knobs_decode/results/decode.log:105`/`:106`, `:54`/`:53`, `:153`/`:154`, `:203`/`:202` (values in the D6 section). At 900 MHz the difference is also small: `experiments/final_results/l40s_keb/decode_clk.log:225` 322.241 vs `:227` 324.498 mJ (−0.7%).
- **Claim:** The GQA-sharing kernel (D4) gives nothing in MHA (−0.5%), and vectorized loads give only 3.6–5.1% in MHA.
  - Evidence: see the D2 and D4 sections (`experiments/energy_knobs_decode/results/results_decode.csv:23-26`, `:94-97`; `experiments/final_results/l40s_keb/check_4_check_decode_mha.csv:2`, `:7`, `:8`, `:11`).
- **Claim:** Fewer SMs do not reduce decode energy. The best case is −1.7% (D6 on 48 SMs, inside one std), and no setting beats all SMs by more than noise.
  - Evidence: SM-count section (`experiments/final_results/l40s_final/decode8/results_decode_sms.csv:15-16`; keb `experiments/final_results/l40s_keb/decode.log:203-204`).
- **Claim:** KV length barely changes energy per cached token (3.2% spread for D4, 5.4% for D7, 4k–32k).
  - Evidence: KV-length section.
- **Claim:** Our fp16 D4 vs PyTorch SDPA in GQA differs by only 1.7–4.1% in energy and ≤1.1% in time.
  - Evidence: `experiments/final_results/l40s_keb/decode.log:52`/`:53`, `:104`/`:106`, `:152`/`:154`.
- **Claim:** A 300 W power limit does not change row-op time (423.6 µs). Energy went up 6.9%, which looks like a temperature artefact (see Caveats).
  - Evidence: `experiments/energy_knobs_decode/results/knobs/rows_pl300.csv:2` 131.167 mJ / 423.595 µs and `:6` 130.732 mJ, vs `experiments/energy_knobs_decode/results/knobs/rows_default.csv:2` 123.624 / `:6` 121.386 mJ.

### Transformer layer: little or no effect

- **Claim:** The attention rung inside the fused prefill layer barely matters: A10d vs A9 is -1.1% (keb) / -1.5% (own, cross-run), even though the attention kernel itself is 12% cheaper.
  - Evidence 1: `experiments/final_results/l40s_keb/layer_1_layer_prefill.csv` fused_A10d 6.48537 J vs fused_A9 6.55773 J (medians, rows listed under Fusion) = -1.1%.
  - Evidence 2: `experiments/final_results/l40s_final/layer_fused/results_layer_best_d6.csv:5` 6397.58 mJ vs `experiments/final_results/l40s_final/layer_fused/results_layer_a9_d4.csv:5` 6496.53 mJ (-1.5%, different runs 4 min apart); kernel: `experiments/final_results/l40s_final/layer_fused/results_kernels_best_d6.csv:15` attention_strided_A10d 380.021 mJ vs `experiments/final_results/l40s_final/layer_fused/results_kernels_a9_d4.csv:15` attention_strided_A9 431.26 mJ (-11.9%), but attention is only ~6% of prefill-layer energy.
- **Claim:** D4 vs D6 decode attention in the layer and in co-location: <1%.
  - Evidence 1: decode layer +0.6% (own) / -0.9% (keb), rows under "Decode attention kernel".
  - Evidence 2: keb serial_D4 vs serial_D6 at 1x12: 11.9004 vs 11.8348 J (`experiments/final_results/l40s_keb/coloc_2_coloc.csv`, medians above, -0.6%); own fixed-window co-location split_d32 energy_vs_serial 0.83156 with D4 (`experiments/final_results/l40s_final/coloc_new/results_coloc_d4.csv:8`) vs 0.814928 with D6 (`experiments/final_results/l40s_final/coloc_new/results_coloc_d6.csv:8`).
- **Claim:** Running prefill and decode concurrently without an SM partition (two streams, all SMs) saves only 0.4-3%.
  - Evidence: keb 1x12 both_shared 11.7925 J vs serial 11.8348 J (-0.4%, `experiments/final_results/l40s_keb/coloc_2_coloc.csv` medians above); own `experiments/final_results/l40s_final/coloc_new/results_mix_d6.csv:6` energy_vs_serial 0.968747 (-3.1%).
- **Claim:** A dynamic per-segment SM split is no better than a fixed 32-SM decode split (-0.2%, within the 36-51 J spread).
  - Evidence: `experiments/final_results/l40s_final/dyn_split/results_trace.csv:6` dynamic 5363.55 J (std 35.93), 15.8986 s vs `:4` split_d32 5376.43 J (std 51.16), 15.9223 s vs `:2` serial 5930.13 J; the dynamic plan chose split_d32 in 5 of 6 segments (`:6` plan column).
- **Claim:** A clock lock on the prefill layer gives no reliable saving (keb -0.5% to +0.9%; flagged `sm_clock_off_lock`), rows under "One SM clock".
- **Claim:** A clock lock on top of co-location adds nothing (-0.2% own, +1.9% keb), rows under "Request mix", Evidence 4.
- **Claim:** Per-kernel SM counts: prefill -1.6%, decode +0.1% (rows under "SM count per kernel"); same size as the run-to-run noise floor below.
- **Claim:** Per-kernel clock choice vs a single 1200 MHz lock for prefill: -0.4% (composed sum, "Per-kernel clock" Evidence 1).
- **Claim:** Real weights on the unfused prefill and the decode layer: -0.5% to -1.4%, repeats overlap ("Real weights" Evidence 1-2).
- **Claim:** The decode-tail clock drop when there is no decode tail (50%/75% prefill): +0.4% to +1.3% ("Decode-tail clock drop" Evidence 2).

### Conv and RTX PRO 5000: little or no effect

- **Claim:** C0's block size (128 vs 256 threads) changes energy by 2.9-4.6% at the same time, within the 1-5% trial noise.
  - Evidence: `experiments/conv/results.csv:2` b128 2733.55 us, 610.844 mJ (std 33.8667) vs `:3` b256 2732.74 us, 584.161 mJ (std 25.4275); `:21` 587.058 vs `:22` 567.702; `:40` 563.63 vs `:41` 543.479; `:59` 532.256 vs `:60` 517.355 mJ.
  - On the RTX PRO 5000: block 128 vs 256 changes energy by −0.1% to +4.8%, inside the energy trial std of 11.5–15.2 mJ (2.1–2.7%) on seven of the eight rows (`results/RTX_5000/conv_rtx/results.csv:2` vs `:3`, `:20` vs `:21`, `:38` vs `:39`, `:56` vs `:57`). The less noisy time, however, shows block 128 is 3.1% and 3.5% slower at 56x56 and 14x14 (1939.81 vs 1881.83 us, 1909.93 vs 1845.92 us, with time std 1.3–8.2 us). So a small block-size effect is visible on the RTX.
- **Claim:** Picking a per-kernel SM count for the RTX transformer layer within 2% of native time saves at most 1.2% energy (prefill) and 0.6% (decode), inside the trial spread.
  - Evidence: `results/RTX_5000/attention_layer_softmax_runs/layer/results_block.csv:2` native prefill 4675.19 mJ (std 56.3586) vs `:7` best_tol1.02 4618.16 mJ (std 93.3702); `:9` decode 362.668 vs `:14` 360.438 mJ (std 3.44955).
- **Claim:** Co-location on the RTX is reproducible: the repeat changes every `energy_vs_serial` by at most 0.010 and keeps the same best split (see co-location Evidence 1).
- **Claim:** ReLU-style inputs (half exact zeros) change conv energy by only -5% to +2% (median -2%) at identical time; see input-distribution Evidence 2.
- **Claim:** On the RTX the energy counter is linear in work and agrees with sampled power for windows of 2 s or more.
  - Evidence 1: `results/RTX_5000/conv_and_bench_logs/keb_checks.log:23` long call E(2n)/E(n) median 1.9966 (range 1.9886-2.0107); `:30` short call 1.9996.
  - Evidence 2: `results/RTX_5000/attention_layer_softmax_runs/validate/validate_softmax.csv` sampled/counter ratio, 30 rows (3 trials x 5 windows x 2 kernels); per-window medians 1.0258 (0.5 s), 1.0113 (1 s), 1.0046 (2 s), 1.0043 (4 s), 1.0006 (8 s); for windows >= 2 s (rows 8-16, 23-31) the range is 0.9596 (`:23`) to 1.0071 (`:25`). Command: `python -c "import pandas as pd;d=pd.read_csv('results/RTX_5000/attention_layer_softmax_runs/validate/validate_softmax.csv');print(d.groupby('window_s').ratio_sampled_over_counter.agg(['median','min','max']))"`. Attention A9 N=4096 energy per call across 0.5-10 s windows: 1162.24 (`results/RTX_5000/attention_layer_softmax_runs/validate/attn_window_0.5.csv:2`, std 121.518), 1134.87 (`results/RTX_5000/attention_layer_softmax_runs/validate/attn_window_1.csv:2`), 1152.44 (`results/RTX_5000/attention_layer_softmax_runs/validate/attn_window_2.csv:2`), 1143.74 (`results/RTX_5000/attention_layer_softmax_runs/validate/attn_window_5.csv:2`), 1155.04 mJ (`results/RTX_5000/attention_layer_softmax_runs/validate/attn_window_10.csv:2`) -> 2.4% spread, but 0.5 s windows have 10% std.
- **Claim:** cuDNN-benchmark K0 total energy is nearly independent of the locked SM clock (5% range at 56x56 over 900-2100 MHz); see clock-sweep Evidence 3.

### MoE model: little or no effect

- **Claim:** Random logits with the real mean and spread (`random_scaled`) change our R0–R6 kernels' energy by −1.4% to +2.3% on both models, which is noise.
  - Evidence: column `random_scaled` in `experiments/moe_model/results/ladder_granite-3.0-1b-a400m-base.log:236-257` and `experiments/moe_model/results/ladder_OLMoE-1B-7B-0924.log:236-257`, R-kernel rows.
    - Granite: −1.4% (R5, line 237) to +1.5% (R4 at 16 MB, line 249).
    - OLMoE: −1.3% (R0, line 246) to +2.3% (R2 at 16 MB, line 247).
  - The exception is OLMoE's torch_logit_topk paths: −8.8% to −13.8% (lines 241, 242, 253, 254).
- **Claim:** Real values with random low bits (`real_fullbits`) change R0–R6 by −2.0% to +2.2%.
  - Evidence: `experiments/moe_model/results/bits_granite-3.0-1b-a400m-base.log:312-333` (min −2.0% R3 at 16 MB, line `:327`; max +1.7% R6 at 16 MB, line `:323`). `experiments/moe_model/results/bits_OLMoE-1B-7B-0924.log:312-333` (min −0.9% R5, line `:314`; max +2.2% R2 at 16 MB, line `:323`).
- **Claim:** PyTorch's non-top-k routing paths (`torch`, `torch_fp16`) are insensitive to real logits: −2.5% to +0.6%.
  - Evidence: `experiments/moe_model/results/ladder_granite-3.0-1b-a400m-base.log:243`, `:244`, `:255`, `:256` (−1.2, −1.0, −0.6, −0.8%). `experiments/moe_model/results/ladder_OLMoE-1B-7B-0924.log:243`, `:244`, `:256`, `:257` (−2.5, −1.3, +0.6, −1.0%).
- **Claim:** The noise floor for the routing ladders is small next to the 9–12% bit effect. The same input rerun in a second session moves per-variant medians by a median 0.40–0.53% and at most 2.71%.
  - Evidence (command L1): `python -c "import pandas as pd;r='experiments/moe_model/results/ladder_%s_%s_%s.csv';[print(m,i,(pd.read_csv(r%(i,m,s2)).groupby(['M','variant']).energy_per_call_j.median()/pd.read_csv(r%(i,m,s1)).groupby(['M','variant']).energy_per_call_j.median()-1).abs().mul(100).agg(['median','max']).round(2).tolist()) for m,s1,s2 in [('granite-3.0-1b-a400m-base','20261129-160756','20261129-183706'),('OLMoE-1B-7B-0924','20261129-165314','20261129-191652')] for i in ['random','real']]"`
    → Granite random [0.53, 1.64], real [0.42, 2.16]; OLMoE random [0.40, 1.89], real [0.48, 2.71] (median, max %).
- **Claim:** Expert count (32 vs 64) does not change the size of the real-logit saving: R5/R4/R3 at 256 MB are −12.3/−11.0/−9.1% (Granite, E=32) and −11.7/−11.7/−9.1% (OLMoE, E=64).
  - Evidence: `experiments/moe_model/results/ladder_granite-3.0-1b-a400m-base.log:237`, `:238`, `:240`, `experiments/moe_model/results/ladder_OLMoE-1B-7B-0924.log:238`, `:239`, `:240`.
- **Claim:** Swapping routing kernels in a real model saves 0.14–0.64% of model energy, too small to matter (see the routing section).
  - Evidence: `experiments/moe_model/results/routing_granite-3.0-1b-a400m-base.log:31`, `:32`, `experiments/moe_model/results/routing_OLMoE-1B-7B-0924.log:31`, `:32`.
- **Claim:** A 300 W limit leaves layer decode almost unchanged: +1.2% energy, +0.1% time (sum of kernels), or +2.9% / +0.05% for the whole layer. Decode draws only about 289 W at 350 W.
  - Evidence: `experiments/transformer_layer/results/results_block_pl350.csv:5` (500.215 mJ, 288.92 W), `experiments/transformer_layer/results/results_block_pl300.csv:5` (514.801 mJ); kernel sums from the power-limit command above.

### Below-900 MHz sweep: little or no effect

- **Claim:** For 4 of the 23 re-measured kernels, going below 900 MHz is flat, within 1% of that session's 900 MHz rows:
  - softmax S3: −0.8% at 600 MHz;
  - softmax S8: −0.9% at 600 MHz;
  - MoE R2: −0.6% at 750 MHz;
  - decode D6: −0.2% at 750 MHz.

  The decode layer is flat from 1200 to 750 MHz (+0.9% to 0.0% vs 900 MHz).
  - Evidence: command LC1 (*SM clock locks → Row ops*) and the rows quoted in the Row ops, Decode and Transformer layer clock-lock claims of §7.

## 21. Caveats

### Row ops: caveats

- **The power cap confounds default-clock comparisons.** When both kernels are capped, energy ≈ 350 W × time, so instruction savings vanish (S7 vs S3: −3.4% at default vs −7.9% at 900 MHz). MoE rows are capped almost everywhere at default (213/220 DRAM, 190/220 L2), and at 1500–2100 MHz the MoE locks did not hold (`sm_clock_off_lock`, e.g. R5 1048576×64 at "2100 MHz" ran at ~1450 MHz, `results/NVIDIA_L40S/moe_clocks.csv:121`, `:124`, `:142`, `:153`, `:160`). Clock-sweep claims for MoE above 1500 MHz describe a capped GPU, not the nominal clock.
- **Clock and temperature are confounded.** Locked-clock runs started cooler: median `temp_c_start` 74 °C at default vs 62 °C at 900 MHz (softmax 16384×4096), 69.5 vs 43 °C (softmax 128×32768), 73 vs 57 °C and 64 vs 38 °C (LayerNorm), 75 vs 49–62 °C (MoE) (`python -c "import pandas as pd; d=pd.read_csv('results/NVIDIA_L40S/softmax_clocks.csv'); d=d[d.status=='ok']; d['lock']=d.sm_lock_mhz.fillna(0); print(d.groupby(['M','N','lock']).temp_c_start.median().unstack('lock'))"`, same for the other clock files). At the 0.37%/°C measured at 1500 MHz on one kernel (`results/NVIDIA_L40S/check_temperature.txt:43`), a 12–26 °C difference could account for roughly 4–10 percentage points of the low-clock savings (extrapolation, not measured).
- **Not measured:**
  - bf16: only `float32` and `float16` appear in every CSV.
  - Block sizes other than 256: every custom variant is `/b256`, and `profile_*_blocks.csv` has counters only, no energy.
  - Power-limit sweeps: `power_limit_w` is 350 or empty in every row.
  - CUDA graphs off.
  - Memory-clock locks: the L40S supports only 9001 and 405 MHz (*Memory clock*).
  - SM clocks below 900 MHz for any shape other than DRAM-sized softmax/LayerNorm (16384×4096) and MoE at 8 experts (8388608×8). Only the kernels that were cheapest at 900 MHz were re-measured lower (*Below-900 MHz sweep*).
- **S6 cannot run N ≥ 16384 at block 256**: `results/NVIDIA_L40S/softmax_dram.csv:112`, `:163`; `results/NVIDIA_L40S/softmax_l2.csv:112`, `:163`; `results/NVIDIA_L40S/softmax_clocks.csv:57`, `:163`, `:269`, `:375`, `:481`, `:587` (`skipped`, "kernel can't run N=… with block=256"). No `failed` rows anywhere.
- **Expert count and top-k are confounded** (k = 2, 4, 8, 8 for 8, 16, 64, 256 experts, `keb/workloads/moe.py` `topk()`), and expert count also changes the token count M at fixed bytes.
- **Different code/builds across MoE files.** `moe_dram`/`moe_l2`/`moe_clocks` were run at commit 881430c (kernel build 5300969327fe), `moe_clocks_e8/e16/e256` and `moe_fusion` at 6902615 (build 15fa664cf413) (`git`/`kernel_build` columns, e.g. `results/NVIDIA_L40S/moe_dram.csv:2` vs `results/NVIDIA_L40S/moe_fusion.csv:2`); softmax/LayerNorm at dea7fd1. Compare within a file; e.g. R5 8388608×8 is 174.9 mJ in `results/NVIDIA_L40S/moe_dram.csv` and 175.5 mJ in `results/NVIDIA_L40S/moe_fusion.csv`.
- **`results/NVIDIA_L40S/check_kernels.txt` covers softmax and LayerNorm only** (code 93b4d34); MoE correctness rests on the per-row `errors` column and the run log.
- **Highest-variance groups** are the naive kernels and few-row L2 shapes in `results/NVIDIA_L40S/softmax_clocks.csv` at 128×32768 (up to 13.1% spread; 64 of 994 groups exceed 5%). Small differences (< ~2–4%) between variants should not be called effects without checking spread.
- **Profile counters** were collected uncapped at full clock, one profile per config; only counts (bytes, instructions, SMs, sectors, occupancy, issue-active) are used here, never profile times (`results/NVIDIA_L40S/kernel_energy_explained.md` notes the committed `time_s` column is in ns, not s).
- **At idle the energy counter reads 18–23% below the power readings** (`results/NVIDIA_L40S/check_energy.txt:7`, `results/NVIDIA_L40S/check_energy_repeats.txt:3`–`:12`); all claims here are under load, where they agree within 1.1–1.5% (checked on one kernel only).
- **Clock predictor numbers are PREDICTED**, and its `measured_opt` ignores the default (unlocked) setting.

### Attention: caveats

- **Which harness / which A10 build:** the l40s_final (`attention_bench`) and keb (`libours.so`) builds of A10b/A10c/A10d differ in registers and occupancy (own: 128 regs + local-memory spills; keb: 134–141 regs, no spills, 1 block/SM for A10c/A10d — see "Agreement between harnesses", Evidence 3). Claims about *which* 128-row variant is best (A10c vs A10d vs A10e) are therefore build-specific; claims about the 128-row family vs A9, about cp.async, exp2, and vs torch hold in both.
- **Clock readings differ by harness for A10c/A10d:** keb reports sm_mhz_mean ≈ 2100 MHz for A10c/A10d at D=64 S=4096 (`experiments/final_results/l40s_keb/attn_d64_1_attn_d64.csv:17` 2104.5, `:18` 2117.0) where the own run reports 1440–1460 MHz (`experiments/final_results/l40s_final/attn10/results.csv:23`, `:24`). This is consistent with the different builds (more cycles at a higher clock in keb), not a sensor error, given the cycle/clock check above — but it means per-variant clocks should not be compared across harnesses.
- **Run-to-run / session drift is ~2–6%**, comparable to the small levers (A10a, A10b, input distribution): day 2 vs final run of the same kernels at D=64 S=4096: A6 `experiments/attention/results/day2/results.csv:43` 1674.55 vs `experiments/final_results/l40s_final/attn10/results.csv:18` 1699.33 mJ (+1.5%), A8 `experiments/attention/results/day2/results.csv:45` 1589.39 vs `experiments/final_results/l40s_final/attn10/results.csv:19` 1652.58 (+4.0%), A9 `experiments/attention/results/day2/results.csv:115` 1460.73 vs `experiments/final_results/l40s_final/attn10/results.csv:20` 1546.65 (+5.9%). Some final-run rows have trial std ≈ 2.7%: e.g. `experiments/final_results/l40s_final/attn10/results.csv:31` A10c S=8192 energy_mJ_std 131.979 on 4972.92 mJ.
- **Separate invocations:** in day 2, the A9 rows (`experiments/attention/results/day2/results.csv:112-116`) and the second causal block (`:117-176`) were measured in later invocations than A0–A8 (`:2-111`), so A6/A7 → A9 deltas from day 2 mix sessions; the A6 → A9 numbers quoted above use the final run (same session) and keb. Day-2 causal configs appear twice (`:57-111` and `:117-176`); duplicates agree, e.g. A6 causal S=4096 `:98` 927.458 vs `:161` 919.523 mJ. Peaked and normal energies are also separate invocations.
- **Energy is total, not idle-subtracted.** Net energy can reverse a clock conclusion: A5 at S=4096 has energy_net_mJ `experiments/attention/results/day2/results_clocks.csv:11` 1899.32 at 2100 MHz vs `:67` 1714.97 at 900 MHz (−9.7%) while total energy rises 27%.
- **ncu clocks:** the own-harness ncu_full profiles ran at ~1065 MHz (e.g. `experiments/final_results/l40s_final/ncu_full/attn_d64_s4096_details.csv:288` SM Frequency 1,064,354,042 Hz) and keb's ncu with unlocked clocks (`experiments/final_results/l40s_keb/ncu/profile_attn_a10_d64.csv` sm_mhz 1655–2408); use cycles/bytes/instructions from them, not durations or throughput %, when comparing across the two.
- **Power cap everywhere:** keb flags nearly every attention row with SwPowerCap and sm_clock_drift; this is the operating regime, not a failure. No keb attention row has status other than ok (all 3 repeats present for every variant/shape), and the own-harness logs report every correctness check as PASS. The `nan` rows in `experiments/attention/results/day2/sweep.log` (e.g. `:29`) are the correctness-only phase, which has no energy columns.
- **The S=2048 and B=8/S=1024 efficiency dips** are measured but not explained by any profile in these files.
- **D=128 thread-per-row (A3) and CUDA-core tiled (A4) rungs** are register-limited (A4 255 regs at D=128) and A3 runs below the cap (~242 W); their D=128 energies reflect that design limit, not attention in general.
- Every keb median above lists its three line numbers; the pandas one-liner in the cp.async section prints lines, values and medians for any keb attention file.

### Decode: caveats

- **Harness disagreement (absolute energy).**
  - Own Nov vs keb for the same kernel and shape:
    - D4 L=4k: 124.116 mJ (`experiments/final_results/l40s_final/decode8/results_decode.csv:2`) vs 115.712 (`experiments/final_results/l40s_keb/decode.log:106`), +7.3%.
    - D5 L=4k: 71.1002 (`experiments/final_results/l40s_final/decode8/results_decode.csv:3`) vs 62.445 (`experiments/final_results/l40s_keb/decode.log:103`), +13.9%.
    - D7 L=16k: 250.096 (`experiments/final_results/l40s_final/decode8/results_decode.csv:9`) vs 230.492 (`experiments/final_results/l40s_keb/decode.log:50`), +8.5%.
    - D4 L=32k: 856.143 (`experiments/final_results/l40s_final/decode8/results_decode.csv:10`) vs 901.679 (`experiments/final_results/l40s_keb/decode.log:154`), −5.1%.
  - Own Nov also reports average power above the 350 W cap with `throttle_mask` 0 at L=4k (376.232–401.985 W, `experiments/final_results/l40s_final/decode8/results_decode.csv:2-5`). keb's per-repeat `avg_power_w` never exceeds 352.87 W in `decode_1`–`decode_4` (the max is torch SDPA at `experiments/final_results/l40s_keb/decode_4_decode_mha.csv:9`). The own harness's short windows likely overstate energy at small L.
  - Direction agrees on every comparison measured in both: fp8 vs fp16, D6 ≈ D4, D7 < D5, sms32 worse than all-SM, D6/sms32 better than D4/sms32, the clock trend for fp16 and fp8, and fp8 in MHA. So the README's "agrees in direction" holds for D4–D7.
  - It cannot be checked for D0–D3, because `l40s_final` ran only D4–D7 (`experiments/final_results/l40s_final/decode8.log:1`, `--variants 4,5,6,7`).
- **Kernel code version (D1–D3).** The Oct run used the D0–D4 code from commit bb6074f. The Nov runs (keb and own) use commit 9112e92, which rewrote the fused-kernel load path to add D5–D7 (`git log -- experiments/energy_knobs_decode/src/decode.cuh`). D1–D3 are much slower in keb than in the Oct run:
  - D2 at L=16k: 656.6 GB/s (`experiments/final_results/l40s_keb/decode.log:57`) vs 805.143 GB/s (`experiments/energy_knobs_decode/results/results_decode.csv:14`).
  - So the D3→D4 GQA gain is −21.6% in keb but −5.3% in the Oct run, and D1→D2 is −12.5% vs −27.0%.
  - D4 itself agrees (keb 448.596 vs Oct 434.76/434.023 mJ).
- **Thermal state differs between runs.**
  - Own Nov `decode_clk` ran without a heat soak: `experiments/final_results/l40s_final/run.log:40-41` has no soak line, versus `:14` for decode8. It ran at 45–53 C (CSV `temp_c`) with idle 66.79–72.13 W (`experiments/final_results/l40s_final/decode_clk.log:11`, `:38`, `:65`, `:92`, `:119`), while decode8 ran at 62–70 C with idle 92.50–99.84 W (`experiments/final_results/l40s_final/decode8.log:15`, `:44`, `:81`). So `decode_clk` rows must not be compared with `decode8` default rows. Use keb, which has an in-run default.
  - In keb `decode_clk` the default setting's soak did not level off: "39 -> 58 C in 61 s (time limit reached)" (`experiments/final_results/l40s_keb/decode_clk.log:10`). Its first repeat is lower: D4 0.431059 J at `experiments/final_results/l40s_keb/decode_clk_1_decode_clk.csv:8` vs 0.448195 / 0.448658 J at `:15` / `:27`. Lower clocks also ran cooler (temp_c_max 53–61 C at 900 MHz vs up to 76 C at default), so part of the clock-lock saving is lower leakage at lower temperature.
  - Oct knobs: the default row-op runs were cooler (temp 34–42 C, `experiments/energy_knobs_decode/results/knobs/rows_default.csv:2-9`) than the power-limit runs (48–57 C in `rows_pl300/250/200/150.csv`). The +6.9% at 300 W with identical time is consistent with that, so the row-op power-limit percentages carry about ±7% thermal confound.
- **fp8 caveats.**
  - The fp16→fp8 cache conversion runs once, outside the timed region, in both harnesses (`experiments/energy_knobs_decode/src/decode_main.cu:125-126`; `experiments/keb_integration/ours.py:276-277`). Its cost is not in the energy numbers.
  - keb's GB/s for fp8 rows counts fp16-equivalent bytes (`experiments/keb_integration/ours.py:308`), hence values like 1584 GB/s above the 863 GB/s DRAM peak. Own-harness GB/s uses the real fp8 bytes.
  - Accuracy was measured only on random N(0,1) K/V (own harness Q ~ N(0,4), `experiments/energy_knobs_decode/src/decode_main.cu:107-111`). It checks 4 heads (own) or all heads (keb). No real-model quality numbers exist.
- **L2-resident shapes.** The L40S L2 is 96 MB (`l2_kb`=98304 in `experiments/energy_knobs_decode/results/knobs/attn_default.csv:2`). B=16, L=1024 (67 MB of KV) and B=1, L=4096 (16.8 MB) fit in L2.
  - D4 L=1024 reports 1871.4 GB/s, above DRAM peak (`experiments/energy_knobs_decode/results/results_decode.csv:6`).
  - Do not use these rows for DRAM-bound claims. The B=1 L=4096 split-KV gain (−69.8%) is in this regime.
- **Nsight clocks.** Own Nov `ncu_full` profiles ran at ncu's locked base clock (~1065 MHz, e.g. `experiments/final_results/l40s_final/ncu_full/decode_D4_sms0_details.csv:3`), not at the ~2.5 GHz default. The `_1095MHz` files used `--clock-control none` (`experiments/final_results/l40s_final/ncu_full.log:179`, `:196`) yet report 1095 MHz. keb ncu (`experiments/final_results/l40s_keb/ncu/profile_decode.csv`) ran at ~2508–2519 MHz.
- **Variance.**
  - keb repeats are tight for all-SM rows: D4 L=16k is 0.448583–0.448611 J.
  - The sms32 rows spread 1–3%: D4/sms32 L=32k is 1.048257–1.077385 J (`experiments/final_results/l40s_keb/decode_3_decode_gqa.csv:6`, `:17`, `:24`).
  - Own-harness trial std is 1–3%: D4 L=16k is 445.788 ± 9.38 mJ (`experiments/final_results/l40s_final/decode8/results_decode.csv:6`).
  - Oct block-to-block differences (same configuration, two blocks of rows) are up to 3.4%: D4 sms=142 at 900 MHz is 309.781 mJ at `experiments/energy_knobs_decode/results/results_decode.csv:72` vs 320.776 mJ at `:143`.
  - Many keb fp8 rows carry the `sm_clock_drift` flag. No rows failed: all `pass`=1 and all keb `status`=ok.
- **Unreliable clock readings in the knobs run.** Some power-limit rows report `sm_mhz` of 210, 348 or 516 MHz (`experiments/energy_knobs_decode/results/knobs/rows_pl200.csv:5`, `experiments/energy_knobs_decode/results/knobs/rows_pl150.csv:2`, `:6`) while running at normal bandwidth. These are single NVML samples, so do not quote them.
- **Not measured:**
  - decode under power limits;
  - the energy cost of a clock switch;
  - clock changes by any route other than `nvidia-smi`;
  - memory-clock locks: the L40S supports only 9001 and 405 MHz (*Memory clock*);
  - SM clocks below 900 MHz for the fp8 rungs (D5, D7), MHA, other KV lengths and B=1. The below-900 MHz sweep covered D4, D6 and torch SDPA at B=16, L=16k only.
- **Predictor files present but not used.** `experiments/rigor_checks/rigor/predict_cap.py`, `experiments/rigor_checks/rigor/model_test.py`, `experiments/rigor_checks/rigor/ci.py` and `experiments/rigor_checks/final_figures/model.json` (a fitted power model, e.g. `"model_median_err_pct": 1.056…`). Their figures would be (PREDICTED), and no decode claim above relies on them. `experiments/rigor_checks/rigor/ci.py` prints D7-vs-D4 confidence intervals but saves no output file.

### Transformer layer: caveats

- **Trials:** both own-harness stages used `--trials 3` (e.g. `experiments/final_results/l40s_final/layer_fused.log:1`, `experiments/final_results/l40s_final/coloc_new.log:1`), not 5 as `experiments/final_results/README.md` says; keb used 3 repeats.
- **Noise floor (own harness):** the `best_tol*` rows in the final runs re-measure the same all-native plan (`--mechs none`), so they show the run-to-run spread: prefill `experiments/final_results/l40s_final/layer_fused/results_layer_a9_d4.csv:2` 7023.91, `:3` 6909.89, `:4` 6899.2 mJ (-1.8%); decode `experiments/final_results/l40s_final/layer_fused/results_layer_best_d6.csv:8` 511.949, `:9` 520.582, `:10` 517.564 mJ (+1.7%). Effects under ~2% in a single own-harness run are not resolved. Across stages, the "alone on all SMs" per-layer energy varied 6848.3-7075.8 mJ (prefill) and 510.14-524.52 mJ (decode): `experiments/final_results/l40s_final/coloc_new.log:17`, `:51`, `:83`; `experiments/final_results/l40s_final/dyn_split.log:16`; `experiments/final_results/l40s_final/coloc_tail.log:15`, `:56`.
- **Harness disagreement (README says l40s_final agrees in direction for every finding measured in both; not quite):**
  - Prefill clock lock: own final run `experiments/final_results/l40s_final/layer_clk/results_layer.csv:2` 6606.23 mJ at 1500 MHz vs `experiments/final_results/l40s_final/layer_fused/results_layer_best_d6.csv:2` 6977.72 mJ at default (-5.3%), but keb same-session +0.9% (`experiments/final_results/l40s_keb/layer_clk_2_layer_clk.csv`, medians above). The final `layer_clk` stage ran without a heat soak (`experiments/final_results/l40s_final/run.log:36` temp 31 C, `:38` temp 30 C; no soak.log line between 08:46 and 09:03; busy median 63 C vs 72-73 C for other stages; idle 64.5 / 74.3 W at `experiments/final_results/l40s_final/layer_clk.log:4`, `:119` vs ~104 W elsewhere), so its numbers are only comparable within that stage. The older own run shows -2.4% / -4.2% (`experiments/transformer_layer/results/results_block.csv:44`, `:58`).
  - Co-location magnitude: own fixed-work mixes -17% at 50% prefill vs keb -6.4% at 1x12 (and -8.5% vs -1.1% at ~75%, -10.5% vs -2.9% at ~25%: `experiments/final_results/l40s_final/coloc_new/results_mix_d6.csv:10` 0.915171, `:4` 0.894847). Same direction, 2-4x different size. keb one call = 1 prefill + N decode layers run with `--no-graph` and ends when both sides finish; own harness runs ~3 s of fixed work.
  - Softmax S8 (fp16 I/O) at 32768 columns: own `experiments/final_results/l40s_final/softmax_blk/results.csv:26` b256 49.6129 mJ is best vs `:28` b1024 54.0572 mJ; keb `experiments/final_results/l40s_keb/softmax_blk_2_softmax_blk.csv` b1024 median of `:10` 0.120887, `:14` 0.120784, `:26` 0.120819 = 0.120819 J is best vs b256 median of `:2` 0.137694, `:16` 0.139340, `:31` 0.138182 = 0.138182 J. Shapes differ (M=977 rows own vs 2048 rows keb).
- **keb default-clock rows in the clock sweeps are cooler:** soaks hit the 60 s limit at 50 C (`experiments/final_results/l40s_keb/layer_clk.log:10`) and 56 C (`experiments/final_results/l40s_keb/coloc_clk.log:10`) while locked rows ran at 58-75 C. This biases default rows low (temperature lever), so the decode lock savings are, if anything, understated and the prefill/co-location "lock does nothing" results could hide a small saving.
- **Old session (`OLD/`) differs from the final run:** idle 78.4 W (`experiments/transformer_layer/results/block.log:10`) vs ~104 W in the final run; native row-op kernels were slower there (`experiments/transformer_layer/results/results_block_kernels.csv:72` add_out native 335.438 µs vs 255.425 µs at `experiments/final_results/l40s_final/layer_fused/results_kernels_a9_d4.csv:12`). The large per-kernel SM-count "savings" for row ops in that session (e.g. `experiments/transformer_layer/results/results_block_kernels.csv:75` add_out gctx48 energy_vs_native 0.671947) may be recovering a slow native measurement rather than a real SM effect.
- **Power-limit session order:** limits were run 350 -> 300 -> 250 -> 200 W and the measured idle rose 79.1 -> 101.5 -> 107.0 -> 101.7 W (`experiments/transformer_layer/results/power_limits.log:7`, `:91`, `:175`, `:259`), so the 350 W control ran coolest; decode at 300 W (+2.9%) is probably drift, not the cap.
- **Idle power is not stable** (64.5-109.1 W across stages: `experiments/final_results/l40s_final/layer_clk.log:4`, `experiments/final_results/l40s_final/coloc_tail.log:49`), so any idle-subtracted (`energy_net_mJ`) comparison across stages is unreliable; all claims above use total energy.
- **`experiments/final_results/l40s_final/soak.log:7`** reports the layer_real soak as "33 -> 64 C", but the trace shows 75 C at 349 W just before that stage's first run (`experiments/final_results/l40s_final/gpu_trace.csv:3927` to `:3933`), so soak.log lines are not the final temperature.
- **Smoke-test CSVs (`KEB/check_5..9`) are not usable as numbers:** 0.5 s windows, no soak, 1 repeat (`experiments/final_results/l40s_keb/check.log:165`), and three rows report average power above the 350 W cap: `experiments/final_results/l40s_keb/check_5_check_layer_prefill.csv:4` fused_A9 7.17697 J at 417.3 W, `experiments/final_results/l40s_keb/check_7_check_coloc.csv:10` 9.69836 J at 414.9 W, `:11` 9.16474 J at 405.0 W.
- **Profiler-run energies differ:** under Nsight Systems the 1x12 co-location gave serial 11418.8 mJ and split 10239.0 mJ (`experiments/final_results/l40s_keb/timeline.log:14`, `:15`) vs 11834.8 / 11074.5 mJ in the normal run; do not quote the timeline numbers.
- **keb flags:** all prefill-layer rows `SwPowerCap;sm_clock_drift`; all D7 rows `launch_bound`; 1x35 co-location rows `launch_bound` (`experiments/final_results/l40s_keb/coloc.log:107` to `:112`); locked prefill rows `sm_clock_off_lock`.
- **Fixed-window co-location (`results_coloc*.csv`, `coloc 1`)** costs "serial" from the alone rates rather than measuring it; the fixed-work mixes (`results_mix*.csv`, `coloc 2`) measure serial directly and are the ones quoted for co-location energy.
- **Per-kernel clock schedules were never run as a layer** (no in-layer clock switching measured); the "Per-kernel clock" numbers are sums of per-kernel measurements and ignore switch cost.
- keb's decode-layer variant is named `D4_gqa` (`experiments/final_results/l40s_keb/layer_3_layer_decode.csv:2`) while `experiments/transformer_layer/README.md` describes the layer as MHA; not checked further.

### Conv and RTX PRO 5000: caveats

- **RTX PRO 5000 conv: what is and isn't measured.**
  - **First attempt, no data.** The cuDNN build failed (`results/RTX_5000/conv_and_bench_logs/prep.log:7` "nvcc fatal : Don't know what to do with ... libcudnn.so.9", `:10` exit=2), and the sweep died immediately (`results/RTX_5000/conv_and_bench_logs/conv.log:2` "scripts/run_sweep.sh: line 9: set: pipefail<CR>: invalid option name", Windows line endings; `:3` exit=2).
  - **Rerun, measured** (commit 68fa1f7, `results/RTX_5000/conv_rtx/`, conditions in the conventions):
    - whole calls and phase rows of C0–C4 and the six supported forced cuDNN algorithms (`results/RTX_5000/conv_rtx/results.csv`);
    - the torch baselines K0, NHWC, unfold+GEMM and TF32 (`results/RTX_5000/conv_rtx/results_torch.csv`);
    - correctness: 48 of 48 rows pass in each check file.
  - **Not measured on the RTX:**
    - input data: the run stopped inside step 4/4 (`results/RTX_5000/conv_rtx/run_rtx.log:705` on; the log ends mid-line at `:750`), and `results/RTX_5000/conv_rtx/results_dist.csv` has only normal inputs for 56x56 and 28x28;
    - Nsight Compute counters;
    - the clock sweep (no root).
  - **Unsupported:** `cudnn_direct` and fused `cudnn_winograd` on every layer (`results/RTX_5000/conv_rtx/check_gpu.log:4-5`, `:34-35`, `:64-65`, `:94-95`), so the RTX has 14 FP32 options per layer, not 15. K0 cannot be fused Winograd there, and which kernels it runs is unknown.
  - **What is not cited:** `results/RTX_5000/conv_rtx/README.md` is a copy of the L40S README, so its Status and Results sections are not cited.
- **Cross-GPU comparisons are cap-vs-cap, not clock-matched.** The RTX could not lock clocks (`results/RTX_5000/attention_layer_softmax_runs/run.log:16`, `:19`, `:25`, `:28`, `:36`: clock/power sweeps skipped). The L40S bench, attention, decode and layer rows used here are also at default clocks and mostly at the 350 W cap (L40S bench rows with SwPowerCap: 75/210 softmax_dram, 130/210 softmax_l2, 213/220 moe_dram, 190/220 moe_l2). The median RTX/L40S power ratio 0.857-0.877 is close to 300/350 = 0.857, so most of each energy ratio is (cap ratio) x (time ratio). Repeats differ: RTX bench 3 repeats vs L40S 5; RTX attention 3 trials vs L40S 5.
- **Reported power above the cap.** Harness `power_W` exceeds the 300 W limit for some short-call rows (RTX decode up to 345.471 W at `results/RTX_5000/attention_layer_softmax_runs/decode/results_decode.csv:5`, throttle 0; SM-count rows up to 333.665 W at `results/RTX_5000/attention_layer_softmax_runs/rows/results_sm.csv:20`), and the L40S shows the same pattern (405.567 W at `experiments/energy_knobs_decode/results/results_decode.csv:6`). Treat per-row power for ~50-300 us kernels as approximate. The RTX idle counter also disagrees with power readings by -32.6% (`results/RTX_5000/conv_and_bench_logs/keb_checks.log:6`-`:8`), while under load they agree (+0.8%, `:13`).
- **Idle and net energy.** RTX idle varies 44-81 W between runs (attention ladder 78.2087 W at `results/RTX_5000/attention_layer_softmax_runs/attention/results.csv:2`, torch SDPA 48.6647 W at `results/RTX_5000/attention_layer_softmax_runs/attention/results_torch.csv:2`, cold 44.114 W vs hot 77.1983 W in the cold/hot files above, co-location 76.3 W and 80.6 W at `results/RTX_5000/attention_layer_softmax_runs/coloc.log:8` and `:50`), so net energies are not comparable across RTX runs; this is why cold-vs-hot net energy has the opposite sign to total. Claims above use total energy for cross-run and cross-GPU comparisons. For the L40S clock sweep, each lock has its own idle (70.0-73.8 W) and the main sweep used 63.3892 W.
- **Not fully like-for-like:** decode D4's `nsplit` is chosen from the SM count (RTX 2, L40S 3 at B=16 Hkv=8); the "uniform_k" layer configs and the co-location splits use absolute SM counts, which are different fractions of 110 vs 142 SMs; the L40S A9 non-causal rows come from a separate, cooler run (`experiments/attention/results/results.csv:112`-`:116`, 48-73 C vs 65-77 C for A0-A8); L40S causal N=4096 appears in two runs (`experiments/attention/results/results.csv` lines `:90-100`, `:153-164`) and the ratios above use their median.
- **Conv harness mix:** forced cuDNN algorithms are measured by `conv_bench` (C++ legacy cuDNN API) and K0/NHWC/TF32/unfold by `experiments/conv/scripts/bench_torch.py`; both use the same idle (63.39 W, `experiments/conv/run_all.log:343`, `:516`) and protocol, but the K0-vs-forced-cuDNN gap (1.65-1.96x) mixes harnesses. `cudnn_direct` is unsupported on all four shapes (e.g. `experiments/conv/run_all.log:89`). The RTX rerun uses the same split (`results/RTX_5000/conv_rtx/run_rtx.log:462` energy sweep, `:632` torch baselines).
- **Conv counters are from default clocks** (README); byte, FLOP and instruction counts are used here, never ncu times. C4 phase rows don't add up at 56x56: whole call `experiments/conv/results.csv:9` 590.613 us vs phases `:10`-`:13` 2.24588 + 170.519 + 315.748 + 157.153 = 645.67 us, so phase energies are breakdowns only.
- **Input-distribution confound:** the zeros rows ran last and cooler (e.g. C3 28x28 temp 71 C normal `experiments/conv/results_dist.csv:17`, 69 C relu `:69`, 58 C zeros `:121`), so part of the zeros power drop may be lower leakage at lower temperature.
- **Clock sweep at high locks is partly cap-limited:** 14 of 100 `experiments/conv/results_clocks.csv` rows and 4 of 10 `experiments/conv/results_clocks_torch.csv` rows have `throttle_mask` 4 (all at the 2100/1800/1500 MHz locks), with `sm_mhz` below the lock.
- **`experiments/softmax_rtxpro5000/results/pro5000/` holds only `experiments/softmax_rtxpro5000/results/pro5000/winner_map.csv`;** the README there lists `results_pro5000.csv`, `validate.csv`, `ncu_metrics_*.csv`, which are not in the repo, so its claims can't be checked from data here. The one file present says the fastest and lowest-energy softmax kernel disagree in 3 of 10 (regime, N) cells, with the fastest costing at most 2.71% more energy (`experiments/softmax_rtxpro5000/results/pro5000/winner_map.csv:4`).
- **Older conv run:** `experiments/conv/old_run_nov2/` was not used (README: it sat at the 350 W cap and lacked forced-cuDNN rows).

### MoE model: caveats

- **Energy model numbers that have no committed result file:**
  - the fitted costs (DRAM 145 pJ/B, L2 32 pJ/B, shared memory 301 pJ, P0 and g(f))
  - the "old fit" baseline column
  - the power-limit predictions (section 5)
  - the keb-rerun test with a model fitted without the rerun (section 6)
  - the one-attention-config-held-out tensor-core test (section 3)
  - the with/without-rerun comparison

  All of these exist only as tables in `experiments/profiling/README.md` copied from stdout. `results/NVIDIA_L40S/energy_model.csv` holds only the leave-one-workload-out predictions of the main model. Everything above is recomputed from the CSV only.
- **energy_model.csv rows:** keb rows are medians over rounds (`scripts/energy_model.py` lines `:111-119`, `:269-276`). Own-harness attention, conv and layer rows are each one row as the harness wrote it (`measured()`, line `:280`). There are no confidence intervals. The paired-repeat CI script (`experiments/rigor_checks/rigor/ci.py`) has no output.
- **Power error in energy_model.csv** (`power_pred_w`) is at the *predicted* clock and time. The README's "power at measured time and clock" metric is not in the CSV.
- **Data-dependent power:** the energy model uses counts (bytes, instructions), which are identical for random and real or bf16 inputs. By construction it predicts no change for the measured 9–12% bit-pattern effect. All of its training data used random fp32 or fp16 inputs. This is an inference from the model's form (`scripts/energy_model.py` lines `:7-18`); it was not tested.
- **Kernels whose time does not follow the time model** are the repeated failure mode of both the predictor and the energy model's time term: R2_reg_topk slows less than predicted at low clocks, while decode on 32 SMs, fp8 decode, torch_fp16 softmax, the layer's decode o_gemm and real MoE serving decode slow more than predicted.
- **Capped tensor-core work** (attention, conv, layer prefill GEMMs) is under-predicted by 12–16%. Conv has only 10 capped rows, and the cap state is right for 20% of them (C3).
- **`report.txt` is stale:** dated 25 Oct 2026 (`git log`). It covers 330 rows of `results/NVIDIA_L40S/profile_energy.csv` (`report.txt:3`), while the file now has 550 rows (MoE rows added 8 Nov). Its linear-fit coefficients describe an older dataset, and its default-clock fit mixes capped-boost behaviour with a different row set.
- **The clock predictor** uses one calibration kernel's power curve. It ranks clocks and does not predict joules. Default clocks and the cap are outside its scope.
- **Serving noise:** the prompt mix (16×2048×16) decode varies a lot between rounds (range/median):
  - Granite: up to 37.6% at 1500 MHz, 35.8% at 1200 MHz
  - OLMoE: 10.3–20.7% across settings

  Computed from `serve_*.csv` (groupby mix, phase, setting, then (max−min)/median of `energy_j`). Settings within a few points on that mix are not separable.
- **Serving runs** use eager Hugging Face (`model.generate`), not CUDA graphs or a serving engine, with 3 rounds per setting.
- **Batch size in serving is confounded:** batch 16 and batch 32 come from different mixes, which also change prompt length (2048 vs 512/128) and generation length (16 vs 128/512).
- **Routing share** comes from one middle layer measured part by part, scaled by the MoE layer count. It is an upper bound on what swapping the routing kernel could save.
- **Real-logit runs** use 256 MB and 16 MB logit tensors, far larger than the logits of one real forward pass (16,384 prefill tokens or 32 decode tokens × 32 or 64 experts; see *Routing's share of a real model*). So the 9–12% applies to routing kernels at benchmark sizes. In a real forward pass routing is under 1% of energy anyway.
- **Not covered:** no result file exists for the fp8 KV-cache quality or error checks. The Nsight profiles in `experiments/moe_model/results/profiles/` are inputs to `experiments/moe_model/predict_serve.py`; only its output `experiments/moe_model/results/predict_serve.csv` is cited.
- **End-to-end test, what is fitted:** Granite's decode time at default clocks is fitted, not predicted. The CPU term is chosen so that it matches exactly (`experiments/moe_model/results/predict_serve.csv:7`, `:17`, `:27`). Every locked-clock number, every prefill number and every OLMoE number is a prediction.
- **End-to-end test, prompt-mix noise:** the measured side has 3 rounds per setting, and the prompt mix's decode is the noisiest (see *Serving noise* above). Granite prompt's measured decode step costs 4.0205 J at 1500 MHz and 4.0559 J at 1200 MHz (`experiments/moe_model/results/predict_serve.csv:9`, `:10`), more than the 3.1428 J at 1800 MHz (`:8`) and close to default's 4.1341 J (`:7`). So the prompt-mix regrets (10.5% Granite, 1.0% OLMoE) carry that noise.
- **End-to-end test, scope:** one decode step is profiled per (model, mix), and a batch is extrapolated as one prefill plus G−1 identical decode steps (`experiments/moe_model/predict_serve.py:148-161`). The clock picks are scored on the five measured settings only (default, 1800, 1500, 1200, 900 MHz).

### Below-900 MHz sweep: caveats

- **Anchor drift between sessions.** The below-900 sweep's 900 MHz anchors are 3.7% to 7.2% above the earlier sweeps' 900 MHz medians for the same 21 kernels.
  - **Default rows.** 14 of the 21 default rows are within ±1% of the earlier sweep. The other 7 drifted +2.6% to +4.7%: softmax S5, S7 and torch, and LayerNorm L1, L2, L3 and torch. These ran entirely or partly below the power cap at default (0 or 4 of 5 rows flagged `SwPowerCap`). Where default rows sit at the 350 W cap, energy ≈ 350 W × time, so temperature does not move it. MoE R5 and decode SDPA also ran mostly below the cap at default and did not drift.
  - **Temperature at 900 MHz.** The GPU ran 6–10 °C hotter this time: median `temp_c_max` 66–73 °C against 56–64 °C. In the earlier row-op sweeps the 900 MHz temperature was still rising across the 5 repeats, by 3–8 °C. Now it moves at most 2 °C. Example, LayerNorm L1 at 900 MHz:
    - earlier: 56, 56, 57, 59 and 59 °C (`results/NVIDIA_L40S/layernorm_clocks.csv:304`, `:309`, `:317`, `:321`, `:329`);
    - now: 67 °C in all five repeats (`results/NVIDIA_L40S/layernorm_clocks_low.csv:27`, `:32`, `:40`, `:46`, `:49`).
  - **Effect on the 900-vs-default saving.** It is 2.4–4.3 points smaller in this session for 18 of the 21 kernels. Example, softmax S2: −23.9% now (default `results/NVIDIA_L40S/softmax_clocks_low.csv:3`, `:10`, `:22`, `:33`, `:36` → median 242.196 mJ; 900 MHz `:44`, `:50`, `:62`, `:69`, `:78` → median 184.361 mJ). Before it was −27.3% (default `results/NVIDIA_L40S/softmax_clocks.csv:9`, `:19`, `:25`, `:35`, `:54` → median 242.226 mJ; 900 MHz `:541`, `:547`, `:563`, `:567`, `:586` → median 176.111 mJ). For softmax S5, S7 and torch the saving is within 1.4 points, because their default rows drifted too.
  - So the 900-vs-default savings quoted from the earlier sweeps in §7 carry a session effect of about 3–4 points.
  - Evidence (command LC2, every kernel): `python -c "import pandas as pd;[print(n[:9],v[:16],'default %+.1f%% (SwPowerCap %d/%d), 900 %+.1f%% | 900 vs default now %+.1f%% before %+.1f%% | tmax 900 now %d before %d | by repeat now %s before %s'%(100*(e(x,0)/e(y,0)-1),x.get_group(0)['flags'].fillna('').str.contains('SwPowerCap').sum(),len(x.get_group(0)),100*(e(x,900)/e(y,900)-1),100*(e(x,900)/e(x,0)-1),100*(e(y,900)/e(y,0)-1),x.get_group(900).temp_c_max.median(),y.get_group(900).temp_c_max.median(),list(x.get_group(900).sort_values('repeat').temp_c_max.astype(int)),list(y.get_group(900).sort_values('repeat').temp_c_max.astype(int)))) for n,o in [('softmax_clocks_low','results/NVIDIA_L40S/softmax_clocks.csv'),('layernorm_clocks_low','results/NVIDIA_L40S/layernorm_clocks.csv'),('moe_clocks_e8_low','results/NVIDIA_L40S/moe_clocks_e8.csv'),('decode_clocks_low','experiments/final_results/l40s_keb/decode_clk_1_decode_clk.csv')] for a,b in [(pd.read_csv(f'results/NVIDIA_L40S/{n}.csv'),pd.read_csv(o))] for a,b in [(a.assign(lock=a.sm_lock_mhz.fillna(0).astype(int)),b[(b.M==a.M.iloc[0])&(b.N==a.N.iloc[0])&(b.status=='ok')].assign(lock=lambda z:z.sm_lock_mhz.fillna(0).astype(int)))] for e in [lambda g,k:g.get_group(k).energy_per_call_j.median()] for v in a.variant.unique() for x,y in [(a[a.variant==v].groupby('lock'),b[b.variant==v].groupby('lock'))]]"`
- **Part of the below-900 MHz saving is the GPU running cooler.** At the best clock the median `temp_c_max` was lower than at 900 MHz:
  - 2–7 °C lower for 11 of the 13 kernels with a real gain. Example, LayerNorm L1: 67 °C at 900 MHz (`results/NVIDIA_L40S/layernorm_clocks_low.csv:27`, `:32`, `:40`, `:46`, `:49`) against 63 °C at 600 MHz (`:78`, `:82`, `:88`, `:96`, `:97`).
  - 10 °C lower for softmax S7 at 300 MHz and 17 °C lower for S5 at 210 MHz (command LC1, last two columns).
  - Once the GPU settles, that cooling is real. But the L40S has no fan of its own (`experiments/final_results/l40s_final/probe/nvidia-smi-q.txt:96` Fan Speed N/A) and is cooled by the server's airflow. So the size of the gain depends on the server, and where the minimum lies carries over better than how big it is.
  - At the +0.37% energy per °C measured at 1500 MHz (*Temperature and heat soak*), 2–7 °C would account for roughly 0.7–2.6 points of the 1.3–6.2% gains (derived, one-kernel extrapolation).
- **The `launch_bound` flags on the decode layer at 600–1200 MHz are a false alarm.** Energy and time are not affected, and the decode layer should not be described as launch-bound.
  - All 24 decode-layer rows at 600, 750, 900 and 1200 MHz carry the flag. Their `host_s_per_call` is 1.794 ms at 1200 MHz (`results/NVIDIA_L40S/layer_decode_clocks_low.csv:9`) and grows as the clock falls, to 3.521 ms at 600 MHz (`:27`).
  - At 450 MHz and below it reads 27–28 µs and the rows are not flagged (`results/NVIDIA_L40S/layer_decode_clocks_low.csv:32` 450 MHz, `:44` 210 MHz). At default it is 1.021 ms (`:2`).
  - The CPU cost of a launch cannot depend on the GPU's SM clock, so keb's host-time probe is waiting on the GPU in that range.
  - The earlier layer sweep has the same flag at 1200 MHz (`experiments/final_results/l40s_keb/layer_clk_1_layer_clk.csv:31`, 1.794 ms) and 1500 MHz (`:22`, 1.492 ms), but not at 1800 MHz (`:13`, 1.294 ms).
  - Energy and time per call change smoothly across the flagged and unflagged clocks: D4 takes 2052.7 µs at 600 MHz (flagged) and 2303.6 µs at 450 MHz (not flagged); see *Transformer layer: One SM clock for the whole layer*.
  - Evidence (command LC3): `python -c "import pandas as pd;[print(f,d[d.variant.isin(['D4_gqa','D6_unroll2'])].assign(lock=d.sm_lock_mhz.fillna(0).astype(int),lb=d['flags'].fillna('').str.contains('launch_bound')).groupby('lock').agg(host_ms=('host_s_per_call',lambda x:round(x.median()*1e3,3)),gpu_us=('time_per_call_s',lambda x:round(x.median()*1e6,1)),launch_bound=('lb','sum'),rows=('lb','size')).to_string()) for f in ['results/NVIDIA_L40S/layer_decode_clocks_low.csv','experiments/final_results/l40s_keb/layer_clk_1_layer_clk.csv'] for d in [pd.read_csv(f)]]"`
- **Scope.** Only kernels that were cheapest at 900 MHz were re-measured, all at DRAM-sized shapes, plus the decode layer. Kernels whose earlier minimum was at 1200 MHz or above were not re-measured: L2-resident row ops, MoE at 64 and 256 experts, fp8 decode, attention and the prefill layer. Each kernel's below-900 MHz minimum comes from one session with 3–5 repeats per clock.

## Appendix: per-area setup and step definitions

Copied from each area's working notes; these define the variants, shapes and harnesses named above.

### Row ops

**Conventions.** Every number is measured unless marked (PREDICTED). Energy = `energy_per_call_j`, time = `time_per_call_s`, power = `avg_power_w`, one row per round; every shape/variant/clock was measured in 5 rounds and the claims use the median of the 5 (all 5 rows cited, or a runnable command given). Line numbers are physical lines (header = line 1); for every CSV cited here the file has exactly rows+1 lines (no multi-line fields), and the cited lines were re-read. All custom kernels ran at block size 256 (`/b256`); "default" = SM clock unlocked, power limit 350 W; "DRAM shape" = 256 MB fp32 input (too big to stay in L2), "L2 shape" = 16 MB fp32 input. Commands run from the repo root with the system `python` (pandas 2.2.2). Percent changes are derived as new/old − 1 from the medians shown.

What the ladder steps change (from `csrc/*/kernels.cu` comments, `results/NVIDIA_L40S/kernel_energy_explained.md`, `keb/workloads/moe.py`):
- Softmax: S0 one thread per row, 3 passes → S1 online softmax (2 passes) → S2 one block per row, shared-memory tree → S3 warp-shuffle reduction → S4 float4 loads (from S3) · S5 one warp per row (from S3) · S6 row cached in shared memory, one global read (from S3) · S7 `__expf` + one reciprocal (from S3) → S8 = S7 with fp16 storage, fp32 math.
- LayerNorm: L0 one thread per row → L1 block per row, smem tree → L2 warp shuffles → L3 float4 loads/stores.
- MoE routing (softmax → top-k → renormalise; k = 2/4/8/8 for 8/16/64/256 experts): R0 one thread per token, full softmax → R1 top-k on logits (skip full softmax) → R2 one pass, register top-k → R3 a whole warp per token → R4 G lanes per token, G sized to E (G = min(32, pow2(E/4)), so G = 32 = R3 at E = 256) → R5 R4 + float4 loads → R6 R5 with fp16 I/O. `torch` = Hugging Face Mixtral routing (softmax → top-k → renormalise), `torch_logit_topk` = top-k first. Fusion ablation: `R5_split_norm` (kernel 1 writes M×k raw top-k logits, kernel 2 normalises), `R5_split_softmax` (kernel 1 writes the full M×E softmax, kernel 2 does top-k).

### Attention

Scope: fp16 attention prefill, H = 32, B = 4 unless stated, on one NVIDIA L40S (350 W power limit), three measurement sources:

* **own harness, day 2** (`experiments/attention/results/day2/`): full ladder A0–A9, 5 trials, one aggregated row per config. (The top-level `experiments/attention/results/` files `results.csv`, `results_torch.csv`, `results_clocks.csv`, `results_clocks_torch.csv`, `check_a9.csv`, `ncu_metrics.csv`, `ncu_metrics_a9.csv`, `clocks.log`, `quick.log`, `sweep.log`, `sweep_causal.log` are byte-identical to their day2 copies; `check_normal.csv`/`check_peaked.csv` differ: day2 has 598 rows, the top level 340. Day2 additionally has the B=1/B=8, D=128, causal-clock and causal/D=128 ncu files.)
* **own harness, final run** (`experiments/final_results/l40s_final/`): A6, A8, A9, A10a–e and torch flash/cuDNN in one session, 3 trials, plus Nsight Compute "full" profiles (`ncu_full/`, taken with ncu's clock control, SM ≈ 1065 MHz).
* **kernel-energy-bench (keb)** (`experiments/final_results/l40s_keb/`): the reference harness per `experiments/final_results/README.md`; 3 repeats per variant, one row each, so every keb number below is the **median of 3 rows** (all rows cited). keb's own ncu profiles are in `l40s_keb/ncu/` (taken with clocks unlocked).

Energy is **total** energy per call (not idle-subtracted) everywhere unless "net" is said. All numbers are measured; nothing here comes from a predictor. Derived values (ratios, %) are computed from the cited numbers and labelled as such. "Line" = 1-based physical line, header = line 1.

What each rung changes (from `experiments/attention/README.md` and the variant list in `experiments/final_results/l40s_final/probe/attention_variants.txt`): A0 naive unfused (3 kernels, S×S matrix in DRAM) → A1 smem-tiled GEMMs → A2 warp-shuffle online softmax pass (best unfused) → A3 fused, thread per query row, K/V from global → A4 fused, K/V tiles in shared memory (FlashAttention-1, CUDA cores) → A5 WMMA tensor cores → A6 `mma.sync` with Q/S/P/O in registers (FlashAttention-2 dataflow) → A7 A6 + double-buffered `cp.async` → A8 A7 + `exp2`/`ex2.approx` → A9 A6 + `exp2` without `cp.async`. A10a–e start from A9: A10a = `cp.async` with half-size (32-key) tiles, A10b = `ldmatrix.x4`, A10c = 128 query rows per block (8 warps), A10d = A10c + x4, A10e = all three (definitions: comment block in `experiments/attention/src/kernels.cu` lines `:705-712`).

### Decode

Every number below is a measured result (nothing here is PREDICTED). Energy is total board energy (NVML energy counter), not idle-subtracted, unless a line says "net".

**Sources and how they are cited**
- **keb**: `experiments/final_results/l40s_keb/`. This is the kernel-energy-bench harness, which `experiments/final_results/README.md` names as the reference. It runs 3 shuffled repeats per configuration. Its own summary tables in `decode.log` / `decode_clk.log` print the per-column median of the 3 repeats in mJ and µs. The CSVs give per-repeat values in J (`energy_per_call_j`) and s (`time_per_call_s`). I quote a keb median as "log line (median) + the three CSV rows".
- **own (Nov)**: `experiments/final_results/l40s_final/`, our C++ `decode_bench`, 24 Nov 2026. It reports the mean of 5 trials (`decode8`) or 3 trials (`decode_clk`), and `energy_mJ_std` is given.
- **own (Oct)**: `experiments/energy_knobs_decode/results/`, the same harness on 31 Oct 2026 with the older D0–D4 kernel code (commit bb6074f). Every configuration was run twice, in two blocks of rows. Where I use it, I give both rows.
- Default shape unless stated: B=16, Hq=32, Hkv=8 (GQA ratio 4), D=128, fp16 Q/K/V/O, all 142 SMs, default clocks, 350 W power limit.
- What each rung changes (from the rung comments in `experiments/energy_knobs_decode/src/decode.cuh:4-16`):
  - D0: 3 unfused kernels.
  - D1: fused, one warp per key, D/32 halves per lane.
  - D2: 16-byte vector loads.
  - D3: split-KV (Flash-Decoding) plus a combine kernel.
  - D4: one block serves all 4 query heads of a KV head (GQA sharing).
  - D5: D4 with an fp8 e4m3 KV cache (no scale).
  - D6: D4 with 2 keys loaded per lane before use (more loads in flight).
  - D7: D5 + D6.

### Layer

Scope: one Llama-2-7B-sized layer (d=4096, 32 heads x 128, GELU MLP 11008, fp16) on the NVIDIA L40S (142 SMs, 350 W limit).
Prefill = 4 sequences x 2048 tokens, causal. Decode = 16 sequences, 1 new token, KV cache 4096.
All numbers are measured (total energy, not idle-subtracted) unless marked otherwise. Nothing below comes from a predictor.

Path prefixes used below (all repo-relative):
- `FIN` = `experiments/final_results/l40s_final` (own C++ harness, 24 Nov 2026, `--trials 3`)
- `KEB` = `experiments/final_results/l40s_keb` (kernel-energy-bench, 3 shuffled repeats; README calls this the reference)
- `OLD` = `experiments/transformer_layer/results` (earlier own-harness session: SM-count sweep, 6 clocks, power limits, mixes)

Unit notes: keb CSVs store `energy_per_call_j` (J) and `time_per_call_s` (s); keb logs print the per-variant median in mJ / µs.
Own-harness CSVs store `energy_mJ` / `time_us` (layer) or `energy_J` / `time_s` (co-location windows). Percentages are
derived as (a/b - 1) x 100 from the cited values. "Median of 3" always lists all three repeats.

### Conv/RTX

Conventions
- Paths are repo-relative; `file:N` is the 1-based physical line (header = line 1). Within one bullet, `:N` repeats the last-named file.
- "Energy" is total energy per call (`energy_mJ` / `energy_per_call_j`). "Net" means total minus that run's idle W x time. All numbers are measured; nothing here comes from a predictor.
- **Conv conditions (all `experiments/conv/` rows unless stated):** NVIDIA L40S, SM clock locked at 1200 MHz, `throttle_mask` 0 on every energy row, one idle value of 63.3892 W (`experiments/conv/run_all.log:69`), ResNet-50 3x3 layers at batch 32, stride 1, pad 1, FP32. `experiments/conv/results.csv` / `experiments/conv/results_torch.csv` rows aggregate 5 trials (`trials` column = 5); `experiments/conv/results_dist.csv` and the clock sweep use 3. Layer names: 56 = 56x56x64, 28 = 28x28x128, 14 = 14x14x256, 7 = 7x7x512. All four layers do 7.40 GFLOP (useful).
- **RTX conditions:** RTX PRO 5000 Blackwell (110 SMs), no clock lock (default boost), 300 W power limit. The L40S rows used for comparison are also unlocked default clocks (350 W limit) unless stated.
- **RTX conv conditions (`results/RTX_5000/conv_rtx/`, rerun at commit 68fa1f7):**
  - Same four layers, batch and FP32 tolerances as the L40S run; 5 trials per row.
  - Default clocks: no root, so no locks. `sm_mhz` is 1765–2587 MHz across rows, different per kernel.
  - 300 W cap. Every whole-call and torch row has `throttle_mask` 4 at 292.2–304.8 W, so energy ≈ 300 W × time and RTX energy ratios equal time ratios.
  - One idle value, 56.4904 W (`results/RTX_5000/conv_rtx/run_rtx.log:199`). torch 2.11.0 and cuDNN 9.19 (91900) (`results/RTX_5000/conv_rtx/run_rtx.log:633`).
  - `results/RTX_5000/conv_rtx/README.md` is a copy of the L40S README: its Status and Results sections are L40S numbers, so for the RTX only the CSVs and `results/RTX_5000/conv_rtx/run_rtx.log` are cited.
  - The L40S conv rows are locked at 1200 MHz and run below the cap. Any RTX/L40S conv energy ratio therefore mixes GPU and clock. The RTX claims below compare rankings and within-GPU ratios, and label any cross-GPU ratio.
- What each conv rung changes: C0 naive direct (one thread per output, every read from global memory) -> C1 tiled direct (8x8 output tile + halo and the filter slice in shared memory) -> C2 explicit im2col buffer + tiled SGEMM -> C3 implicit GEMM (same SGEMM, B tile gathered on the fly, no buffer) -> C4 Winograd F(2x2,3x3) (filter/input transforms, 16 batched SGEMMs, output transform). Tensor cores appear only in the torch TF32 baseline (it changes precision). **No rung fuses bias/ReLU, so that lever was not tested.**

### Model/MoE

Conventions
- Paths are repo-relative; `file:LINE` is the 1-based physical line (header = line 1). Every cited line was re-opened with `awk 'NR==k'` or `grep -n` before writing.
- **(PREDICTED)** marks a number the energy model (`scripts/energy_model.py`) or the clock predictor (`experiments/profiling/predict_clock.py`) produced. Everything else is measured.
- In `results/NVIDIA_L40S/energy_model.csv`, the **predicted** columns are `capped_pred, f_pred, time_pred_s, power_pred_w, energy_pred_j` and the derived `energy_err_%`. The **measured** columns are `capped, f_meas, time_s, power_w, energy_j`. Each row is a leave-one-workload-out prediction: the model was fitted without the row's workload (script lines `:583-630`). There are 1,325 rows; data starts at line `:2`, so line = pandas index + 2 (checked: `wc -l` = 1326).
- In `results/NVIDIA_L40S/clock_prediction_*.csv`, `roofline_opt`, `serial_opt` and `*_time_err_%` are **PREDICTED**. `measured_opt` is measured. `*_regret_%` is the measured energy at the predicted clock against the measured best.
- Commands run from the repo root with system `python` (pandas 2.2.2). I ran each one and the output matched what is quoted here.

### Below-900 MHz sweep

**Below-900 MHz sweep.** One session (`results/NVIDIA_L40S/low_clocks.log` is the run's output), kernel-energy-bench harness. It re-measured the 21 kernels that were cheapest at 900 MHz in the earlier sweeps:
- softmax S2–S8 and torch, and LayerNorm L1–L3, torch and torch_fp16, at 16384×4096 (`results/NVIDIA_L40S/softmax_clocks_low.csv`, `results/NVIDIA_L40S/layernorm_clocks_low.csv`);
- MoE routing R1, R2 and R4–R6 at 8388608×8 (`results/NVIDIA_L40S/moe_clocks_e8_low.csv`);
- decode D4, D6 and torch SDPA at B=16, L=16k (`results/NVIDIA_L40S/decode_clocks_low.csv`).

It also measured the decode layer (D4 and D6, 16 sequences × KV 4096, `results/NVIDIA_L40S/layer_decode_clocks_low.csv`).

Every kernel ran at default, 900, 750, 600, 450, 300 and 210 MHz; the decode layer also ran at 1200 MHz. Default and 900 MHz are same-session anchors, and new clocks are compared with them. Row ops have 5 repeats per clock; decode and the layer have 3.

All 741 rows are `ok` and no row carries `sm_clock_off_lock`. `mem_mhz_min` and `mem_mhz_max` are 9001 MHz and `power_limit_w` is 350 W in every row (command LC0: `python -c "import pandas as pd,glob;d=pd.concat([pd.read_csv(f) for f in sorted(glob.glob('results/NVIDIA_L40S/*_low.csv'))]);fl=d['flags'].fillna('');print(len(d),(d.status=='ok').sum(),fl.str.contains('sm_clock_off_lock').sum(),d.mem_mhz_min.min(),d.mem_mhz_max.max(),d.power_limit_w.unique())"` → `741 741 0 9001 9001 [350.]`).

