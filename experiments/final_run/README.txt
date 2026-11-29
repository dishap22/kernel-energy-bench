Eval 3 final GPU runs
=====================

One script, run_final.sh, for BOTH GPUs. It finds out by itself what the machine allows
(root or not, ncu, torch) and skips what it cannot do. It is resumable: if a slot ends, run the
same command again next slot and it carries on after the last finished stage.

L40S (root)
-----------
  python3 -m zipfile -e final_pack.zip ~/      (or: tar xzf final_pack.tgz -C ~/)
  cd ~/final
  sh run_final.sh probe                        # 1-2 min, prints what it found (check CLOCK LOCK: YES)
  nohup sh run_final.sh > run.out 2>&1 &       # ~2 h 55 min, so it may need 2 slots (just rerun). Safe to log out. Watch: tail -f out/run.log
  sh run_final.sh list                         # what is done

RTX PRO 5000 (no root, SLURM box)
---------------------------------
Same commands, in ~/final on that machine. Root-only stages skip themselves. About 2 h 10 min, one slot.

Real Llama-2-7B weights (stage layer_real)
------------------------------------------
The script downloads only layer 0 + 8192 embedding rows (~370 MB) with python3, no packages needed.
If the GPU machine has no internet, run this on your laptop first and copy the folder next to run_final.sh:
  python3 tools/get_llama_layer.py             # -> llama_l0/   (scp -r llama_l0 server:~/final/)
If it was missing during a run, copy it over and run:  RETRY=1 STAGES=layer_real sh run_final.sh

Outputs (per machine)
---------------------
  final_results_<gpu>.tgz     all CSVs and logs (small)
  ncu_reports_<gpu>.tgz       the Nsight Compute reports (big; only if you want to open them in the GUI)

Stages (priority order, minutes)
--------------------------------
  probe         2   root? clock lock? ncu? torch?
  build        10   all harnesses for this GPU, then a heat soak
  check         4   correctness of A8, A9, A10a-e: normal + peaked inputs, full + causal, D 64 + 128
  attn10       15   A10a-e vs A9 / A8 / A6 and torch flash / cuDNN, same session; also the layer's shape
  decode8      12   D4 vs D5 (fp8 KV cache) vs D6 (more loads in flight) vs D7 (both); GQA, MHA, fewer SMs
  layer_fused  10   whole layer: unfused vs fused prefill (4 memory-only kernels removed), decode D4 vs D6
  coloc_new    15   co-location again (splits 24/32/48) with decode D4 vs D6, plus the 25/50/75 % mix
  dyn_split    12   dynamic split: a trace of changing prefill/decode mixes; per segment the cheapest split
                    (from a calibration run) vs serial and every fixed split, one energy window per policy
  layer_real   15   whole layer + co-location mixes with REAL Llama-2-7B layer-0 weights and real token
                    embeddings, next to the same run with random weights
  pair_coloc    8   co-locate a different pair: causal attention (compute-bound) + softmax (memory-bound)
  coloc_tail   16   ROOT: lower the clock for the decode-only tail after prefill finishes (1200, 1500 MHz)
  ncu_full     20   Nsight FULL set (stall reasons, source lines): A8-A10e, torch flash, decode D4/D5/D6,
                    and (root) decode on 32 SMs at 1095 MHz = the clock the co-located decode got
  clk_switch    3   ROOT: how long a clock change takes to actually happen on the GPU
  layer_clk    12   ROOT: fused layer + D6 decode at 1500 / 1200 MHz
  decode_clk   12   ROOT: D4-D7 clock curve, all SMs and 32 SMs
  softmax_blk   8   softmax with 512 / 1024-thread blocks (profile: <= 256 threads -> 1.42x DRAM bytes)

Knobs: BUDGET_MIN=170 (stop before a stage that would not fit), STAGES="attn10 decode8" (only these),
       PY=/path/to/python-with-torch, DEV=0, SOAK=0 (skip heat soak, not recommended), RETRY=1 (retry
       stages that could not complete last time), TAILS="1200 1500", LAYER_CLOCKS="1500 1200",
       LLAMA=/path/to/llama_l0, TRACE="0.75,0.25,0.5,0.1,0.9,0.5" (prefill share of each trace segment).

Checks and status
-----------------
* Every new kernel was run on the CPU emulator against an FP64 reference before any GPU run:
  attention 126/126 (incl. A10a-e, causal, D=64/128, and 30 strided-layout cases for the fused layer);
  decode 60/60 (incl. D5-D7, native and k-SM launches; the fp8 codec round-trips all 254 codes).
* attention, decode, block (fused layer, cuBLASLt, real weights, dynamic split, attention+softmax pair) and
  clk_switch compile for sm_89 and sm_120 with CUDA 13.
* The weight download script was tested on a synthetic checkpoint (local file and HTTP range requests, byte-exact).
* Run on the L40S on 24 Nov 2026: all 16 stages completed, every correctness check passed.
  Results: experiments/final_results/l40s_final/ (see experiments/final_results/README.md).
