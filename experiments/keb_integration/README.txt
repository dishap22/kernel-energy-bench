Our part, measured with Disha's kernel-energy-bench (keb), unchanged
=====================================================================

Nothing in her repo is edited. keb_ours/run.py imports her keb package, adds our workloads to her
WORKLOADS dict in memory, and calls her keb.cli.main. So every number comes from her code:
  keb.runner.run_sweep  fp64 check before measuring, calibration, CUDA graphs (or --no-graph),
                        heat soak (<=120 s per shape), 2 s warm-up, 10 s windows, 3 shuffled repeats
  keb.measure           NVML energy counter + CUDA events, sampler flags (clocks, throttling, other processes)
  keb.gpu_settings      --sm-clocks via sudo -n nvidia-smi, reset afterwards
  keb.results           her CSV columns. "git" = her commit, "kernel_build" = sha of our libours.so
Our kernels are in keb_ours/build/libours.so (block/src/keb_api.cu), called through ctypes on PyTorch's
current stream, the same way her keb/kernel_lib.py calls her kernels.

Setup (in ~/final, next to the earlier package)
  tar xzf keb_pack.tgz            # adds keb_ours/ and updates block/src (main.cu, keb_api.cu)
  tmux new -s keb                  # (or tmux attach -t keb)
  cd ~/final
  sh keb_ours/run_keb.sh check     # ~5 min: builds libours.so, one short window per workload
  sh keb_ours/run_keb.sh           # the real run (~5 h 15 on L40S, resumable: 2 slots)
  sh keb_ours/run_keb.sh list
  Stopping: stop it any time (slot over, Ctrl-C, tmux closed). The run is cut into ~40 steps of 2-15 min;
  every finished step is kept, the clocks are reset, and keb_results_<gpu>.tgz is rewritten after each
  step. Next slot, the same command skips the finished steps. A step cut off halfway keeps its rows
  (*.interrupted_*.csv) and is rerun. 'sh keb_ours/run_keb.sh pack' remakes the tgz at any time.
Send back ~/final/keb_results_<gpu>.tgz.  Her repo is looked for at ~/kernel-energy-bench (KEB=... to change).

Workloads (shape MxN)
  attn_d64, attn_d64_causal, attn_d128, attn_d128_causal  B x S, H=32. A0-A10e, torch flash, torch cuDNN.
       Check: 32 sampled rows vs fp64, normalised max error <= 2e-2. A0-A2 skip shapes whose N x N
       scores don't fit.
  decode_gqa (32 q / 8 kv heads), decode_mha (32/32)       B x L, D=128. D0-D7, D4-D7 also on 32 SMs
       ("/sms32"), torch sdpa. fp8 rungs are checked against the fp8 cache; errors also list the error
       against the fp16 cache (norm_err_vs_fp16_cache).
  layer_prefill[_llama] (4x2048), layer_decode[_llama] (16x4096): whole layer, random or real
       Llama-2-7B layer-0 weights. Check: our fp64 CPU check of every kernel, fused vs unfused output.
  coloc, coloc_llama: one call = M prefill layers + N decode layers (1x4 ~ 75 % prefill time, 1x12 ~ 50 %,
       1x35 ~ 25 %). Variants: serial (taking turns), both_shared (two streams), split_dK (decode on K SMs,
       prefill on the rest, green contexts). The call ends when both sides are done.
  coloc_pair: attention + softmax rows, same idea (1x1, 1x3, 1x8).
  coloc_stacked: every win at once: fused prefill layer with A10d + decode layer with the fp8 cache (D7),
       taking turns vs co-located. Compare with coloc serial_D4 (plain A9 layer + D4, taking turns).
  layer_decode now also has D7_fp8_unroll2 (fp8 cache kept up to date by kv_append; checked against
       the dequantized fp8 values).
  Clock sweeps (her --sm-clocks, need sudo -n nvidia-smi): decode rungs, decode / prefill layer,
       attention A9 / A10d / flash / cuDNN at D128 causal, co-location serial vs split32.
  softmax_blk stage: her own softmax workload and kernels at blocks 256/512/1024 (plain scripts.run).

Profiler evidence (the "why" behind each number)
  ncu stage: Nsight Compute through HER scripts/profile.py functions (profile_config / build_csv, --set full +
       her EXTRA_METRICS + a few tensor-core / launch counters), driven by keb_ours/profile_ours.py.
       Configs: the whole attention ladder (D64 S1024), A9 vs A10a-e vs flash/cuDNN (D128 causal S2048/4096,
       D64 S4096), every decode rung (16x16384), every kernel of one prefill / decode layer call, her softmax
       S3/S4/S8 at 256/512/1024 threads. -> out_keb/ncu/profile_<name>.csv (her columns: DRAM / L2 / L1 bytes
       and x minimum, instructions per pipe, occupancy, stall ratios, roofline position).
  timeline stage: Nsight Systems on co-location (serial vs split32, plain / stacked / attention+softmax):
       every kernel of both sides over time, plus GPU metrics sampled at 10 kHz (DRAM bandwidth, SM active,
       tensor active) -> out_keb/nsys/<name>_csv/*.csv (keb_ours/nsys_summary.py). Shows the two sides
       overlapping and what each one uses of the chip.
  Raw .ncu-rep / .nsys-rep files (for the GUIs) go to keb_reports_<gpu>.tgz.

What her harness cannot do (so not in this run)
  - the decode-tail clock drop (changes the clock inside one window; her sampler would flag it) and the
    dynamic split trace. Both can be worked out from the per-mix coloc rows.
  - co-location and the layer need --no-graph (several CUDA contexts / cuBLAS). Each call is milliseconds
    long, so launching is not the bottleneck; her launch_bound flag may still appear on coloc rows,
    because one call queues hundreds of kernels and her launch timer then waits for queue space.
