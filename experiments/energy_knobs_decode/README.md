# Software DVFS: fewer SMs instead of a lower clock

Question: a memory-bound kernel waits on DRAM, so most of its SM power is wasted. Clock locking
(softmax S8: -19% energy at 900 MHz for +4% time) fixes that, but it needs root, it applies to the
whole GPU, and it slows every compute-bound kernel running alongside (attention: 1.3-2.3x time).
Can a kernel get the same saving on its own by running on only as many SMs as it takes to
saturate DRAM, leaving the other SMs idle?

Kernels (src/kernels.cuh, fp16 [M][N], warp per row, grid-stride):
- copy: streaming reference (no math)
- softmax: online (max, sum) + __expf, same math as softmax S8
- layernorm: fp32 sum and sum of squares, gamma/beta

Launch modes:
- native: 256-thread blocks, grid = M/8; the hardware spreads work over every SM
- sms=k: 1024-thread blocks plus a dynamic shared-memory pad bigger than half an SM's shared
  memory, so only one block fits per SM; grid = k means exactly k SMs work and the rest idle
  (the harness checks occupancy = 1 and aborts otherwise)

Output per (op, mode): time, energy, net energy (idle subtracted), power, SM clock, GB/s, pJ per byte.
Same NVML protocol as the attention harness.

    export PATH=/usr/local/cuda-13.1/bin:$PATH
    make ARCHS=89 && make emu          # emu = CPU check of every op and launch mode
    sudo -v && bash scripts/run_sm.sh 2>&1 | tee sm.log

What to look for:
1. the knee: the smallest k whose GB/s matches native
2. energy at the knee vs native (the software-DVFS saving), and vs the 900 MHz lock
3. whether idle SMs actually stop drawing power (if not, energy never drops below native)
4. the combination: knee k at a locked clock

## Decode attention ladder (build/decode_bench)

Decode = one new query token per sequence attending over a KV cache of length L. About 1 FLOP per
byte of KV read, so it is memory-bound: the opposite end from prefill (A0-A9, power-capped).

Rungs (src/decode.cuh, fp16 Q/K/V/O, fp32 accumulate, log2-domain softmax):
- D0_unfused: scores kernel, softmax kernel, PV kernel (scores round-trip through DRAM)
- D1_warp: one fused warp per query head, each lane owns D/32 of the head dim
- D2_vec8: 16-byte KV loads (8 halves per lane, D/8 lanes per key)
- D3_splitkv: Flash-Decoding, the KV length is split across blocks so small batches fill the GPU,
  plus a small combine kernel
- D4_gqa: all query heads sharing one KV head are handled by the same block, so K/V is read once
  per group instead of once per query head

Every fused rung also runs in sms=k mode (persistent, one 512-thread block per SM).

    make ARCHS=89 && make emu          # emu now also checks every decode rung (36 cases)
    sudo -v && bash scripts/run_decode.sh 2>&1 | tee decode.log
    # or both experiments back to back:
    sudo -v && bash scripts/run_all.sh

run_decode.sh covers: the ladder on a GQA shape (B16 Hq32 Hkv8 D128, L 1k-32k), the MHA shape,
B=1 (where split-KV matters), D2/D4 at 1500 and 900 MHz, and D4 at L=16k over SM counts.
Output: results_decode.csv (time, energy, GB/s, pJ/byte, per variant/L/sms/clock).

## Energy knobs for existing kernels (scripts/run_knobs.sh)

No kernel rewrite needed. On the row ops (softmax, layernorm, residual add, fused add+layernorm) and
on attention A9 / torch flash (S=4096, from ~/attention), it measures:
- power limits 300/250/200/150 W (firmware picks the clock per kernel)
- SM clock locked at 900 MHz
- memory clock locks, if the board allows them
- how long a clock change takes (can we switch per phase?)
Output: knobs/rows_<setting>.csv, knobs/attn_<setting>.csv, knobs/attn_torch_<setting>.csv.

New ops: `add` (y = x + r) and `add_layernorm` (h = x + r and y = LayerNorm(h) in one pass).
Unfused add + layernorm moves 10 bytes per element, fused moves 8.
