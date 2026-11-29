#!/usr/bin/env python3
"""Join `ncu --csv --page raw` output with a profile manifest (conv_bench --profile 1, or bench_torch.py --profile 1).

Every profiled call is preceded by a marker kernel (conv_bench: conv_marker; torch: ATen's spin_kernel from
torch.cuda._sleep), so the kernel list is split at the markers and the i-th piece is the i-th manifest row.
This works without knowing how many kernels a call launches (cuDNN picks its own). Counts and bytes are
summed over a call's kernels, percentages and ratios are averaged weighted by kernel time. Only measured
(warm) calls are kept.

  --out          one row per call (ncu_metrics.csv)
  --kernels_out  one row per kernel (ncu_kernels.csv): im2col vs GEMM, Winograd transforms vs GEMM, cuDNN's kernels
"""
import argparse, csv, math

MARKERS = ("conv_marker", "spin_kernel")
SUM = {
    "dram_read_B": ["dram__bytes_op_read.sum", "dram__bytes_read.sum"],
    "dram_write_B": ["dram__bytes_op_write.sum", "dram__bytes_write.sum"],
    "l2_B": ["lts__t_bytes.sum"],
    "l1_B": ["l1tex__t_bytes.sum"],
    "smem_wavefronts": ["l1tex__data_pipe_lsu_wavefronts_mem_shared.sum"],
    "smem_bank_conflicts": ["l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum"],
    "warp_inst": ["smsp__inst_executed.sum"],
    "thread_inst": ["smsp__thread_inst_executed.sum"],
    "ffma_thread_inst": ["smsp__sass_thread_inst_executed_op_ffma_pred_on.sum"],
    "fadd_thread_inst": ["smsp__sass_thread_inst_executed_op_fadd_pred_on.sum"],
    "fmul_thread_inst": ["smsp__sass_thread_inst_executed_op_fmul_pred_on.sum"],
    "lsu_warp_inst": ["smsp__inst_executed_pipe_lsu.sum"],
    "xu_warp_inst": ["smsp__inst_executed_pipe_xu.sum"],
    "gpu_time_ns": ["gpu__time_duration.sum"],
}
PCT = {
    "l2_hit_pct": ["lts__t_sector_hit_rate.pct"],
    "l1_hit_pct": ["l1tex__t_sector_hit_rate.pct"],
    "fma_active_pct": ["sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active"],
    "tensor_active_pct": ["sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active"],
    "dram_bw_pct": ["dram__throughput.avg.pct_of_peak_sustained_elapsed"],
    "sm_pct": ["sm__throughput.avg.pct_of_peak_sustained_elapsed"],
    "l2_pct": ["lts__throughput.avg.pct_of_peak_sustained_elapsed"],
    "sm_hz": ["gpc__cycles_elapsed.avg.per_second"],  # the clock the kernels ran at (time-weighted)
    "warps_active_pct": ["sm__warps_active.avg.pct_of_peak_sustained_active"],
    "waves_per_sm": ["launch__waves_per_multiprocessor"],
    "regs_per_thread": ["launch__registers_per_thread"],
    "smem_per_block": ["launch__shared_mem_per_block_static"],
    "stall_long_scoreboard": ["smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"],
    "stall_barrier": ["smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"],
    "stall_mio_throttle": ["smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio"],
    "stall_math_pipe": ["smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio"],
}


def num(x):
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return math.nan


def alg_flops(variant, N, C, H, W, K):
    """FLOPs the algorithm executes (same rule as variant_alg_flops in kernels.cu); nan when unknown."""
    direct = 2.0 * N * K * H * W * C * 9
    if variant.startswith("C4_winograd"):
        T = N * ((H + 1) // 2) * ((W + 1) // 2)
        return 42.0 * K * C + 32.0 * C * T + 32.0 * K * C * T + 24.0 * K * T
    if variant.startswith(("C0", "C1", "C2", "C3")):
        return direct
    return math.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kernels_out", default="")
    a = ap.parse_args()

    lines = open(a.raw, newline="").read().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith('"ID"'))
    rows = list(csv.reader(lines[start:]))
    idx = {name: i for i, name in enumerate(rows[0])}
    data = sorted((r for r in rows[1:] if r and r[0].strip().isdigit()), key=lambda r: int(r[0]))
    kname = lambda r: r[idx["Kernel Name"]].split("(")[0].strip()

    def col(names):
        return next((n for n in names if n in idx), None)

    cols = {k: col(v) for k, v in {**SUM, **PCT}.items()}
    missing = [k for k, c in cols.items() if c is None]
    if missing:
        print("WARNING: not in ncu output (left as nan):", missing)
    get = lambda k, c: num(k[idx[c]]) if c else math.nan

    # split the kernel list at the markers
    segs, cur = [], None
    for r in data:
        if any(m in kname(r) for m in MARKERS):
            cur = []
            segs.append(cur)
        elif cur is not None:
            cur.append(r)
    man = list(csv.DictReader(open(a.manifest)))
    if not segs and len(man) == 1:
        segs = [data]
    if len(segs) != len(man):
        raise SystemExit(f"{len(segs)} marker-delimited calls in {a.raw} but {len(man)} manifest rows")

    out, kout = [], []
    for m, ks in zip(man, segs):
        if m["measured"] != "1" or not ks:
            continue
        rec = {k: m[k] for k in ("variant_id", "variant", "block", "N", "C", "H", "W", "K")}
        N, C, H, W, K = (int(rec[k]) for k in ("N", "C", "H", "W", "K"))
        rec["n_kernels"] = len(ks)
        rec["kernel_names"] = ";".join(dict.fromkeys(kname(k)[:60] for k in ks))
        for name in SUM:
            rec[name] = sum(get(k, cols[name]) for k in ks)
        tw = [get(k, cols["gpu_time_ns"]) for k in ks]
        for name in PCT:
            v = [get(k, cols[name]) for k in ks]
            rec[name] = sum(x * t for x, t in zip(v, tw)) / sum(tw) if sum(tw) > 0 else v[0]
        bytes_min = 4.0 * (N * C * H * W + K * C * 9 + N * K * H * W)  # fp32 x, w read + y written once
        rec["flops"] = 2.0 * N * K * H * W * C * 9
        rec["alg_flops"] = alg_flops(rec["variant"], N, C, H, W, K)
        # FP32 FLOPs the hardware executed (FFMA = 2). Tensor-core work (TF32 baseline) is not in here.
        rec["flops_ncu"] = 2 * rec["ffma_thread_inst"] + rec["fadd_thread_inst"] + rec["fmul_thread_inst"]
        rec["dram_total_B"] = rec["dram_read_B"] + rec["dram_write_B"]
        rec["dram_x"] = rec["dram_total_B"] / bytes_min   # DRAM bytes / (x, w read + y written once)
        rec["l2_x"] = rec["l2_B"] / bytes_min
        rec["tflops_ncu"] = rec["flops"] / (rec["gpu_time_ns"] * 1e-9) / 1e12
        rec["flop_per_dram_byte"] = rec["flops"] / rec["dram_total_B"] if rec["dram_total_B"] else math.inf
        rec["flop_per_l2_byte"] = rec["flops"] / rec["l2_B"] if rec["l2_B"] else math.inf
        rec["hw_flops_per_useful"] = rec["flops_ncu"] / rec["flops"]   # Winograd < 1, direct/GEMM ~ 1
        out.append(rec)
        for i, k in enumerate(ks):
            kr = {"variant": rec["variant"], "N": N, "C": C, "H": H, "W": W, "K": K, "kernel_idx": i,
                  "kernel": kname(k)[:80]}
            for name in SUM:
                kr[name] = get(k, cols[name])
            for name in PCT:
                kr[name] = get(k, cols[name])
            kr["flops_ncu"] = 2 * kr["ffma_thread_inst"] + kr["fadd_thread_inst"] + kr["fmul_thread_inst"]
            kr["dram_total_B"] = kr["dram_read_B"] + kr["dram_write_B"]
            kr["time_share"] = kr["gpu_time_ns"] / rec["gpu_time_ns"] if rec["gpu_time_ns"] else math.nan
            kout.append(kr)

    if not out:
        raise SystemExit("no measured calls found")
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    if a.kernels_out and kout:
        with open(a.kernels_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(kout[0].keys()))
            w.writeheader()
            w.writerows(kout)
    print(f"{len(out)} calls -> {a.out}" + (f", {len(kout)} kernels -> {a.kernels_out}" if a.kernels_out else ""))
    for r in out:
        print(f"  {r['variant']:28s} C={r['C']:>4} HW={r['H']:>3}  dram_x={r['dram_x']:7.2f} l2_x={r['l2_x']:8.2f} "
              f"hw_flops/useful={r['hw_flops_per_useful']:5.2f} fma={r['fma_active_pct']:5.1f}% "
              f"time={r['gpu_time_ns'] / 1e3:9.1f}us  {r['kernel_names'][:60]}")


if __name__ == "__main__":
    main()
