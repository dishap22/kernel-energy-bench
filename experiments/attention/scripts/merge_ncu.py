#!/usr/bin/env python3
"""Join `ncu --csv --page raw` output with attention_bench's profile manifest.

ncu numbers kernels (ID 0, 1, ...) in launch order; the manifest says which kernel IDs belong to
each attention call (3 for the unfused rungs). Counts and bytes are summed over a call's kernels,
percentages are averaged weighted by kernel time. Only the second (warm) call of each config is kept.
"""
import argparse, csv, math

SUM = {
    "dram_read_B": ["dram__bytes_op_read.sum", "dram__bytes_read.sum"],
    "dram_write_B": ["dram__bytes_op_write.sum", "dram__bytes_write.sum"],
    "l2_B": ["lts__t_bytes.sum"],
    "smem_wavefronts": ["l1tex__data_pipe_lsu_wavefronts_mem_shared.sum"],
    "smem_bank_conflicts": ["l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum"],
    "warp_inst": ["smsp__inst_executed.sum"],
    "thread_inst": ["smsp__thread_inst_executed.sum"],
    "ffma_thread_inst": ["smsp__sass_thread_inst_executed_op_ffma_pred_on.sum"],
    "xu_warp_inst": ["smsp__inst_executed_pipe_xu.sum"],
    "gpu_time_ns": ["gpu__time_duration.sum"],
}
PCT = {
    "l2_hit_pct": ["lts__t_sector_hit_rate.pct"],
    "tensor_active_pct": ["sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active"],
    "dram_bw_pct": ["dram__throughput.avg.pct_of_peak_sustained_elapsed"],
    "sm_pct": ["sm__throughput.avg.pct_of_peak_sustained_elapsed"],
    "warps_active_pct": ["sm__warps_active.avg.pct_of_peak_sustained_active"],
    "regs_per_thread": ["launch__registers_per_thread"],
}


def num(x):
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return math.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    lines = open(a.raw, newline="").read().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith('"ID"'))
    rows = list(csv.reader(lines[start:]))
    idx = {name: i for i, name in enumerate(rows[0])}
    data = {int(r[0]): r for r in rows[1:] if r and r[0].strip().isdigit()}

    def col(names):
        return next((n for n in names if n in idx), None)

    cols = {k: col(v) for k, v in {**SUM, **PCT}.items()}
    missing = [k for k, c in cols.items() if c is None]
    if missing:
        print("WARNING: not in ncu output (left as nan):", missing)

    out = []
    for m in csv.DictReader(open(a.manifest)):
        if m["measured"] != "1":
            continue
        ks = [data.get(int(m["first_kernel_idx"]) + j) for j in range(int(m["n_kernels"]))]
        if any(k is None for k in ks):
            print("WARNING: missing ncu rows for call", m["call_idx"]); continue
        rec = {k: m.get(k, "0") for k in ("variant_id", "variant", "block", "B", "H", "N", "D", "causal")}
        get = lambda k, c: num(k[idx[c]]) if c else math.nan
        for name in SUM:
            rec[name] = sum(get(k, cols[name]) for k in ks)
        tw = [get(k, cols["gpu_time_ns"]) for k in ks]
        for name in PCT:
            v = [get(k, cols[name]) for k in ks]
            rec[name] = sum(x * t for x, t in zip(v, tw)) / sum(tw) if sum(tw) > 0 else v[0]
        B, H, N, D = (int(rec[k]) for k in ("B", "H", "N", "D"))
        causal = int(rec["causal"])
        bytes_min = 4.0 * B * H * N * D * 2  # fp16 Q, K, V read + O written once
        rec["dram_total_B"] = rec["dram_read_B"] + rec["dram_write_B"]
        rec["dram_x"] = rec["dram_total_B"] / bytes_min   # DRAM bytes / (read Q,K,V + write O once)
        rec["l2_x"] = rec["l2_B"] / bytes_min
        rec["flops"] = 2.0 * B * H * N * (N + 1) * D if causal else 4.0 * B * H * N * N * D
        rec["tflops_ncu"] = rec["flops"] / (rec["gpu_time_ns"] * 1e-9) / 1e12
        rec["flop_per_dram_byte"] = rec["flops"] / rec["dram_total_B"]  # arithmetic intensity (roofline x)
        out.append(rec)

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} calls -> {a.out}")
    for r in out:
        print(f"  {r['variant']:18s} N={r['N']:>5s} dram_x={r['dram_x']:9.1f} l2_x={r['l2_x']:9.1f} "
              f"warp_inst={r['warp_inst'] / 1e6:9.1f}M tensor={r['tensor_active_pct']:5.1f}% "
              f"time={r['gpu_time_ns'] / 1e3:10.1f}us")


if __name__ == "__main__":
    main()
