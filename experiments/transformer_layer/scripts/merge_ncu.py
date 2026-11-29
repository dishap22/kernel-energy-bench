#!/usr/bin/env python3
"""Join `ncu --csv --page raw` output (scripts/profile_ncu.sh) with block_bench's profile manifest.

Every profiled step is preceded by a layer_marker kernel, so the kernel list is split at the markers and the
i-th piece is the i-th manifest row. Counts and bytes are summed over a step's kernels; percentages and the
clock are averaged weighted by kernel time.
"""
import argparse
import csv
import math

MARKER = "layer_marker"
SUM = {
    "dram_read_B": ["dram__bytes_read.sum"],
    "dram_write_B": ["dram__bytes_write.sum"],
    "l2_B": ["lts__t_bytes.sum"],
    "smem_wavefronts": ["l1tex__data_pipe_lsu_wavefronts_mem_shared.sum"],
    "warp_inst": ["smsp__inst_executed.sum"],
    "thread_inst": ["smsp__thread_inst_executed.sum"],
    "fma_warp_inst": ["smsp__inst_executed_pipe_fma.sum"],
    "xu_warp_inst": ["smsp__inst_executed_pipe_xu.sum"],
    "lsu_warp_inst": ["smsp__inst_executed_pipe_lsu.sum"],
    "ffma_thread_inst": ["sm__sass_thread_inst_executed_op_ffma_pred_on.sum"],
    "hfma_thread_inst": ["sm__sass_thread_inst_executed_op_hfma_pred_on.sum"],
    "hmma_warp_inst": ["sm__inst_executed_pipe_tensor_op_hmma.sum"],
    "gpu_time_ns": ["gpu__time_duration.sum"],
}
AVG = {
    "l2_hit_pct": ["lts__t_sector_hit_rate.pct"],
    "tensor_active_pct": ["sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active"],
    "dram_bw_pct": ["dram__throughput.avg.pct_of_peak_sustained_elapsed"],
    "sm_pct": ["sm__throughput.avg.pct_of_peak_sustained_elapsed"],
    "l2_pct": ["lts__throughput.avg.pct_of_peak_sustained_elapsed"],
    "issue_active_pct": ["smsp__issue_active.avg.pct_of_peak_sustained_active"],
    "long_scoreboard_stall_ratio": ["smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"],
    "warps_active_pct": ["sm__warps_active.avg.pct_of_peak_sustained_active"],
    "sm_hz": ["gpc__cycles_elapsed.avg.per_second"],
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
    data = [r for r in rows[1:] if r and r[0].strip().isdigit()]  # skips the units row
    data.sort(key=lambda r: int(r[0]))
    cols = {k: next((n for n in v if n in idx), None) for k, v in {**SUM, **AVG}.items()}
    missing = [k for k, c in cols.items() if c is None]
    if missing:
        print("WARNING: not in ncu output (left as nan):", missing)

    # split the kernel list at the markers
    pieces, cur = [], None
    for r in data:
        if MARKER in r[idx["Kernel Name"]]:
            cur = []
            pieces.append(cur)
        elif cur is not None:
            cur.append(r)
    manifest = list(csv.DictReader(open(a.manifest)))
    if len(pieces) != len(manifest):
        raise SystemExit(f"{len(pieces)} marked steps in {a.raw} but {len(manifest)} rows in {a.manifest}")

    out = []
    for m, ks in zip(manifest, pieces):
        if not ks:
            print(f"WARNING: no kernels for {m['phase']} {m['step']}")
            continue
        get = lambda k, name: num(k[idx[cols[name]]]) if cols[name] else math.nan
        rec = {**m, "n_kernels": len(ks), "kernel_names": " | ".join(k[idx["Kernel Name"]][:60] for k in ks)}
        for name in SUM:
            rec[name] = sum(get(k, name) for k in ks)
        tw = [get(k, "gpu_time_ns") for k in ks]
        for name in AVG:
            v = [get(k, name) for k in ks]
            rec[name] = sum(x * t for x, t in zip(v, tw)) / sum(tw) if sum(tw) > 0 else v[0]
        rec["sm_mhz"] = rec.pop("sm_hz") / 1e6
        rec["dram_total_B"] = rec["dram_read_B"] + rec["dram_write_B"]
        out.append(rec)

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} steps -> {a.out}")
    for r in out:
        print(f"  {r['phase']:8s} {r['step']:12s} kernels={r['n_kernels']} dram={r['dram_total_B'] / 1e6:9.1f}MB "
              f"warp_inst={r['warp_inst'] / 1e6:9.1f}M tensor={r['tensor_active_pct']:5.1f}% "
              f"dram%={r['dram_bw_pct']:5.1f} sm%={r['sm_pct']:5.1f} {r['sm_mhz']:6.0f} MHz "
              f"time={r['gpu_time_ns'] / 1e3:9.1f}us")


if __name__ == "__main__":
    main()
