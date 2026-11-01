#!/usr/bin/env python3
"""Join `ncu --csv --page raw` output with the harness's profile manifest (by launch order)."""
import argparse, csv, math

COLS = {
    "dram_read_B":      ["dram__bytes_op_read.sum", "dram__bytes_read.sum"],    # Blackwell, older GPUs
    "dram_write_B":     ["dram__bytes_op_write.sum", "dram__bytes_write.sum"],
    "l2_hit_pct":       "lts__t_sector_hit_rate.pct",
    "dram_bw_pct":      "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm_pct":           "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "warps_active_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "inst_executed":    "smsp__inst_executed.sum",
    "gpu_time_ns":      "gpu__time_duration.sum",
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
    ap.add_argument("--regime", default="dram")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    lines = open(a.raw, newline="").read().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith('"ID"'))
    rows = list(csv.reader(lines[start:]))
    header = rows[0]
    idx = {name: i for i, name in enumerate(header)}
    data = {int(r[0]): r for r in rows[1:] if r and r[0].strip().isdigit()}

    # resolve each column to whichever metric name this GPU's ncu output actually has
    resolved = {}
    for k, m in COLS.items():
        names = m if isinstance(m, list) else [m]
        resolved[k] = next((n for n in names if n in idx), names[0])
    missing = [n for n in resolved.values() if n not in idx]
    if missing:
        print("WARNING: metrics not found in ncu output (left as nan):", missing)

    man = list(csv.DictReader(open(a.manifest)))
    out_rows = []
    for m in man:
        if m["measured"] != "1":
            continue
        r = data.get(int(m["launch_idx"]))
        if r is None:
            print("WARNING: no ncu row for launch", m["launch_idx"]); continue
        rec = {"regime": a.regime, "variant_id": m["variant_id"], "variant": m["variant"],
               "block": m["block"], "M": m["M"], "N": m["N"]}
        for k, metric in resolved.items():
            rec[k] = num(r[idx[metric]]) if metric in idx else math.nan
        rec["dram_total_B"] = rec["dram_read_B"] + rec["dram_write_B"]
        out_rows.append(rec)

    fields = ["regime", "variant_id", "variant", "block", "M", "N", "dram_read_B", "dram_write_B",
              "dram_total_B", "l2_hit_pct", "dram_bw_pct", "sm_pct", "warps_active_pct",
              "inst_executed", "gpu_time_ns"]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)
    print(f"{len(out_rows)} rows -> {a.out}")

if __name__ == "__main__":
    main()
