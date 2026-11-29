"""small csvs from an nsight systems report (exported to sqlite), so the timeline can be plotted without the GUI.

    python3 nsys_summary.py report.sqlite OUTDIR
writes kernels.csv (every kernel: start, end, context, stream, name), nvtx.csv (our per-call ranges, cpu time)
and gpu_metrics_1ms.csv (each GPU metric averaged over 1 ms bins: DRAM bandwidth, SM active, tensor active ...).
plain python3, no packages.
"""
import csv
import os
import sqlite3
import sys
from collections import defaultdict


def cols(db, t):
    return [r[1] for r in db.execute(f"PRAGMA table_info({t})")]


def tables(db):
    return {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def main(path, out):
    os.makedirs(out, exist_ok=True)
    db = sqlite3.connect(path)
    T = tables(db)
    strings = dict(db.execute("SELECT id, value FROM StringIds")) if "StringIds" in T else {}
    t0 = None
    if "CUPTI_ACTIVITY_KIND_KERNEL" in T:
        c = cols(db, "CUPTI_ACTIVITY_KIND_KERNEL")
        name_col = "shortName" if "shortName" in c else ("demangledName" if "demangledName" in c else None)
        sel = ["start", "end", "contextId" if "contextId" in c else "0", "streamId" if "streamId" in c else "0",
               name_col or "0", "gridX" if "gridX" in c else "0", "blockX" if "blockX" in c else "0"]
        rows = db.execute(f"SELECT {','.join(sel)} FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
        t0 = rows[0][0] if rows else 0
        with open(os.path.join(out, "kernels.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["start_us", "end_us", "context", "stream", "name", "grid_x", "block_x"])
            for s, e, ctx, st, nm, gx, bx in rows:
                w.writerow([round((s - t0) / 1e3, 3), round((e - t0) / 1e3, 3), ctx, st, strings.get(nm, nm)[:60], gx, bx])
        print(f"kernels.csv: {len(rows)} kernels")
    if "NVTX_EVENTS" in T:
        c = cols(db, "NVTX_EVENTS")
        txt = "COALESCE(text, '')" if "textId" not in c else "COALESCE(text, textId)"
        rows = db.execute(f"SELECT start, end, {txt} FROM NVTX_EVENTS WHERE end IS NOT NULL ORDER BY start").fetchall()
        base = t0 if t0 is not None else (rows[0][0] if rows else 0)
        with open(os.path.join(out, "nvtx.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["start_us", "end_us", "text"])
            for s, e, t in rows:
                w.writerow([round((s - base) / 1e3, 3), round((e - base) / 1e3, 3), strings.get(t, t)])
        print(f"nvtx.csv: {len(rows)} ranges")
    if "GPU_METRICS" in T:
        names = {}
        if "TARGET_INFO_GPU_METRICS" in T:
            c = cols(db, "TARGET_INFO_GPU_METRICS")
            if "metricId" in c and "metricName" in c:
                names = dict(db.execute("SELECT DISTINCT metricId, metricName FROM TARGET_INFO_GPU_METRICS"))
        base = t0 if t0 is not None else db.execute("SELECT MIN(timestamp) FROM GPU_METRICS").fetchone()[0]
        acc = defaultdict(lambda: [0.0, 0])
        for ts, mid, v in db.execute("SELECT timestamp, metricId, value FROM GPU_METRICS"):
            b = acc[(int((ts - base) // 1_000_000), mid)]
            b[0] += v
            b[1] += 1
        with open(os.path.join(out, "gpu_metrics_1ms.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ms", "metric", "mean"])
            for (ms, mid), (s, n) in sorted(acc.items()):
                w.writerow([ms, names.get(mid, mid), round(s / n, 3)])
        print(f"gpu_metrics_1ms.csv: {len(acc)} rows, {len(names)} metrics")
    else:
        print("no GPU_METRICS table (gpu metrics sampling not allowed or not supported here)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
