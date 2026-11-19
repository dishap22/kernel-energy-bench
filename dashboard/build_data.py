"""collect the results the dashboard shows into dashboard/data.js.

run from the repo root (pandas is not a project dependency, so add it for the run):
    uv run --with pandas python dashboard/build_data.py

then open dashboard/index.html in a browser. data.js is a plain script (window.DATA = {...}),
so the page works straight from disk with no server.
"""

import json
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
HARNESS = ROOT / "results/NVIDIA_L40S"
ATTN = ROOT / "experiments/attention/results/day2"
CONV = ROOT / "experiments/conv"
KNOBS = ROOT / "experiments/energy_knobs_decode/results"
OUT = ROOT / "dashboard/data.js"

# the conv/attention clock csvs don't store the lock: each config has one row per clock, in this order
# (the CLOCKS loop of their run_clocks.sh)
CLOCKS = [2100, 1800, 1500, 1200, 900]


def harness(workload, kind):
    """softmax/layernorm/moe: median of the 5 repeats per (kernel, shape, clock setting)."""
    d = pd.read_csv(HARNESS / f"{workload}_{kind}.csv")
    d = d[d.status == "ok"].copy()
    d["shape"] = d.M.astype(str) + " × " + d.N.astype(str)
    d["setting"] = d.sm_lock_mhz.map(lambda v: "default" if pd.isna(v) else str(int(v)))
    g = d.groupby(["variant", "shape", "M", "N", "setting"]).agg(
        time_us=("time_per_call_s", "median"), energy_mJ=("energy_per_call_j", "median"),
        power_W=("avg_power_w", "median"), sm_mhz=("sm_mhz_mean", "median"), gbps=("achieved_gbps", "median"),
    ).reset_index()
    g["time_us"] *= 1e6
    g["energy_mJ"] *= 1e3
    return g.rename(columns={"variant": "kernel"})


def conv_shape(d):
    return "C" + d.C.astype(str) + " · " + d.H.astype(str) + "×" + d.W.astype(str) + " · K" + d.K.astype(str)


def attn_shape(d):
    return "seq " + d.N.astype(str) + (d.causal == 1).map({True: " · causal", False: ""})


def kernels_at_default_clock():
    """one row per (workload, setup, shape, kernel)."""
    parts = []
    names = {"softmax": "Softmax", "layernorm": "LayerNorm", "moe": "MoE routing"}
    for w, name in names.items():
        for kind, setup in (("dram", "Too big for L2 (256 MB)"), ("l2", "Fits in L2 (16 MB)")):
            g = harness(w, kind)
            g = g[g.setting == "default"].assign(workload=name, setup=setup)
            parts.append(g)

    # conv: whole convolutions only (phase "all"), with normal, ReLU and all-zero inputs.
    # Normal inputs come from the main sweep (5 trials); results_dist.csv also holds a 3-trial normal run, used
    # only as the reference inside that file, so it is dropped here rather than mixed into the median.
    normal = pd.concat([pd.read_csv(CONV / "results.csv"), pd.read_csv(CONV / "results_torch.csv")]).assign(dist="normal")
    dist = pd.read_csv(CONV / "results_dist.csv")
    conv = pd.concat([normal, dist[dist.dist != "normal"]])
    conv = conv[conv.phase == "all"].copy()
    # C0 runs at two block sizes: keep its lowest-energy one, as the conv plots do
    conv = conv.sort_values("energy_mJ").drop_duplicates(["dist", "C", "H", "W", "K", "variant"])
    # the conv sweep may run with the SM clock locked (LOCK_CLOCK): name the clock in the setup. An unthrottled
    # row below the boost clock (~2520 MHz) was locked; anything else is the default clock.
    locked = (conv.throttle_mask == 0) & (conv.sm_mhz < 2400)
    lock = conv.sm_mhz.where(locked).median()
    clock = f" · SM locked at {lock:.0f} MHz" if locked.all() else ""
    conv["setup"] = conv.dist.map({"normal": "Normal inputs", "relu": "ReLU inputs (half zeros)",
                                   "zeros": "All-zero inputs"}) + clock
    conv["shape"] = conv_shape(conv)
    conv = conv.sort_values("H", ascending=False)
    parts.append(conv.groupby(["setup", "shape", "variant"], sort=False)
                 .agg(time_us=("time_us", "median"), energy_mJ=("energy_mJ", "median"), power_W=("power_W", "median"))
                 .reset_index().rename(columns={"variant": "kernel"}).assign(workload="Convolution"))

    # attention: batch 1/4/8 at head dim 64, and batch 4 at head dim 128
    att = []
    for suffix, setup in (("", "Batch 4 · head dim 64"), ("_b1", "Batch 1 · head dim 64"),
                          ("_b8", "Batch 8 · head dim 64"), ("_d128", "Batch 4 · head dim 128")):
        files = [ATTN / f"results{suffix}.csv", ATTN / f"results_torch{suffix}.csv"]
        d = pd.concat([pd.read_csv(f) for f in files if f.exists()]).assign(setup=setup)
        # A3/A4 were run at two block sizes: name them apart
        multi = d.groupby("variant").block.nunique()
        d["kernel"] = [f"{v}/b{b}" if multi[v] > 1 else v for v, b in zip(d.variant, d.block)]
        att.append(d)
    att = pd.concat(att).sort_values(["causal", "N"])
    att["shape"] = attn_shape(att)
    parts.append(att.groupby(["setup", "shape", "kernel"], sort=False)
                 .agg(time_us=("time_us", "median"), energy_mJ=("energy_mJ", "median"), power_W=("power_W", "median"))
                 .reset_index().assign(workload="Attention"))

    cols = ["workload", "setup", "shape", "kernel", "time_us", "energy_mJ", "power_W", "gbps"]
    return pd.concat(parts, ignore_index=True).reindex(columns=cols)


def clock_sweeps():
    """one row per (workload, shape, kernel, clock setting)."""
    parts = []
    for w, name in {"softmax": "Softmax", "layernorm": "LayerNorm", "moe": "MoE routing"}.items():
        g = harness(w, "clocks").assign(workload=name)
        g["shape"] += [" (16 MB, L2)" if m * n * 4 <= 16 * 2**20 else " (256 MB, DRAM)" for m, n in zip(g.M, g.N)]
        parts.append(g)

    def by_row_order(files, keys, keep, shape, workload):
        out = []
        for f in files:
            d = pd.read_csv(f)
            d = d[keep(d)]
            for _, grp in d.groupby(keys, sort=False):
                assert len(grp) == len(CLOCKS), f"{f}: {len(grp)} rows for one config"
                grp = grp.assign(setting=[str(c) for c in CLOCKS])
                # the measured clock can sit below the lock (power cap) but never well above it
                assert (grp.sm_mhz <= pd.Series(CLOCKS, index=grp.index) + 30).all(), f"{f}: rows out of clock order"
                out.append(grp)
        d = pd.concat(out)
        return d.assign(shape=shape(d), workload=workload, kernel=d.variant)

    parts.append(by_row_order([CONV / "results_clocks.csv", CONV / "results_clocks_torch.csv"],
                              ["variant", "phase", "C", "H", "K"], lambda d: d.phase == "all", conv_shape, "Convolution"))
    parts.append(by_row_order([ATTN / f"results_clocks{s}.csv" for s in ("", "_torch", "_causal", "_causal_torch")],
                              ["variant", "N", "causal"], lambda d: d.N > 0, attn_shape, "Attention"))
    cols = ["workload", "shape", "kernel", "setting", "sm_mhz", "time_us", "energy_mJ", "power_W"]
    return pd.concat([p[cols] for p in parts], ignore_index=True)


def power_limits():
    """row ops and attention under power limits and a 900 MHz clock lock."""
    settings = {"default": "Default", "pl300": "Power limit 300 W", "pl250": "Power limit 250 W",
                "pl200": "Power limit 200 W", "pl150": "Power limit 150 W", "lock900": "SM clock locked at 900 MHz"}
    ops = {"softmax": "Softmax (fp16)", "layernorm": "LayerNorm (fp16)", "add": "Residual add", "add_layernorm": "Fused add + LayerNorm"}
    parts = []
    for key, setting in settings.items():
        d = pd.read_csv(KNOBS / f"knobs/rows_{key}.csv")
        parts.append(d.assign(kernel=d.op.map(ops), setting=setting))
        parts.append(pd.read_csv(KNOBS / f"knobs/attn_{key}.csv").assign(kernel="Attention A9 (custom)", setting=setting))
        parts.append(pd.read_csv(KNOBS / f"knobs/attn_torch_{key}.csv").assign(kernel="Attention, PyTorch flash", setting=setting))
    return (pd.concat(parts).groupby(["kernel", "setting"], sort=False)
            .agg(time_us=("time_us", "median"), energy_mJ=("energy_mJ", "median"), power_W=("power_W", "median"), sm_mhz=("sm_mhz", "median"))
            .reset_index())


def sm_count():
    d = pd.read_csv(KNOBS / "results_sm.csv")
    d["clock"] = d.lock_mhz.map(lambda v: f"{v} MHz" if v else "Default clock")
    d["launch"] = d["mode"].map({"native": "Normal launch", "sms": "Persistent kernel"})
    return (d.groupby(["op", "clock", "launch", "sms"])
            .agg(time_us=("time_us", "median"), energy_mJ=("energy_mJ", "median"), power_W=("power_W", "median"), gbps=("GBps", "median"))
            .reset_index())


def decode():
    d = pd.read_csv(KNOBS / "results_decode.csv")
    d = d[d["mode"] == "native"].copy()
    d["clock"] = d.lock_mhz.map(lambda v: f"{v} MHz" if v else "Default clock")
    d["config"] = "batch " + d.B.astype(str) + " · KV heads " + d.Hkv.astype(str) + " · context " + d.L.astype(str)
    # several KV-split counts were tried per kernel: keep each kernel's lowest-energy run
    d = d.loc[d.groupby(["config", "clock", "variant"]).energy_mJ.idxmin()]
    d = d.sort_values(["B", "Hkv", "L", "variant"], ascending=[False, True, True, True])
    return d[["config", "clock", "variant", "time_us", "energy_mJ", "power_W", "GBps", "nsplit"]].rename(columns={"GBps": "gbps"})


def records(df):
    df = df.round({"time_us": 2, "energy_mJ": 4, "power_W": 1, "sm_mhz": 0, "gbps": 1})
    return json.loads(df.to_json(orient="records"))  # NaN becomes null


def main():
    data = {
        "kernels": records(kernels_at_default_clock()),
        "clocks": records(clock_sweeps()),
        "power": records(power_limits()),
        "smCount": records(sm_count()),
        "decode": records(decode()),
    }
    OUT.write_text("// generated by dashboard/build_data.py, don't edit\nwindow.DATA = " + json.dumps(data, ensure_ascii=False) + ";\n")
    for k, v in data.items():
        print(f"{k}: {len(v)} rows")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
