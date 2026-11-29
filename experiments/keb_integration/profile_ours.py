"""nsight compute profiles of our kernels through Disha's scripts/profile.py, unchanged.

keb's functions do all the work: profile_config (one process under ncu with --set full + keb's EXTRA_METRICS,
--cache-control none --clock-control none, 3 calls after 0.5 s warm-up), export_csv and build_csv (keb's
derived columns: bytes per memory level, x minimum, instruction mix per pipe, occupancy, stall ratios,
roofline). we only pick the configs and the output folder (outside the kernel-energy-bench repo), and the process that
ncu starts gets our workloads registered first (keb_ours/profile_target.py).

run from the kernel-energy-bench repo root, like keb's own script:
    cd ~/kernel-energy-bench
    .venv/bin/python ~/final/keb_ours/profile_ours.py --out ~/final/out_keb/ncu   [--only attn_ladder,decode]
"""
import argparse
import fnmatch
import os
import pathlib
import sys
import time
from types import SimpleNamespace

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, os.getcwd())
sys.path.insert(0, str(HERE))

import ours  # noqa: E402
from keb.workloads import WORKLOADS  # noqa: E402

WORKLOADS.update(ours.workloads())
import scripts.profile as P  # noqa: E402  keb's profiler

# (name, workload, shapes, variant patterns, kernel block sizes for keb's workloads)
CONFIGS = [
    ("smoke", "attn_d64", "4x1024", ["A9*"], (256,)),  # run_keb.sh check only
    # the whole ladder at one shape (A0-A2 write the N x N scores: S=1024 keeps them small)
    ("attn_ladder", "attn_d64", "4x1024", ["*"], (256,)),
    # the new rungs where they matter: D128 causal, the layer's attention, and D64 S=4096
    ("attn_a10", "attn_d128_causal", "4x2048,4x4096", ["A9*", "A10*", "torch*"], (256,)),
    ("attn_a10_d64", "attn_d64", "4x4096", ["A8*", "A9*", "A10*", "torch*"], (256,)),
    # decode: bytes per token, fp8 halves them; /sms32 = same kernel on 32 SMs
    ("decode", "decode_gqa", "16x16384", ["*"], (256,)),
    # whole layer: every kernel of one layer call (cuBLAS GEMMs included)
    ("layer_prefill", "layer_prefill", "4x2048", ["*"], (256,)),
    ("layer_decode", "layer_decode", "16x4096", ["*"], (256,)),
    # the keb softmax kernels at 256 / 512 / 1024 threads per block
    ("softmax_blk", "softmax", "16384x4096,2048x32768", ["S3*", "S4*", "S8*", "torch_fp16"], (256, 512, 1024)),
]

# counters on top of hers for the tensor-core rungs (dropped if this ncu doesn't know them)
OUR_METRICS = [
    "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__inst_executed_pipe_tensor_op_hmma.sum",
    "smsp__inst_executed_pipe_tensor.sum",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "launch__registers_per_thread", "launch__occupancy_limit_registers", "launch__occupancy_limit_shared_mem",
    "launch__shared_mem_per_block_dynamic", "launch__waves_per_multiprocessor",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_cmd_read.sum",
    "smsp__sass_inst_executed_op_ldsm.sum",
    "smsp__inst_executed_op_ldgsts.sum",
]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--only", help="comma-separated config names (default: all)")
    p.add_argument("--ncu", default="ncu")
    p.add_argument("--calls", type=int, default=3)
    a = p.parse_args()
    out = pathlib.Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from keb.energy import GpuEnergyMeter
    from keb.results import git_version

    meter = GpuEnergyMeter()
    ncu = P.find_ncu(a.ncu)
    ncu_version = __import__("subprocess").run([ncu, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    metrics = P.extra_metrics(ncu)
    known = P.known_metrics(ncu)
    metrics += [m for m in OUR_METRICS if m not in metrics and (known is None or m.split(".")[0] in known)]
    # the process ncu starts: our launcher, which registers our workloads, then runs keb's --target code
    os.environ["OURS_PY"] = sys.executable
    os.environ["OURS_HERE"] = str(HERE)
    sys.executable = str(HERE / "profile_target.sh")
    run_args = SimpleNamespace(calls=a.calls, seed=0, warmup=0.5, replay="kernel")
    info = {"run_id": time.strftime("%Y%m%d-%H%M%S"), "gpu": meter.name, "git": git_version(), "kernel_build": "",
            "driver": meter.driver_version(), "torch": torch.__version__, "ncu": ncu_version}
    print(f"GPU {meter.name}  ncu {ncu_version}  {len(metrics)} extra metrics + --set full", flush=True)

    only = set(a.only.split(",")) if a.only else None
    for name, wname, shapes, pats, blocks in CONFIGS:
        if (only and name not in only) or (not only and name == "smoke"):
            continue
        w = WORKLOADS[wname](list(blocks), kernels=True)
        info["kernel_build"] = w.kernel_build
        vs = [v for v in w.variants if any(fnmatch.fnmatchcase(v.name, q) for q in pats)]
        d = out / name
        d.mkdir(exist_ok=True)
        print(f"\n######## {name}: {wname} {shapes}, {len(vs)} variants", flush=True)
        for s in shapes.split(","):
            shape = P.parse_shape(s)
            for v in vs:
                done = d / f"{P.config_name(v.name, shape, None)}.json"
                if done.exists() and '"status": "ok"' in done.read_text():
                    continue
                reason = v.supported(shape)
                if reason:
                    print(f"  skip {v.name} {s}: {reason}")
                    continue
                P.profile_config(run_args, ncu, metrics, d, w, v, shape, None, info)
        n = P.build_csv(d, out / f"profile_{name}.csv", {wname: w})
        print(f"{out / f'profile_{name}.csv'}: {n} rows", flush=True)


if __name__ == "__main__":
    main()
