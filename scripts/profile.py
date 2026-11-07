"""profile every variant of every workload with nsight compute (ncu). no energy is measured.

for each (workload, variant, shape, block size, sm clock) this runs one short
process under ncu, which profiles a few back-to-back calls with the full metric set
plus the extra counters below. those are the counters that should explain the
energy results: bytes moved at each level of the memory hierarchy, instructions per
pipe (FMA, XU for exp / rsqrt, LSU, ...), how many SMs had work, occupancy, warp
efficiency, stalls, and the clocks of the SMs, L2 and DRAM. every row is keyed the
same way as the energy csvs (workload, variant, M, N, sm_lock_mhz), so
scripts/profile_report.py can join them.

run from the repo root on the server, inside tmux:
    python -m scripts.profile                          # every experiment not done yet (~5 h)
    python -m scripts.profile smoke                    # 2 configs: check ncu and the metrics first
    python -m scripts.profile main clocks              # just these
    python -m scripts.profile --workloads layernorm    # just this workload
    python -m scripts.profile --rebuild                # only rebuild the csvs from saved reports

experiments (shapes are the ones the energy runs used, see scripts/run_all.py):
    main    DRAM + L2 shapes, every variant, block 256, unlocked clocks
    clocks  clock-sweep shapes at every clock of the energy clock sweep (needs sudo nvidia-smi)
    blocks  DRAM + L2 shapes, our kernels at block 32, 64, 128, 512, 1024
    rows    N = 32768 with 128-512 rows: when do all 142 SMs get work?
    wss     N = 4096 from 8 MB to 2 GB: where does L2 stop holding the data?

one ncu report per config goes to profiles/<gpu>/<workload>_<experiment>/ (open them
in the nsight compute gui for the roofline charts and per-line source counters).
finished configs are skipped, so after a crash just run this again. the table goes to
results/<gpu>/profile_<workload>_<experiment>.csv: one row per config, the median over
the profiled calls, every value in base SI units (bytes, seconds, Hz, counts, %).

what the numbers mean:
  - ncu replays each kernel once per group of counters. caches aren't flushed between
    replays (--cache-control none), so L2-resident shapes stay in L2 like in the
    energy runs, and clocks aren't touched (--clock-control none): they're whatever
    the gpu runs at, or the --sm-clocks lock.
  - counts (bytes, instructions, sectors) don't depend on the clock. times, rates,
    throughput % and stall reasons do. a profiled kernel runs alone for microseconds,
    so it never hits the power cap: at default settings it runs at full clock, while
    in the energy runs capped kernels ran slower. compare times at locked clocks.
"""

import argparse
import contextlib
import csv
import json
import math
import pathlib
import re
import shutil
import statistics
import subprocess
import sys
import time

import torch

from keb.workload import Workload
from scripts.run_all import CLOCKS

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

# counters on top of `--set full`, by what they say about energy. names the
# server's ncu doesn't know are dropped with a warning (they change between versions)
EXTRA_METRICS = {
    # how long, at what clocks. energy = power x time, and power depends on the clocks
    "clocks": [
        "gpu__time_duration.sum",
        "gpc__cycles_elapsed.max", "gpc__cycles_elapsed.avg.per_second",
        "sm__cycles_elapsed.avg", "sm__cycles_elapsed.avg.per_second",
        "smsp__cycles_elapsed.avg.per_second",
        "dram__cycles_elapsed.avg", "dram__cycles_elapsed.avg.per_second",
        "lts__cycles_elapsed.avg", "lts__cycles_elapsed.avg.per_second",
        "l1tex__cycles_elapsed.avg", "l1tex__cycles_elapsed.avg.per_second",
        "sm__cycles_active.avg", "sm__cycles_active.min", "sm__cycles_active.max", "sm__cycles_active.sum",
        "smsp__cycles_active.avg", "lts__cycles_active.avg", "dram__cycles_active.avg",
    ],
    # bytes moved at each level: the biggest share of dynamic energy for softmax / layernorm
    "data_movement": [
        "dram__bytes_read.sum", "dram__bytes_write.sum", "dram__bytes.sum",
        "dram__sectors_read.sum", "dram__sectors_write.sum",
        "lts__t_bytes.sum", "lts__t_sectors.sum", "lts__t_sectors_op_read.sum", "lts__t_sectors_op_write.sum",
        "lts__t_sectors_srcunit_tex_op_read.sum", "lts__t_sectors_srcunit_tex_op_write.sum",
        "lts__t_sectors_lookup_hit.sum", "lts__t_sectors_lookup_miss.sum", "lts__t_sector_hit_rate.pct",
        "l1tex__t_bytes.sum", "l1tex__t_sector_hit_rate.pct",
        "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
        "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum", "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum",
        "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct",
        "smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct",
        "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum",
        "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum", "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
        "smsp__sass_inst_executed_op_global_ld.sum", "smsp__sass_inst_executed_op_global_st.sum",
        "smsp__sass_inst_executed_op_shared_ld.sum", "smsp__sass_inst_executed_op_shared_st.sum",
        "smsp__sass_inst_executed_op_local_ld.sum", "smsp__sass_inst_executed_op_local_st.sum",
    ],
    # peak rates per cycle, for the roofline (multiplied by the measured clock below)
    "peaks": [
        "dram__bytes.sum.peak_sustained", "lts__t_bytes.sum.peak_sustained", "l1tex__t_bytes.sum.peak_sustained",
        "sm__sass_thread_inst_executed_op_ffma_pred_on.sum.peak_sustained",
        "sm__sass_thread_inst_executed_op_hfma_pred_on.sum.peak_sustained",
        "sm__inst_executed.sum.peak_sustained",
    ],
    # arithmetic: which pipes switched, and how often (precise expf vs __expf shows up in fma vs xu)
    "compute": [
        "smsp__inst_executed.sum", "sm__inst_executed.sum",
        "smsp__thread_inst_executed.sum", "smsp__thread_inst_executed_pred_on.sum",
        "smsp__thread_inst_executed_per_inst_executed.ratio",
        *(f"sm__sass_thread_inst_executed_op_{op}_pred_on.sum"
          for op in ("fadd", "fmul", "ffma", "hadd", "hmul", "hfma", "dadd", "dmul", "dfma")),
        *(f"smsp__inst_executed_pipe_{p}.sum"
          for p in ("fma", "fmaheavy", "fmalite", "alu", "xu", "lsu", "fp16", "fp64", "adu", "cbu", "uniform")),
        "smsp__sass_inst_executed_op_branch.sum", "smsp__sass_branch_targets.sum",
        "smsp__sass_branch_targets_threads_divergent.sum", "smsp__sass_branch_targets_threads_uniform.sum",
        "smsp__sass_average_branch_targets_threads_uniform.pct",
        "smsp__issue_active.sum", "smsp__issue_active.avg.pct_of_peak_sustained_active",
        "sm__inst_executed.avg.per_cycle_active", "sm__instruction_throughput.avg.pct_of_peak_sustained_active",
        *(f"sm__pipe_{p}_cycles_active.avg.pct_of_peak_sustained_active"
          for p in ("fma", "alu", "fp16", "shared", "xu")),
        "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
        "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active",
    ],
    # how much of the chip was busy. idle SMs draw less power (claim C, B7)
    "parallelism": [
        "sm__warps_active.avg.pct_of_peak_sustained_active", "sm__warps_active.avg.per_cycle_active",
        "sm__maximum_warps_per_active_cycle_pct",
        "sm__ctas_launched.sum", "sm__ctas_launched.min", "sm__ctas_launched.max",
    ],
    # how close to each unit's limit (speed of light)
    "throughput": [
        "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
        "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        "lts__throughput.avg.pct_of_peak_sustained_elapsed",
        "l1tex__throughput.avg.pct_of_peak_sustained_active",
        "dram__bytes.sum.per_second", "lts__t_bytes.sum.per_second",
    ],
    # why warps waited: memory (long_scoreboard), sync (barrier), shuffles / smem (mio, short_scoreboard)
    "stalls": [f"smsp__average_warps_issue_stalled_{r}_per_issue_active.ratio" for r in (
        "long_scoreboard", "short_scoreboard", "barrier", "membar", "mio_throttle", "lg_throttle",
        "math_pipe_throttle", "tex_throttle", "wait", "not_selected", "selected", "drain", "dispatch_stall",
        "no_instruction", "branch_resolving", "imc_miss", "sleeping", "misc")],
}

EXPERIMENT_HELP = {
    "smoke": "a quick check: two softmax variants at one shape",
    "main": "DRAM + L2 shapes, every variant, block 256",
    "clocks": "clock-sweep shapes at every sm clock (needs sudo nvidia-smi)",
    "blocks": "DRAM + L2 shapes, our kernels at other block sizes",
    "rows": "N = 32768 with 128-512 rows",
    "wss": "N = 4096, working set 8 MB - 2 GB",
}


def experiments(workload=Workload):
    """name -> (shapes, block sizes, sm clocks, which variants) for a workload class. the ones that need sudo
    go last. rows and wss are only for workloads on the default row lengths (softmax, layernorm)."""
    shapes = workload.shapes
    both = f"{shapes['dram']},{shapes['l2']}"
    exps = {
        "smoke": ("128x32768", [256], [None], ["torch_fp16", "S8_fp16_io/b256"]),
        "main": (both, [256], [None], "all"),
        "blocks": (both, [32, 64, 128, 512, 1024], [None], "kernels"),
        "rows": ("128x32768,192x32768,256x32768,284x32768,384x32768,512x32768", [256], [None], "all"),
        "wss": ("256x4096,1024x4096,2048x4096,4096x4096,8192x4096,16384x4096,65536x4096", [256], [None], "all"),
        "clocks": (shapes["clocks"], [256], [None if c == "default" else int(c) for c in CLOCKS.split(",")], "all"),
    }
    if shapes is not Workload.shapes:
        del exps["rows"], exps["wss"]
    return exps


DEFAULT_EXPERIMENTS = ["main", "rows", "wss", "blocks", "clocks"]

# ---------------------------------------------------------------------------------------
# the target: what runs under ncu


def run_target(args):
    """make the input, warm up, then profile `calls` back-to-back calls of one variant."""
    from keb.workloads import WORKLOADS

    M, N = parse_shape(args.shape)
    block = variant_block(args.variant)
    workload = WORKLOADS[args.workload]([block or 256], kernels=block is not None)
    variant = next(v for v in workload.variants if v.name == args.variant)
    fn = variant.prepare(workload.make_input((M, N), args.seed))

    # warm up: clocks ramp up, the caching allocator settles, and an L2-sized input ends up in L2
    torch.cuda.synchronize()
    start, done = time.perf_counter(), 0
    while done < 10 or time.perf_counter() - start < args.warmup:
        fn()
        done += 1
        if done % 10 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()

    # ncu runs with --profile-from-start off, so only kernels between these are profiled.
    # every kernel counts, since pytorch may launch more than one per call
    torch.cuda.profiler.start()
    for _ in range(args.calls):
        fn()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


# ---------------------------------------------------------------------------------------
# reading ncu's csv

PREFIX = {"n": 1e-9, "u": 1e-6, "m": 1e-3, "K": 1e3, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}
# ncu 2025 writes times as "ns" / "us" / "ms", older versions as "nsecond"
BASE_UNITS = {"byte", "second", "s", "cycle", "hz", "Hz", "inst", "sector", "request", "wavefront",
              "warp", "thread", "block", "register", "flop"}


def unit_scale(unit):
    """factor that turns a value in `unit` into base SI, e.g. 'Kbyte' -> 1e3, 'cycle/nsecond' -> 1e9."""
    if "/" in unit:
        num, den = unit.split("/", 1)
        return unit_scale(num) / unit_scale(den)
    if unit[:1] in PREFIX and unit[1:] in BASE_UNITS:
        return PREFIX[unit[0]]
    return 1.0


def number(text):
    text = text.strip().replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None  # n/a, or a list of instance values


def read_ncu_csv(path):
    """`ncu --page raw --csv` output -> one dict per profiled kernel, in launch order.

    metrics are converted to base SI; text columns (kernel name, grid, block) stay as they are.
    """
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    start = next((i for i, r in enumerate(rows) if r and r[0] == "ID"), None)
    if start is None:
        return []
    rows = rows[start:]
    header = rows[0]
    # the second row holds the units (empty for the text columns)
    units = rows[1] if len(rows) > 1 and not rows[1][0].strip().isdigit() else [""] * len(header)
    data = rows[2:] if units is rows[1] else rows[1:]
    kernels = []
    for row in data:
        k = {"kernel_name": "", "grid": "", "block": ""}
        for name, unit, value in zip(header, units, row):
            if name == "Kernel Name":
                k["kernel_name"] = value
            elif name == "Grid Size":
                k["grid"] = value
            elif name == "Block Size":
                k["block"] = value
            elif "__" in name:
                v = number(value)
                if v is not None:
                    k[name] = v * unit_scale(unit.strip())
        kernels.append(k)
    return kernels


# ---------------------------------------------------------------------------------------
# turning kernels into one row per config

DURATION = "gpu__time_duration.sum"
CLOCK_TOLERANCE_MHZ = 15  # ada's clock steps
TEXT = ("kernel_name", "grid", "block")


def additive(name):
    """True for counters that add up over kernels run one after the other (bytes, instructions, cycles)."""
    if name.startswith(("launch__", "device__")):
        return False
    if any(t in name for t in (".pct", ".ratio", ".per_", ".peak_sustained")):
        return False
    return name.rsplit(".", 1)[-1] in ("sum", "avg", "min", "max")


def per_call(kernels, calls):
    """group the profiled kernels into calls, and combine each call's kernels.

    counts are summed; rates and percentages are averaged, weighted by kernel time.
    """
    if not kernels or len(kernels) % calls:
        raise ValueError(f"{len(kernels)} kernels profiled for {calls} calls")
    per = len(kernels) // calls
    out = []
    for c in range(calls):
        ks = kernels[c * per:(c + 1) * per]
        names = {n for k in ks for n in k if n not in TEXT}
        weights = [k.get(DURATION) or 0.0 for k in ks]
        merged = {}
        for n in names:
            vals = [(k[n], w) for k, w in zip(ks, weights) if n in k]
            if additive(n):
                merged[n] = sum(v for v, _ in vals)
            elif sum(w for _, w in vals) > 0:
                merged[n] = sum(v * w for v, w in vals) / sum(w for _, w in vals)
            else:
                merged[n] = statistics.mean(v for v, _ in vals)
        out.append(merged)
    return out, per


def derived(m, M, N, min_bytes):
    """the numbers worth comparing, from one call's counters. NaN where a counter is missing."""
    g = lambda *names: next((m[n] for n in names if n in m), math.nan)
    div = lambda a, b: a / b if b and not math.isnan(b) else math.nan

    t = g(DURATION)
    elems = M * N
    sm_hz = g("gpc__cycles_elapsed.avg.per_second", "sm__cycles_elapsed.avg.per_second",
              "smsp__cycles_elapsed.avg.per_second")
    dram_hz = g("dram__cycles_elapsed.avg.per_second")
    l2_hz = g("lts__cycles_elapsed.avg.per_second")
    l1_hz = g("l1tex__cycles_elapsed.avg.per_second")
    n_sm = g("device__attribute_multiprocessor_count")

    dram_rd, dram_wr = g("dram__bytes_read.sum"), g("dram__bytes_write.sum")
    dram = g("dram__bytes.sum") if math.isnan(dram_rd + dram_wr) else dram_rd + dram_wr
    l2 = g("lts__t_bytes.sum")
    l1 = g("l1tex__t_bytes.sum")
    inst = g("smsp__inst_executed.sum", "sm__inst_executed.sum")
    tinst = g("smsp__thread_inst_executed.sum")
    tinst_on = g("smsp__thread_inst_executed_pred_on.sum")
    op = lambda o: g(f"sm__sass_thread_inst_executed_op_{o}_pred_on.sum",
                     f"smsp__sass_thread_inst_executed_op_{o}_pred_on.sum")
    # fp32 and fp16 flops; a counter this ncu doesn't have counts as 0, unless none of them exist
    counts = {o: op(o) for o in ("fadd", "fmul", "ffma", "hadd", "hmul", "hfma")}
    c = {o: 0.0 if math.isnan(v) else v for o, v in counts.items()}
    flops = (c["fadd"] + c["fmul"] + 2 * c["ffma"] + c["hadd"] + c["hmul"] + 2 * c["hfma"]
             if not all(math.isnan(v) for v in counts.values()) else math.nan)
    xu = g("smsp__inst_executed_pipe_xu.sum")

    d = {
        "time_s": t,
        "sm_mhz": sm_hz / 1e6, "l2_mhz": l2_hz / 1e6, "dram_mhz": dram_hz / 1e6,
        "sm_count": n_sm,
        # data movement, as multiples of the minimum (input read once, output written once)
        "min_bytes": min_bytes,
        "dram_bytes": dram, "dram_read_bytes": dram_rd, "dram_write_bytes": dram_wr,
        "dram_x_min": div(dram, min_bytes),
        "dram_read_x_input": div(dram_rd, min_bytes / 2), "dram_write_x_output": div(dram_wr, min_bytes / 2),
        "l2_bytes": l2, "l2_x_min": div(l2, min_bytes),
        "l1_bytes": l1, "l1_x_min": div(l1, min_bytes),
        "l2_hit_pct": g("lts__t_sector_hit_rate.pct"), "l1_hit_pct": g("l1tex__t_sector_hit_rate.pct"),
        "dram_gbps": div(dram, t) / 1e9, "l2_gbps": div(l2, t) / 1e9, "l1_gbps": div(l1, t) / 1e9,
        "min_bytes_gbps": div(min_bytes, t) / 1e9,
        # 4 sectors (128 B) per request is fully coalesced for 4-byte loads
        "gld_sectors_per_request": div(g("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"),
                                       g("l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum")),
        "gst_sectors_per_request": div(g("l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum"),
                                       g("l1tex__t_requests_pipe_lsu_mem_global_op_st.sum")),
        "gld_bytes_used_pct": g("smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct"),
        "smem_wavefronts_per_row": div(g("l1tex__data_pipe_lsu_wavefronts_mem_shared.sum"), M),
        "smem_bank_conflicts": g("l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum"),
        # instructions: how much switching per element
        "warp_inst": inst, "thread_inst": tinst,
        "thread_inst_per_elem": div(tinst, elems), "warp_inst_per_elem": div(inst, elems),
        "flops": flops, "flops_per_elem": div(flops, elems),
        "xu_warp_inst": xu, "xu_warp_inst_per_kelem": div(xu, elems / 1e3),
        "fma_warp_inst_per_kelem": div(g("smsp__inst_executed_pipe_fma.sum"), elems / 1e3),
        "alu_warp_inst_per_kelem": div(g("smsp__inst_executed_pipe_alu.sum"), elems / 1e3),
        "lsu_warp_inst_per_kelem": div(g("smsp__inst_executed_pipe_lsu.sum"), elems / 1e3),
        "fp16_warp_inst_per_kelem": div(g("smsp__inst_executed_pipe_fp16.sum"), elems / 1e3),
        "branch_warp_inst_per_kelem": div(g("smsp__sass_inst_executed_op_branch.sum"), elems / 1e3),
        "barrier_stall_ratio": g("smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"),
        "long_scoreboard_stall_ratio": g("smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"),
        # warp execution efficiency: share of the 32 lanes doing work per warp instruction
        "warp_exec_eff_pct": 100 * div(tinst, 32 * inst),
        "warp_exec_eff_pred_on_pct": 100 * div(tinst_on, 32 * inst),
        "branch_uniform_pct": g("smsp__sass_average_branch_targets_threads_uniform.pct"),
        # how much of the chip was busy
        "achieved_occupancy_pct": g("sm__warps_active.avg.pct_of_peak_sustained_active"),
        "theoretical_occupancy_pct": g("sm__maximum_warps_per_active_cycle_pct"),
        "sm_active_pct": 100 * div(g("sm__cycles_active.avg"), g("sm__cycles_elapsed.avg")),
        "sm_balance_pct": 100 * div(g("sm__cycles_active.avg"), g("sm__cycles_active.max")),
        "sms_with_work": g("sms_with_work"),
        "issue_active_pct": g("smsp__issue_active.avg.pct_of_peak_sustained_active"),
        "ipc": g("sm__inst_executed.avg.per_cycle_active"),
        "sm_throughput_pct": g("sm__throughput.avg.pct_of_peak_sustained_elapsed"),
        "mem_throughput_pct": g("gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"),
        "dram_throughput_pct": g("dram__throughput.avg.pct_of_peak_sustained_elapsed"),
        "l2_throughput_pct": g("lts__throughput.avg.pct_of_peak_sustained_elapsed"),
        "l1_throughput_pct": g("l1tex__throughput.avg.pct_of_peak_sustained_active"),
    }

    # roofline: peak flop/s and bytes/s at the clocks the kernel actually ran at
    peak_flops = 2 * g("sm__sass_thread_inst_executed_op_ffma_pred_on.sum.peak_sustained") * sm_hz
    achieved = div(flops, t)
    d["gflops"] = achieved / 1e9
    d["peak_fp32_gflops"] = peak_flops / 1e9
    for level, nbytes, per_cycle, hz in (("dram", dram, "dram__bytes.sum.peak_sustained", dram_hz),
                                         ("l2", l2, "lts__t_bytes.sum.peak_sustained", l2_hz),
                                         ("l1", l1, "l1tex__t_bytes.sum.peak_sustained", l1_hz)):
        bw = g(per_cycle) * hz
        ai = div(flops, nbytes)
        roof = min(peak_flops, ai * bw) if not (math.isnan(ai) or math.isnan(bw)) else math.nan
        ridge = div(peak_flops, bw)
        d[f"peak_{level}_gbps"] = bw / 1e9
        d[f"pct_peak_{level}_bw"] = 100 * div(div(nbytes, t), bw)
        d[f"ai_{level}"] = ai  # flop per byte
        d[f"ridge_{level}"] = ridge
        d[f"roof_{level}_gflops"] = roof / 1e9
        d[f"pct_of_roof_{level}"] = 100 * div(achieved, roof)
        d[f"bound_{level}"] = "" if math.isnan(ai) or math.isnan(ridge) else ("memory" if ai < ridge else "compute")
    # instruction roofline: softmax spends its arithmetic in exp (XU), which flops don't count
    peak_ips = g("sm__inst_executed.sum.peak_sustained") * sm_hz
    d["warp_ginst_per_s"] = div(inst, t) / 1e9
    d["pct_peak_inst"] = 100 * div(div(inst, t), peak_ips)
    d["warp_inst_per_dram_sector"] = div(inst, dram / 32)
    d["warp_inst_per_l2_sector"] = div(inst, l2 / 32)
    return d


# ---------------------------------------------------------------------------------------
# the driver


def parse_shape(text):
    M, N = (int(d) for d in text.lower().split("x"))
    return M, N


def variant_block(name):
    """'S3_block_shfl/b256' -> 256; None for the pytorch variants."""
    m = re.search(r"/b(\d+)$", name)
    return int(m.group(1)) if m else None


def config_name(variant, shape, sm_clock):
    setting = f"{sm_clock}MHz" if sm_clock else "default"
    return f"{variant.replace('/', '_')}__{shape[0]}x{shape[1]}__{setting}"


def find_ncu(path):
    found = shutil.which(path) or next((p for p in ("/usr/local/cuda/bin/ncu", "/opt/nvidia/nsight-compute/ncu")
                                        if pathlib.Path(p).exists()), None)
    if not found:
        sys.exit(f"can't find {path}; pass --ncu /path/to/ncu")
    return found


def known_metrics(ncu):
    """base metric names this ncu knows on this gpu, or None if it won't say."""
    r = subprocess.run([ncu, "--query-metrics"], capture_output=True, text=True)
    names = {line.split()[0] for line in r.stdout.splitlines()
             if line.strip() and re.fullmatch(r"[a-z0-9]+__[a-z0-9_]+", line.split()[0])}
    return names or None


def extra_metrics(ncu):
    wanted = [m for group in EXTRA_METRICS.values() for m in group]
    known = known_metrics(ncu)
    if known is None:
        print("WARNING: `ncu --query-metrics` listed nothing, so the extra metrics aren't checked")
        return wanted
    dropped = [m for m in wanted if m.split(".")[0] not in known]
    if dropped:
        print(f"Not available in this ncu / GPU, left out ({len(dropped)}): {', '.join(dropped)}")
    return [m for m in wanted if m.split(".")[0] in known]


def profile_config(args, ncu, metrics, out_dir, workload, variant, shape, sm_clock, info):
    """run one config under ncu. writes <name>.ncu-rep, <name>.csv and, last, <name>.json."""
    name = config_name(variant.name, shape, sm_clock)
    meta = {**info, "workload": workload.name, "variant": variant.name, "dtype": str(variant.dtype).split(".")[-1],
            "M": shape[0], "N": shape[1], "block": variant_block(variant.name) or "",
            "sm_lock_mhz": sm_clock or "", "calls": args.calls}
    partial = out_dir / f"{name}.partial.ncu-rep"
    target = [sys.executable, "-m", "scripts.profile", "--target", "--workload", workload.name,
              "--variant", variant.name, "--shape", f"{shape[0]}x{shape[1]}", "--calls", str(args.calls),
              "--seed", str(args.seed), "--warmup", str(args.warmup)]
    cmd = [ncu, "--profile-from-start", "off", "--cache-control", "none", "--clock-control", "none",
           "--replay-mode", args.replay, "--set", "full", "--metrics", ",".join(metrics),
           "--export", str(partial), "--force-overwrite", *target]
    start = time.perf_counter()
    r = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    if r.returncode != 0 or not partial.exists():
        tail = "\n".join((r.stderr or r.stdout).strip().splitlines()[-15:])
        meta.update(status="failed", reason=f"ncu exit {r.returncode}: {tail}")
        (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=1))
        print(f"  FAILED {name}\n{tail}")
        return
    report = out_dir / f"{name}.ncu-rep"
    partial.rename(report)
    try:
        export_csv(ncu, report)
    except subprocess.CalledProcessError as e:
        meta.update(status="failed", reason=f"ncu --import failed: {e.stderr.strip()[-500:]}")
        (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=1))
        print(f"  FAILED {name}: {meta['reason']}")
        return
    meta.update(status="ok", reason="", profile_s=round(time.perf_counter() - start, 1))
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=1))
    print(f"  {name}: {meta['profile_s']} s", flush=True)


def export_csv(ncu, report):
    """every metric of every kernel in the report, in base units, to <report>.csv."""
    r = subprocess.run([ncu, "--import", str(report), "--csv", "--page", "raw", "--print-units", "base"],
                       capture_output=True, text=True, check=True)
    report.with_suffix(".csv").write_text(r.stdout)


def build_csv(out_dir, csv_path, workloads):
    """one row per config, from the saved per-config csvs. the median over the profiled calls."""
    rows = []
    for meta_path in sorted(out_dir.glob("*.json")):
        meta = json.loads(meta_path.read_text())
        row = dict(meta)
        if meta["status"] == "ok":
            kernels = read_ncu_csv(meta_path.with_suffix(".csv"))
            n_sm = next((k["device__attribute_multiprocessor_count"] for k in kernels
                         if "device__attribute_multiprocessor_count" in k), math.nan)
            for k in kernels:
                grid = [int(x) for x in re.findall(r"\d+", k["grid"])]
                if grid and not math.isnan(n_sm):
                    k["sms_with_work"] = min(n_sm, math.prod(grid))
            try:
                calls, per = per_call(kernels, int(meta["calls"]))
            except ValueError as e:
                row.update(status="failed", reason=str(e))
                rows.append(row)
                continue
            first = kernels[:per]
            row["kernels_per_call"] = per
            row["kernels"] = " ; ".join(k["kernel_name"] for k in first)
            row["grids"] = " ; ".join(k["grid"] for k in first)
            row["blocks"] = " ; ".join(k["block"] for k in first)
            M, N = int(meta["M"]), int(meta["N"])
            min_bytes = workloads[meta["workload"]].min_bytes((M, N), getattr(torch, meta["dtype"]))
            per_call_rows = [{**c, **derived(c, M, N, min_bytes)} for c in calls]
            for key in per_call_rows[0]:
                vals = [c[key] for c in per_call_rows if key in c]
                if all(isinstance(v, (int, float)) for v in vals):
                    good = [v for v in vals if not math.isnan(v)]
                    row[key] = statistics.median(good) if good else ""
                else:
                    row[key] = vals[0]
            # a locked clock is only a ceiling: say so if the kernel ran below it
            lock = meta["sm_lock_mhz"]
            if lock and isinstance(row.get("sm_mhz"), float) and abs(row["sm_mhz"] - lock) > CLOCK_TOLERANCE_MHZ:
                row["flags"] = "sm_clock_off"
        rows.append(row)
    if not rows:
        return 0

    first = ["run_id", "gpu", "git", "kernel_build", "driver", "torch", "ncu", "workload", "variant", "dtype",
             "M", "N", "block", "sm_lock_mhz", "status", "reason", "calls", "kernels_per_call",
             "kernels", "grids", "blocks", "flags", "profile_s"]
    sample = derived({}, 1, 1, 1)
    columns = first + [c for c in sample if c not in first]
    columns += sorted({k for r in rows for k in r} - set(columns))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, columns, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()})
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiments", nargs="*",
                   help="; ".join(f"{k}: {v}" for k, v in EXPERIMENT_HELP.items())
                   + f" (default: {', '.join(DEFAULT_EXPERIMENTS)})")
    p.add_argument("--workloads", help="comma-separated (default: all)")
    p.add_argument("--calls", type=int, default=3, help="back-to-back calls profiled per config")
    p.add_argument("--warmup", type=float, default=0.5, help="seconds of unprofiled calls first")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--replay", default="kernel", choices=["kernel", "application"],
                   help="ncu replay mode. 'application' reruns the whole process per pass (much slower)")
    p.add_argument("--ncu", default="ncu", help="path to ncu")
    p.add_argument("--rebuild", action="store_true", help="only rebuild the csvs from the saved reports")
    p.add_argument("--allow-dirty", action="store_true", help="run with uncommitted changes (for testing only)")
    # what runs under ncu
    p.add_argument("--target", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--workload", help=argparse.SUPPRESS)
    p.add_argument("--variant", help=argparse.SUPPRESS)
    p.add_argument("--shape", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.target:
        return run_target(args)

    from keb.energy import GpuEnergyMeter
    from keb.gpu_settings import GpuSettings, describe
    from keb.results import git_version
    from keb.workloads import WORKLOADS

    exps = experiments()
    names = list(args.experiments or DEFAULT_EXPERIMENTS)
    unknown = [n for n in names if n not in exps]
    if unknown:
        sys.exit(f"unknown experiment(s): {', '.join(unknown)}; choose from {', '.join(exps)}")
    # the ones that change gpu settings last, so the rest finish even without sudo
    names.sort(key=lambda n: any(exps[n][2]))
    wl_names = args.workloads.split(",") if args.workloads else list(WORKLOADS)
    if names == ["smoke"] and not args.workloads:
        wl_names = ["softmax"]

    version = git_version()
    if version.endswith("-dirty") and not (args.allow_dirty or args.rebuild):
        sys.exit(f"uncommitted changes ({version}); commit them first so the results record the code that ran")

    meter = GpuEnergyMeter()  # NVML: the gpu's name and pci id, and what --sm-clocks needs. no energy is read
    gpu_dir = re.sub(r"[^A-Za-z0-9]+", "_", meter.name)
    results_dir = REPO_ROOT / "results" / gpu_dir
    blocks_all = sorted({b for n in names for b in exps[n][1]})
    # rebuilding only needs min_bytes(), not the compiled kernels
    workloads = {w: WORKLOADS[w](blocks_all, kernels=not args.rebuild) for w in wl_names}

    if args.rebuild:
        for w in wl_names:
            for n in names:
                count = build_csv(REPO_ROOT / "profiles" / gpu_dir / f"{w}_{n}", results_dir / f"profile_{w}_{n}.csv",
                                  workloads)
                if count:
                    print(f"results/{gpu_dir}/profile_{w}_{n}.csv: {count} rows")
        return

    meter.check_matches_torch()
    ncu = find_ncu(args.ncu)
    ncu_version = subprocess.run([ncu, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    metrics = extra_metrics(ncu)
    if any(any(exps[n][2]) for n in names):
        if subprocess.run(["sudo", "-n", "nvidia-smi", "-L"], capture_output=True).returncode != 0:
            sys.exit("the clocks experiment needs passwordless `sudo nvidia-smi`; run the others by name")
    others = meter.other_processes()
    if others:
        print(f"WARNING: other processes are using this GPU (PIDs {', '.join(map(str, others))}); "
              "timings and clocks may be off, counts are not")
    info = {"run_id": time.strftime("%Y%m%d-%H%M%S"), "gpu": meter.name, "git": version,
            "kernel_build": "", "driver": meter.driver_version(), "torch": torch.__version__, "ncu": ncu_version}
    print(f"GPU: {meter.name}   code: {version}   ncu: {ncu_version}   {len(metrics)} extra metrics + --set full")

    for n in names:
        for w in wl_names:
            workload = workloads[w]
            if n not in experiments(type(workload)):
                print(f"\n######## {w} {n}: not for this workload, skipped")
                continue
            shapes_text, blocks, clocks, which = experiments(type(workload))[n]
            shapes = [parse_shape(s) for s in shapes_text.split(",")]
            info["kernel_build"] = workload.kernel_build
            if which == "all":
                variants = [v for v in workload.variants if variant_block(v.name) in (None, *blocks)]
            elif which == "kernels":
                variants = [v for v in workload.variants if variant_block(v.name) in blocks]
            else:
                variants = [v for v in workload.variants if v.name in which]
            out_dir = REPO_ROOT / "profiles" / gpu_dir / f"{w}_{n}"
            out_dir.mkdir(parents=True, exist_ok=True)

            todo = {}
            for sm_clock in clocks:
                for shape in shapes:
                    for v in variants:
                        name = config_name(v.name, shape, sm_clock)
                        done = out_dir / f"{name}.json"
                        if done.exists() and json.loads(done.read_text())["status"] in ("ok", "skipped"):
                            continue
                        reason = v.supported(shape)
                        if reason:
                            done.write_text(json.dumps({
                                **info, "workload": w, "variant": v.name, "dtype": str(v.dtype).split(".")[-1],
                                "M": shape[0], "N": shape[1], "block": variant_block(v.name) or "",
                                "sm_lock_mhz": sm_clock or "", "calls": args.calls,
                                "status": "skipped", "reason": reason}, indent=1))
                            continue
                        todo.setdefault(sm_clock, []).append((v, shape))
            total = sum(len(c) for c in todo.values())
            print(f"\n######## {w} {n}: {total} configs to profile -> {out_dir.relative_to(REPO_ROOT)}", flush=True)

            if total:
                gpu = GpuSettings(meter) if any(clocks) else None
                with gpu or contextlib.nullcontext():
                    for sm_clock, configs in todo.items():
                        if gpu:
                            gpu.apply(sm_clock, None)
                            print(f"##### {describe(sm_clock, None)}", flush=True)
                        for v, shape in configs:
                            profile_config(args, ncu, metrics, out_dir, workload, v, shape, sm_clock, info)
            count = build_csv(out_dir, results_dir / f"profile_{w}_{n}.csv", workloads)
            print(f"results/{gpu_dir}/profile_{w}_{n}.csv: {count} rows")


if __name__ == "__main__":
    main()
