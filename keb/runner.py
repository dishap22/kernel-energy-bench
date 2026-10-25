"""run every variant of a workload over a list of shapes and write the results.

for each shape:
  1. skip variants that can't run it, and check the rest against the fp64 reference.
     skipped and wrong variants get a row saying why, and are never measured.
  2. turn each variant's calls into a cuda graph, and time how long a launch takes.
  3. heat soak the gpu until its temperature levels off.
  4. measure in rounds: each round measures every variant once, in a new random order.
     two variants in the same round ran minutes apart at about the same temperature,
     so slow drift hits every variant about equally.
"""

import random
import time

import torch

from keb.measure import host_time_per_call, measure

# flag a window if launching a call takes at least this much of the call's gpu time since the gpu then waits on python between calls
LAUNCH_BOUND_FRAC = 0.75

# a cuda graph holds about this much gpu work, capped at MAX_GRAPH_CALLS calls
GRAPH_REPLAY_S = 0.002
MAX_GRAPH_CALLS = 1000

# clocks within this count as equal (ada's clock steps are 15 MHz)
CLOCK_TOLERANCE_MHZ = 15


def calls_for(fn, meter, seconds, calls=1):
    """how many fn() calls fill roughly `seconds`. doubles as a short warm-up."""
    n = 1
    while True:
        r = measure(fn, n, meter, sample=False, calls=calls)
        if r["gpu_s"] >= 0.2:
            return max(1, round(seconds / (r["time_per_call_s"] * calls)))
        n *= 4


def heat_soak(fn, meter, max_s, settle_s=30.0, settle_c=1.0):
    """keep the gpu busy until its temperature stops moving, or for at most max_s.

    a hotter gpu leaks more current, so the same work costs more energy (~0.4% per degree on the L40S, from scripts/check_temperature).
    "stopped moving" means it changed by at most settle_c, up or down, over the last settle_s.
    """
    if max_s <= 0:
        return
    n = calls_for(fn, meter, 1.0)  # ~1 s chunks
    start = time.perf_counter()
    temps = []  # (seconds since start, temperature)
    while True:
        measure(fn, n, meter, sample=False)
        elapsed = time.perf_counter() - start
        temps.append((elapsed, meter.temp_c()))
        earlier = [c for t, c in temps if t <= elapsed - settle_s]
        # abs() matters: after switching to a lower clock the gpu is cooling, which isn't settled either
        if earlier and abs(temps[-1][1] - earlier[-1]) <= settle_c:
            why = "levelled off"
            break
        if elapsed >= max_s:
            why = "time limit reached"
            break
    print(f"  heat soak: {temps[0][1]} -> {temps[-1][1]} C in {elapsed:.0f} s ({why})")


def as_graph(fn, calls):
    """capture `calls` back to back fn() calls in a cuda graph and return a function that replays it.

    a replay is one launch from python however many calls it holds, so even the
    shortest kernels run back to back without waiting on python.
    """
    # pytorch's docs ask for a few warm-up calls on a side stream before capturing
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            fn()
    return graph.replay


def check_clocks(r, sm_lock, sm_max):
    """flags for an sm clock that isn't what this run asked for (sm_lock None = unlocked)."""
    flags = []
    if "sm_mhz_min" not in r:
        return flags
    if sm_lock:
        # the cap, heat, or someone resetting the gpu can all move a locked clock
        if max(abs(r["sm_mhz_min"] - sm_lock), abs(r["sm_mhz_max"] - sm_lock)) > CLOCK_TOLERANCE_MHZ:
            flags.append("sm_clock_off_lock")
    elif sm_max and not r["reasons_seen"] and r["sm_mhz_max"] < sm_max - CLOCK_TOLERANCE_MHZ:
        # unlocked and nothing holding it down, but still below max: probably locked by someone else
        flags.append("sm_clock_below_max")
    return flags


def correct_variants(workload, x, row_info, writer):
    """prepare every variant for input x and keep the ones that run and give the right answer."""
    ref = workload.reference(x)
    M, N = x.shape
    ready = []
    for v in workload.variants:
        row = {**row_info, "workload": workload.name, "variant": v.name,
               "dtype": str(v.dtype).replace("torch.", ""), "M": M, "N": N}
        reason = v.supported((M, N))
        if reason:
            writer.write({**row, "status": "skipped", "reason": reason})
            print(f"  skip  {v.name:24} {reason}")
            continue
        try:
            fn = v.prepare(x)
            out = fn()
            torch.cuda.synchronize()
            ok, errors = workload.check(out, ref)
        except RuntimeError as e:  # launch failures, out of memory, ...
            writer.write({**row, "status": "failed", "reason": str(e)})
            print(f"  FAIL  {v.name:24} {e}")
            continue
        row["errors"] = errors
        if not ok:
            writer.write({**row, "status": "failed", "reason": "wrong output"})
            print(f"  FAIL  {v.name:24} wrong output {errors}")
            continue
        ready.append((v, fn, row))
    return ready


def plan(fn, row, meter, window_s, graph):
    """work out how to measure one variant: (fn to call, its row, fn() calls per window, calls per fn())."""
    n = calls_for(fn, meter, window_s)
    per_call_s = window_s / n
    calls = 1
    if graph:
        calls = max(1, min(MAX_GRAPH_CALLS, round(GRAPH_REPLAY_S / per_call_s)))
        fn = as_graph(fn, calls)
        n = max(1, round(n / calls))
    # enough launches to time, without queueing more than ~0.2 s of gpu work
    k = max(10, min(200, int(0.2 / (per_call_s * calls))))
    host_s = host_time_per_call(fn, n=k) / calls
    return fn, {**row, "graph_calls": calls if graph else "", "host_s_per_call": host_s}, n, calls


def run_sweep(workload, shapes, meter, writer, info, window_s=10.0, warmup_s=2.0,
              repeats=3, seed=0, order_seed=None, soak_s=120.0, graph=True):
    """info: columns shared by every row (run_id, gpu, git, sm_lock_mhz, ...).
    seed makes the inputs, order_seed (default: seed) shuffles the order.
    soak_s: longest heat soak before each shape (0 to skip).
    graph: launch through cuda graphs instead of one call at a time from python."""
    rng = random.Random(seed if order_seed is None else order_seed)
    sm_lock = info.get("sm_lock_mhz") or None
    clock_range = meter.sm_clock_range_mhz()
    sm_max = clock_range[1] if clock_range else None

    for M, N in shapes:
        print(f"\n=== {workload.name} M={M} N={N} ===")
        x = workload.make_input((M, N), seed)
        ready = correct_variants(workload, x, info, writer)
        print(f"  {len(ready)} variants passed the correctness check; calibrating")
        plans = [(v, *plan(fn, row, meter, window_s, graph)) for v, fn, row in ready]
        if plans:
            # every shape gets its own soak, since the next shape may settle at a different temperature
            heat_soak(plans[0][1], meter, soak_s)

        for rep in range(repeats):
            rng.shuffle(plans)
            for v, fn, row, n, calls in plans:
                measure(fn, max(1, round(n * warmup_s / window_s)), meter, sample=False, calls=calls)
                r = measure(fn, n, meter, calls=calls)
                r["flags"] = r.get("flags", []) + check_clocks(r, sm_lock, sm_max)
                if row["host_s_per_call"] >= LAUNCH_BOUND_FRAC * r["time_per_call_s"]:
                    r["flags"].append("launch_bound")
                gbps = workload.min_bytes((M, N), v.dtype) / r["time_per_call_s"] / 1e9
                writer.write({**row, **r, "status": "ok", "repeat": rep, "achieved_gbps": gbps})
                print(
                    f"  rep {rep}  {v.name:24} {r['time_per_call_s'] * 1e6:10.1f} us "
                    f"{r['energy_per_call_j'] * 1e3:10.3f} mJ {r['avg_power_w']:6.1f} W "
                    f"{gbps:7.1f} GB/s  {', '.join(r['flags']) or ''}"
                )
