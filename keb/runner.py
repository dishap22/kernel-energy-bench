"""Run every variant of a workload over a list of shapes and record the results.

For each shape:
  1. Skip variants that say they can't run it (recorded with the reason).
  2. Check each remaining variant's output against the FP64 reference.
     Wrong or crashing variants are recorded as failed and never measured.
  3. Before the first measurement of the sweep, heat-soak the GPU so every
     variant is measured at about the same temperature.
  4. Measure the correct ones `repeats` times. Each round runs the variants in a
     fresh random order, so slow drift (e.g. the GPU heating up) is spread over
     all of them instead of always hitting whichever runs last.
"""

import random
import time

import torch

from keb.measure import measure


def calls_for(fn, meter, seconds):
    """How many calls of fn fill roughly `seconds`. Doubles as a short warm-up."""
    n = 1
    while True:
        r = measure(fn, n, meter, sample=False)
        if r["gpu_s"] >= 0.2:
            return max(1, round(seconds / r["time_per_call_s"]))
        n *= 4


def heat_soak(fn, meter, max_s, settle_s=30.0, settle_c=1.0):
    """Keep the GPU busy until its temperature levels off, or for at most max_s.

    A hotter GPU leaks more current, so the same work costs more energy. Without
    a soak, whatever is measured first (on a cold GPU) looks cheaper. "Levelled
    off" means it rose by at most settle_c over the last settle_s seconds.
    """
    if max_s <= 0:
        return
    n = calls_for(fn, meter, 1.0)  # work in ~1 s chunks
    start = time.perf_counter()
    temps = []  # (seconds since start, temperature)
    while True:
        measure(fn, n, meter, sample=False)
        elapsed = time.perf_counter() - start
        temps.append((elapsed, meter.temp_c()))
        earlier = [c for t, c in temps if t <= elapsed - settle_s]
        if earlier and temps[-1][1] - earlier[-1] <= settle_c:
            why = "levelled off"
            break
        if elapsed >= max_s:
            why = "time limit reached"
            break
    print(f"  heat soak: {temps[0][1]} -> {temps[-1][1]} C in {elapsed:.0f} s ({why})")


def run_sweep(workload, shapes, meter, writer, info, window_s=10.0, warmup_s=2.0,
              repeats=3, seed=0, soak_s=120.0):
    """info: columns shared by every row (run_id, gpu, git).
    soak_s: longest heat soak before the first measurement (0 to skip)."""
    rng = random.Random(seed)
    soaked = False

    for shape in shapes:
        M, N = shape
        print(f"\n=== {workload.name} M={M} N={N} ===")
        x = workload.make_input(shape, seed)
        ref = workload.reference(x)

        ready = []
        for v in workload.variants:
            row = {**info, "workload": workload.name, "variant": v.name,
                   "dtype": str(v.dtype).replace("torch.", ""), "M": M, "N": N}

            reason = v.supported(shape)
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

            row.update(errors)
            if not ok:
                writer.write({**row, "status": "failed", "reason": "wrong output"})
                print(f"  FAIL  {v.name:24} wrong output {errors}")
                continue
            ready.append((v, fn, row))
        del ref  # the FP64 reference is large; it's not needed for timing

        print(f"  {len(ready)} variants passed the correctness check; calibrating")
        plans = [(v, fn, row, calls_for(fn, meter, window_s)) for v, fn, row in ready]
        if plans and not soaked:
            heat_soak(plans[0][1], meter, soak_s)
            soaked = True

        for rep in range(repeats):
            rng.shuffle(plans)
            for v, fn, row, n in plans:
                measure(fn, max(1, round(n * warmup_s / window_s)), meter, sample=False)
                r = measure(fn, n, meter)
                gbps = workload.min_bytes(shape, v.dtype) / r["time_per_call_s"] / 1e9
                writer.write({**row, **r, "status": "ok", "repeat": rep, "achieved_gbps": gbps})
                print(
                    f"  rep {rep}  {v.name:24} {r['time_per_call_s'] * 1e6:10.1f} us "
                    f"{r['energy_per_call_j'] * 1e3:10.3f} mJ {r['avg_power_w']:6.1f} W "
                    f"{gbps:7.1f} GB/s  {', '.join(r['flags']) or ''}"
                )
