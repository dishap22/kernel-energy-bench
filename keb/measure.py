"""Measure the energy and time of a GPU function by running it many times."""

import time

import torch


def measure(fn, n, meter):
    """Run fn() n times back to back and return energy and time per call.

    fn must launch GPU work and take no arguments, e.g.
    lambda: torch.softmax(x, dim=-1). A single call is far shorter than the
    energy counter's ~100 ms update, so we measure the whole loop and divide.
    """
    # Start from an empty GPU queue so earlier work isn't counted.
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    e0 = meter.energy_j()
    t0 = time.perf_counter()
    start.record()

    for _ in range(n):
        fn()

    end.record()
    # Launches return immediately; wait until the GPU has actually finished.
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    e1 = meter.energy_j()

    energy_j = e1 - e0
    gpu_s = start.elapsed_time(end) / 1000  # elapsed_time() is in ms
    wall_s = t1 - t0

    return {
        "n": n,
        "energy_j": energy_j,
        "gpu_s": gpu_s,
        "wall_s": wall_s,
        "energy_per_call_j": energy_j / n,
        "time_per_call_s": gpu_s / n,
        # The counter covers the wall-clock window, so divide by wall time.
        "avg_power_w": energy_j / wall_s,
    }
