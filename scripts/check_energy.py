"""sanity check the gpu energy counter, idle and under load.

run from the repo root:  python -m scripts.check_energy

1. how often does the energy counter actually change?
2. does energy / time from the counter agree with the power readings?
   checked twice: with the gpu idle, and while it runs a DRAM-bound softmax back to
   back (the same kernel and shape as scripts/check_temperature). the load case is the
   one that matters, since every real measurement is taken under load.
"""

import argparse
import collections
import statistics
import time

import torch

from keb.energy import GpuEnergyMeter
from keb.results import git_version
from keb.runner import GRAPH_REPLAY_S, MAX_GRAPH_CALLS, as_graph, calls_for


def counter_update_interval(meter, seconds=2.0):
    """poll the counter as fast as possible and time the gaps between changes."""
    change_times = []
    last = meter.energy_j()
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        value = meter.energy_j()
        if value != last:
            change_times.append(time.perf_counter())
            last = value
    gaps = [b - a for a, b in zip(change_times, change_times[1:])]
    return statistics.median(gaps) if gaps else None


def counter_vs_power(meter, seconds=5.0, sample_every=0.05):
    """average power two ways over the same window: from the counter, and from polled power."""
    power_samples = []
    e0, t0 = meter.energy_j(), time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        power_samples.append(meter.power_w())
        time.sleep(sample_every)
    e1, t1 = meter.energy_j(), time.perf_counter()
    return (e1 - e0) / (t1 - t0), statistics.mean(power_samples)


def counter_vs_power_loaded(meter, fn, seconds=5.0, warmup_s=2.0, sample_every=0.05):
    """the same comparison while fn() keeps the gpu busy the whole window.

    fn is launched in chunks of about sample_every seconds of gpu work, and power is read
    once per chunk. at most two chunks are queued ahead, so the gpu never runs dry and
    the readings stay spread over the window.
    """
    n = calls_for(fn, meter, sample_every)  # fn() calls per chunk
    # replay from a cuda graph, like the real runs, so launches never leave the gpu idle
    calls = max(1, min(MAX_GRAPH_CALLS, round(GRAPH_REPLAY_S / (sample_every / n))))
    fn = as_graph(fn, calls)
    n = max(1, round(n / calls))

    queued = collections.deque()

    def launch_chunk():
        for _ in range(n):
            fn()
        done = torch.cuda.Event()
        done.record()
        queued.append(done)
        if len(queued) > 2:
            queued.popleft().synchronize()

    # warm up so the window starts at a steady power, not on the way up from idle
    start = time.perf_counter()
    while time.perf_counter() - start < warmup_s:
        launch_chunk()

    power_samples = []
    e0, t0 = meter.energy_j(), time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        launch_chunk()
        power_samples.append(meter.power_w())
    # read before draining the queue, so the whole window was under load
    e1, t1 = meter.energy_j(), time.perf_counter()
    torch.cuda.synchronize()
    return (e1 - e0) / (t1 - t0), statistics.mean(power_samples)


def print_comparison(label, from_counter, from_power):
    print(f"{label}:")
    print(f"  Average power from energy counter: {from_counter:.2f} W")
    print(f"  Average of power readings:         {from_power:.2f} W")
    print(f"  difference {100 * (from_counter - from_power) / from_power:+.1f}%")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shape", default="16384x4096", help="softmax input for the load, MxN fp32 (default: 256 MB, DRAM-bound)")
    args = p.parse_args()

    meter = GpuEnergyMeter()
    meter.check_matches_torch()
    print(f"GPU: {meter.name}   code: {git_version()}")

    interval = counter_update_interval(meter)
    if interval is None:
        print("Energy counter did not change in 2 s")
    else:
        print(f"Energy counter updates about every {interval * 1000:.0f} ms")

    print_comparison("\nidle", *counter_vs_power(meter))

    M, N = (int(v) for v in args.shape.split("x"))
    x = torch.randn(M, N, device="cuda")
    print_comparison(f"\nunder load (torch.softmax {M} x {N} fp32, back to back)",
                     *counter_vs_power_loaded(meter, lambda: torch.softmax(x, dim=-1)))
