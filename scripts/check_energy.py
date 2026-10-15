"""Sanity-check the GPU energy counter while the GPU is idle.

Run from the repo root:  python -m scripts.check_energy

1. How often does the energy counter actually change?
2. Does energy / time from the counter agree with the power readings?
"""

import statistics
import time

from keb.energy import GpuEnergyMeter


def counter_update_interval(meter, seconds=2.0):
    """Poll the counter as fast as possible and time the gaps between changes."""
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
    """Average power two ways over the same window: counter difference, and polled power."""
    power_samples = []
    e0, t0 = meter.energy_j(), time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        power_samples.append(meter.power_w())
        time.sleep(sample_every)
    e1, t1 = meter.energy_j(), time.perf_counter()
    return (e1 - e0) / (t1 - t0), statistics.mean(power_samples)


if __name__ == "__main__":
    meter = GpuEnergyMeter()
    print(f"GPU: {meter.name}")

    interval = counter_update_interval(meter)
    if interval is None:
        print("Energy counter did not change in 2 s")
    else:
        print(f"Energy counter updates about every {interval * 1000:.0f} ms")

    from_counter, from_power = counter_vs_power(meter)
    print(f"Average power from energy counter: {from_counter:.2f} W")
    print(f"Average of power readings:         {from_power:.2f} W")
