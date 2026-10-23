"""check that the background sampler doesn't change time or energy per call.

measures the same softmax with the sampler on and off, taking turns, for a long kernel
and a very short one. short kernels are the risky case: the sampler thread briefly
pauses python's launch loop, which could leave the gpu idle.

run from the repo root:  python -m scripts.check_sampler_overhead
"""

import statistics

import torch

from keb.energy import GpuEnergyMeter
from keb.measure import measure
from keb.runner import calls_for

WINDOW_S = 3.0
PAIRS = 5


def compare(label, x, meter):
    fn = lambda: torch.softmax(x, dim=-1)
    n = calls_for(fn, meter, WINDOW_S)
    measure(fn, n, meter, sample=False)  # warm up

    results = {True: [], False: []}
    for i in range(PAIRS):
        # swap the order every pair so slow drift (like the gpu heating up) hits both equally
        order = (True, False) if i % 2 == 0 else (False, True)
        for sample in order:
            results[sample].append(measure(fn, n, meter, sample=sample))

    def med(sample, key):
        return statistics.median(r[key] for r in results[sample])

    print(f"\n{label}: {tuple(x.shape)}, n={n} calls per window")
    for key, unit, scale in [("time_per_call_s", "us", 1e6), ("energy_per_call_j", "uJ", 1e6)]:
        on, off = med(True, key), med(False, key)
        print(
            f"  {key:18} sampler on {on * scale:10.2f} {unit}   "
            f"off {off * scale:10.2f} {unit}   difference {100 * (on - off) / off:+.2f}%"
        )


if __name__ == "__main__":
    meter = GpuEnergyMeter()
    print(f"GPU: {meter.name}")
    compare("long kernel", torch.randn(8192, 8192, device="cuda"), meter)
    compare("short kernel", torch.randn(32, 1024, device="cuda"), meter)
