"""check that measured energy is proportional to the number of calls.

run from the repo root:  python -m scripts.check_linearity

if energy(2n) / energy(n) is 2, there's no fixed offset per window (from the counter's
~100 ms update lag, or starting and stopping the loop), so per-call numbers don't depend
on the window length. the gpu is heat soaked first and n / 2n windows take turns, so the
gpu warming up can't look like non-linearity (the first version of this check got 2.045
that way). done for a long DRAM-bound call and a short L2-resident one.
"""

import statistics

import torch

from keb.energy import GpuEnergyMeter
from keb.measure import measure
from keb.runner import calls_for, heat_soak

WINDOW_S = 5.0  # the n window; 2n is twice as long
ROUNDS = 4


def check(label, fn, meter):
    n = calls_for(fn, meter, WINDOW_S)
    heat_soak(fn, meter, max_s=120)
    ratios, offsets = [], []
    for i in range(ROUNDS):
        # alternate order so that if there is any drift in one round, the other rounds cancel it out
        order = (1, 2) if i % 2 == 0 else (2, 1)
        r = {k: measure(fn, k * n, meter) for k in order}
        ratios.append(r[2]["energy_j"] / r[1]["energy_j"])
        # E(k n) = offset + k * slope, so offset = 2 E(n) - E(2n)
        offsets.append(2 * r[1]["energy_j"] - r[2]["energy_j"])
        flags = sorted(set(r[1]["flags"]) | set(r[2]["flags"]))
        print(f"  round {i}: E(n) {r[1]['energy_j']:8.2f} J  E(2n) {r[2]['energy_j']:8.2f} J  "
              f"ratio {ratios[-1]:.4f}  temp {r[1]['temp_c_start']}/{r[2]['temp_c_start']} C  "
              f"{', '.join(flags)}")
    print(f"{label}: n = {n} calls ({WINDOW_S:g} s), energy(2n) / energy(n) median {statistics.median(ratios):.4f} "
          f"(range {min(ratios):.4f}-{max(ratios):.4f}); fixed offset per window "
          f"{statistics.median(offsets):+.2f} J = {100 * statistics.median(offsets) / r[1]['energy_j']:+.2f}% of E(n)\n")


if __name__ == "__main__":
    meter = GpuEnergyMeter()
    print(f"GPU: {meter.name}\n")
    # 256 MB fp32, way over the L40S's 96 MB L2, so every call reads DRAM
    big = torch.randn(8192, 8192, device="cuda")
    check("long call (8192 x 8192)", lambda: torch.softmax(big, dim=-1), meter)
    # 16 MB in + 16 MB out stays in L2, ~10 us per call on the L40S
    small = torch.randn(1024, 4096, device="cuda")
    check("short call (1024 x 4096)", lambda: torch.softmax(small, dim=-1), meter)
