"""Measure PyTorch softmax with keb.measure, and check energy doubles when n doubles.

Run from the repo root on a machine with a CUDA build of PyTorch:
    python -m scripts.try_measure
"""

import torch

from keb.energy import GpuEnergyMeter
from keb.measure import measure

WINDOW_S = 10.0  # target length of one measurement


def show(label, r):
    print(
        f"{label:>6}: n={r['n']:>6}  energy={r['energy_j']:8.2f} J  "
        f"time/call={r['time_per_call_s'] * 1e6:8.1f} us  "
        f"energy/call={r['energy_per_call_j'] * 1e3:7.3f} mJ  "
        f"power={r['avg_power_w']:6.1f} W"
    )
    print(
        f"{'':>6}  SM clock {r['sm_mhz_min']}-{r['sm_mhz_max']} MHz  "
        f"mem clock {r['mem_mhz_mean']:.0f} MHz  "
        f"temp {r['temp_c_start']}->{r['temp_c_max']} C  "
        f"flags: {', '.join(r['flags']) or 'none'}"
    )


if __name__ == "__main__":
    meter = GpuEnergyMeter()
    print(f"GPU: {meter.name}")

    # 8192 x 8192 fp32 = 256 MB, bigger than the L40S's 96 MB L2,
    # so each call has to read from DRAM.
    x = torch.randn(8192, 8192, device="cuda")
    fn = lambda: torch.softmax(x, dim=-1)

    # Rough time per call, to pick how many calls fill the window. The first
    # calls include one-off setup (kernel loading, allocation), so skip them.
    measure(fn, 20, meter)
    quick = measure(fn, 20, meter)
    n = max(1, int(WINDOW_S / quick["time_per_call_s"]))

    # Warm-up: let clocks and temperature settle before measuring.
    measure(fn, n // 3, meter)

    one = measure(fn, n, meter)
    two = measure(fn, 2 * n, meter)
    show("n", one)
    show("2n", two)
    print(f"energy(2n) / energy(n) = {two['energy_j'] / one['energy_j']:.3f}  (should be close to 2)")
