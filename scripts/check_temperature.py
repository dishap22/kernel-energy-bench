"""how much does gpu temperature change power and energy, with everything else held fixed?

locks the sm clock (so the clock can't move with temperature), lets the gpu cool down
idle, then runs one memory-bound softmax back to back in short windows while it heats
up. same kernel, same input, same clock in every window, so any change in power comes
from temperature: a hotter chip leaks more current.

run from the repo root on the server (the clock lock needs passwordless sudo nvidia-smi):
    python -m scripts.check_temperature
    python -m scripts.check_temperature --sm-clock 0     # no lock, e.g. on a laptop

takes about 5-15 min: up to 5 min cooling, then until the temperature levels off (at most 10 min).
"""

import argparse
import statistics
import time

import torch

from keb.energy import GpuEnergyMeter
from keb.gpu_settings import GpuSettings
from keb.measure import measure
from keb.results import git_version
from keb.runner import GRAPH_REPLAY_S, MAX_GRAPH_CALLS, as_graph, calls_for, check_clocks

SETTLE_S = 60.0  # temperature counts as levelled off once it moved at most SETTLE_C over this long
SETTLE_C = 1.0


def levelled(temps):
    """temps: (seconds, temperature) pairs. true once the last SETTLE_S changed by at most SETTLE_C."""
    now = temps[-1][0]
    earlier = [c for t, c in temps if t <= now - SETTLE_S]
    return bool(earlier) and abs(temps[-1][1] - earlier[-1]) <= SETTLE_C


def cool_down(meter, max_s):
    """sit idle until the temperature stops falling, or for at most max_s."""
    start = time.perf_counter()
    temps = [(0.0, meter.temp_c())]
    while not levelled(temps) and temps[-1][0] < max_s:
        time.sleep(5)
        temps.append((time.perf_counter() - start, meter.temp_c()))
    print(f"cool down: {temps[0][1]} -> {temps[-1][1]} C in {temps[-1][0]:.0f} s")


def heat_up(fn, meter, window_s, max_s, sm_lock):
    """run fn in back to back windows until the temperature levels off. returns one result per window."""
    n = calls_for(fn, meter, window_s)
    # replay from a cuda graph, like the real runs, so launches never leave the gpu idle
    calls = max(1, min(MAX_GRAPH_CALLS, round(GRAPH_REPLAY_S / (window_s / n))))
    fn = as_graph(fn, calls)
    n = max(1, round(n / calls))

    start = time.perf_counter()
    windows, temps = [], []
    while True:
        r = measure(fn, n, meter, calls=calls)
        r["flags"] = r.get("flags", []) + check_clocks(r, sm_lock, None)
        r["t_s"] = time.perf_counter() - start
        windows.append(r)
        temps.append((r["t_s"], r["temp_c_max"]))
        if levelled(temps) or r["t_s"] >= max_s:
            break
    print(f"heat up:   {windows[0]['temp_c_start']} -> {windows[-1]['temp_c_max']} C in {windows[-1]['t_s']:.0f} s, "
          f"{len(windows)} windows of {n * calls} calls")
    return windows


def slope(xs, ys):
    """least-squares slope of ys against xs."""
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else float("nan")


def report(windows):
    # a capped, throttled or off-lock window changed something other than temperature, so leave it out
    clean = [w for w in windows if not w["flags"]]
    dropped = sorted({f for w in windows for f in w["flags"]})
    print(f"\n{len(clean)} of {len(windows)} windows clean" + (f" (left out: {', '.join(dropped)})" if dropped else ""))
    if len(clean) < 3:
        print("too few clean windows to fit anything")
        return

    for w in clean:
        w["temp_c"] = (w["temp_c_start"] + w["temp_c_max"]) / 2

    # one line per degree, medians over the windows that landed there
    print("\n temp (C)  windows   power (W)   time/call (us)   energy/call (mJ)   SM clock (MHz)")
    for c in sorted({round(w["temp_c"]) for w in clean}):
        ws = [w for w in clean if round(w["temp_c"]) == c]
        med = lambda k: statistics.median(w[k] for w in ws)
        print(f" {c:8d} {len(ws):8d} {med('avg_power_w'):11.1f} {1e6 * med('time_per_call_s'):16.1f} "
              f"{1e3 * med('energy_per_call_j'):18.2f} {med('sm_mhz_mean'):16.0f}")

    temps = [w["temp_c"] for w in clean]
    power = [w["avg_power_w"] for w in clean]
    energy = [w["energy_per_call_j"] for w in clean]
    tpc = [w["time_per_call_s"] for w in clean]
    span = max(temps) - min(temps)
    print(f"\nover {min(temps):.0f}-{max(temps):.0f} C ({span:.0f} degrees):")
    print(f"  power         {slope(temps, power):+.2f} W per degree")
    print(f"  energy / call {100 * slope(temps, energy) / statistics.mean(energy):+.2f}% per degree")
    print(f"  time / call   {100 * slope(temps, tpc) / statistics.mean(tpc):+.2f}% per degree (should be ~0)")
    if span < 10:
        print("  (less than 10 degrees of range, so these slopes are rough)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sm-clock", type=int, default=1500,
                   help="MHz to lock the SM clock at (0 = don't lock). low enough to stay under the power cap")
    p.add_argument("--shape", default="16384x4096", help="softmax input, MxN fp32 (default: 256 MB, DRAM-bound)")
    p.add_argument("--window", type=float, default=2.0, help="seconds per window")
    p.add_argument("--cool", type=float, default=300.0, help="max seconds to cool down first (0 to skip)")
    p.add_argument("--heat", type=float, default=600.0, help="max seconds of heating")
    args = p.parse_args()

    meter = GpuEnergyMeter()
    meter.check_matches_torch()
    print(f"GPU: {meter.name}   code: {git_version()}")
    M, N = (int(v) for v in args.shape.split("x"))
    x = torch.randn(M, N, device="cuda")
    fn = lambda: torch.softmax(x, dim=-1)
    sm_lock = args.sm_clock or None
    print(f"softmax {M} x {N} fp32, SM clock " + (f"locked at {sm_lock} MHz" if sm_lock else "unlocked"))

    with GpuSettings(meter) as gpu:
        if sm_lock:
            gpu.check([sm_lock], [])
            gpu.apply(sm_clock=sm_lock)
        if args.cool > 0:
            cool_down(meter, args.cool)
        windows = heat_up(fn, meter, args.window, args.heat, sm_lock)
    report(windows)


if __name__ == "__main__":
    main()
