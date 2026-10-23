"""measure the energy and time of a gpu function by running it many times."""

import time

import torch

from keb.sampler import Sampler, summarize


def measure(fn, n, meter, sample=True, calls=1):
    """run fn() n times back to back and return energy and time per call.

    fn launches gpu work and takes no arguments, e.g. lambda: torch.softmax(x, dim=-1).
    calls is how many calls one fn() makes (a cuda graph replays many).
    sample=False skips the background sampler (clocks, temperature, flags).
    """
    # start from an empty gpu queue so earlier work isn't counted
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    sampler = Sampler(meter) if sample else None
    limit_before = meter.power_limit_w()

    if sampler:
        sampler.start()
    e0 = meter.energy_j()
    t0 = time.perf_counter()
    start.record()

    for _ in range(n):
        fn()

    end.record()
    # launches return straight away, so wait for the gpu to actually finish
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    e1 = meter.energy_j()
    samples = sampler.stop() if sampler else None
    limit_after = meter.power_limit_w()

    energy_j = e1 - e0
    gpu_s = start.elapsed_time(end) / 1000  # elapsed_time() is in ms
    wall_s = t1 - t0

    result = {
        "n": n * calls,
        "energy_j": energy_j,
        "gpu_s": gpu_s,
        "wall_s": wall_s,
        "energy_per_call_j": energy_j / (n * calls),
        "time_per_call_s": gpu_s / (n * calls),
        # the counter covers the wall clock window, so divide by wall time
        "avg_power_w": energy_j / wall_s,
        "power_limit_w": limit_after,  # None if the gpu doesn't report one
    }
    if sampler:
        result.update(summarize(samples, sampler.error))
    if limit_before != limit_after:
        # someone changed the power limit mid-window, so the result mixes two settings
        result.setdefault("flags", []).append("power_limit_changed")
    return result


def host_time_per_call(fn, n=200, trials=3):
    """seconds of cpu time it takes to launch one fn() call (median of trials).

    if this gets close to the gpu time per call, the gpu finishes each call before
    python launches the next and sits idle in between.
    """
    times = []
    for _ in range(trials):
        torch.cuda.synchronize()
        # a dummy kernel keeps the gpu busy (~0.1-0.2 s) so the launches below never wait
        # for it and we time only the launching. n stays under the ~1000 launches cuda can queue
        torch.cuda._sleep(200_000_000)
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        times.append((time.perf_counter() - t0) / n)
    torch.cuda.synchronize()
    return sorted(times)[len(times) // 2]
