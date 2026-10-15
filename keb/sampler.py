"""Record GPU clocks, temperature, power and throttling in the background.

measure() runs a Sampler during each window so we can tell afterwards whether
the GPU stayed in the same state the whole time (same clocks, no throttling).

Clock-event reasons are checked with an allowlist: during a measurement no
reason should be active, so every reason that shows up is flagged under its
own name, including ones this code doesn't know about yet.
"""

import statistics
import threading
import time

import pynvml

_PREFIX = "nvmlClocksEventReason"


def _reason_names():
    """Map each single-bit clock-event reason to its name, read from pynvml.

    Reading the names from pynvml (instead of listing them here) means reasons
    added in newer NVML versions get named automatically. Two names can share
    a bit (ApplicationsClocksSetting / UserDefinedClocks), so they're joined.
    """
    names = {}
    for attr in sorted(dir(pynvml)):
        if not attr.startswith(_PREFIX):
            continue
        bit = getattr(pynvml, attr)
        if bit and bit & (bit - 1) == 0:  # single bits only; skips None and All
            name = attr[len(_PREFIX):]
            names[bit] = f"{names[bit]}/{name}" if bit in names else name
    return names


REASON_NAMES = _reason_names()
GPU_IDLE = pynvml.nvmlClocksEventReasonGpuIdle


def reason_name(bit):
    return REASON_NAMES.get(bit, f"unknown_{bit:#x}")


def _bits(mask):
    """Split a bitmask into its individual set bits."""
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


class Sampler:
    def __init__(self, meter, interval_s=0.1):
        self.meter = meter
        self.interval_s = interval_s
        self.samples = []
        self.error = None
        self._running = False
        self._thread = None

    def start(self):
        self.samples = []
        self.error = None
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        self._thread.join()
        return self.samples

    def _loop(self):
        m = self.meter
        while self._running:
            try:
                self.samples.append({
                    "t": time.perf_counter(),
                    "power_w": m.power_w(),
                    "sm_mhz": m.sm_clock_mhz(),
                    "mem_mhz": m.mem_clock_mhz(),
                    "temp_c": m.temp_c(),
                    "reasons": m.clock_event_reasons(),
                })
            except pynvml.NVMLError as e:
                # Stop sampling rather than die silently in the background;
                # summarize() turns this into a flag.
                self.error = str(e)
                return
            time.sleep(self.interval_s)


def summarize(samples, error=None, clock_drift_limit=0.05, idle_allowed_frac=0.1):
    """Condense the samples from one window into a few numbers and flags.

    clock_drift_limit: flag a clock that moved by more than this fraction of its mean.
    idle_allowed_frac: GPU-idle samples tolerated before flagging. A sample can
        land in the moment before the first kernel starts, so a few are normal.
    """
    flags = []
    if error:
        flags.append("sampler_error")
    if not samples:
        return {"n_samples": 0, "flags": flags + ["no_samples"]}

    sm = [s["sm_mhz"] for s in samples]
    mem = [s["mem_mhz"] for s in samples]
    temps = [s["temp_c"] for s in samples]

    reasons_seen = 0
    for s in samples:
        reasons_seen |= s["reasons"]

    # Fraction of samples in which each reason was active.
    reason_frac = {
        reason_name(bit): sum(1 for s in samples if s["reasons"] & bit) / len(samples)
        for bit in _bits(reasons_seen)
    }

    for bit in _bits(reasons_seen):
        name = reason_name(bit)
        if bit == GPU_IDLE and reason_frac[name] <= idle_allowed_frac:
            continue
        flags.append(name)

    def drifted(values):
        return max(values) - min(values) > clock_drift_limit * statistics.mean(values)

    if drifted(sm):
        flags.append("sm_clock_drift")
    if drifted(mem):
        flags.append("mem_clock_drift")

    return {
        "n_samples": len(samples),
        "sm_mhz_mean": statistics.mean(sm),
        "sm_mhz_min": min(sm),
        "sm_mhz_max": max(sm),
        "mem_mhz_mean": statistics.mean(mem),
        "mem_mhz_min": min(mem),
        "mem_mhz_max": max(mem),
        "temp_c_start": temps[0],
        "temp_c_max": max(temps),
        "power_w_max": max(s["power_w"] for s in samples),
        "reasons_seen": reasons_seen,  # raw bitmask, kept so nothing is lost
        "reason_frac": reason_frac,
        "flags": flags,
    }
