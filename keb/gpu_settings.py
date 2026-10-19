"""Lock the SM clock and set the power limit for a sweep, and always put them back.

Changing these needs root, so every change goes through `sudo -n nvidia-smi`
(passwordless sudo for nvidia-smi only; -n makes sudo fail instead of waiting
for a password nobody will type). Without that access, run sweeps without
--sm-clocks / --power-limits and nothing here is used.

Use it as a with-block:

    with GpuSettings(meter) as gpu:
        gpu.apply(sm_clock=1500, power_limit=250)
        ...measure...

Leaving the block for any reason (finished, an error, Ctrl+C, the process being
told to stop) unlocks the clocks and restores the default power limit. A GPU
left locked would silently change every later measurement, by anyone.
"""

import signal
import subprocess

# Signals that normally kill the process without running cleanup code:
# SIGTERM (kill, job schedulers) and SIGHUP (the SSH connection dropped while
# the run wasn't inside tmux). SIGHUP doesn't exist on Windows.
_STOP_SIGNALS = [s for s in ("SIGTERM", "SIGHUP") if hasattr(signal, s)]


def _raise_exit(signum, frame):
    # Turn the signal into an ordinary exception, so with-blocks and finally:
    # clauses run on the way out.
    raise SystemExit(128 + signum)


def describe(sm_clock, power_limit):
    clock = f"SM clock locked at {sm_clock} MHz" if sm_clock else "SM clock unlocked"
    limit = f"power limit {power_limit:g} W" if power_limit else "default power limit"
    return f"{clock}, {limit}"


class GpuSettings:
    def __init__(self, meter):
        self.meter = meter
        self.bus_id = meter.pci_bus_id()  # so nvidia-smi changes the GPU we measure
        self.default_limit_w = meter.default_power_limit_w()
        self._changed = False
        self._old_handlers = {}

    def _nvidia_smi(self, *args):
        cmd = ["sudo", "-n", "nvidia-smi", "-i", self.bus_id, *args]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"`{' '.join(cmd)}` failed: {(r.stderr or r.stdout).strip()}")

    def check(self, sm_clocks, power_limits):
        """Refuse values the GPU won't accept, before any time is spent measuring."""
        lo, hi = self.meter.power_limit_range_w()
        for w in power_limits:
            if w is not None and not lo <= w <= hi:
                raise ValueError(f"power limit {w:g} W is outside this GPU's range {lo:g}-{hi:g} W")
        clock_range = self.meter.sm_clock_range_mhz()
        for c in sm_clocks:
            if c is not None and clock_range and not clock_range[0] <= c <= clock_range[1]:
                raise ValueError(f"SM clock {c} MHz is outside this GPU's range "
                                 f"{clock_range[0]}-{clock_range[1]} MHz")

    def apply(self, sm_clock=None, power_limit=None):
        """Set both knobs. None means the default: clocks unlocked, default power limit.

        Both are always set (not just the one that changed), so each setting
        starts from a known state whatever ran before.
        """
        self._changed = True
        if sm_clock is None:
            self._nvidia_smi("-rgc")
        else:
            # min = max = the same value, so the clock can't float up or down
            # (it can still drop below it if the power cap or heat forces it).
            self._nvidia_smi("-lgc", f"{sm_clock},{sm_clock}")
        self._nvidia_smi("-pl", f"{power_limit or self.default_limit_w:g}")

    def reset(self):
        failed = []
        for args in (["-rgc"], ["-pl", f"{self.default_limit_w:g}"]):
            try:
                self._nvidia_smi(*args)
            except RuntimeError as e:
                failed.append(str(e))
        # Print after resetting: if the terminal is gone (SSH dropped), printing can fail.
        if failed:
            print("\n!!! Could not restore GPU defaults. Run these by hand:")
            print(f"    sudo nvidia-smi -i {self.bus_id} -rgc")
            print(f"    sudo nvidia-smi -i {self.bus_id} -pl {self.default_limit_w:g}")
            for f in failed:
                print(f"    ({f})")
        else:
            print(f"\nGPU restored to defaults (clocks unlocked, power limit {self.default_limit_w:g} W)")

    def __enter__(self):
        for name in _STOP_SIGNALS:
            sig = getattr(signal, name)
            self._old_handlers[sig] = signal.signal(sig, _raise_exit)
        return self

    def __exit__(self, *exc):
        try:
            if self._changed:
                self.reset()
        finally:
            for sig, handler in self._old_handlers.items():
                signal.signal(sig, handler)
        return False  # don't swallow the error that ended the block, if any
