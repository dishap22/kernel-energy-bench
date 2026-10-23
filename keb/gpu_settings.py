"""lock the sm clock and set the power limit for a sweep, and always put them back.

changing these needs root, so every change goes through `sudo -n nvidia-smi`
(-n makes sudo fail straight away instead of waiting for a password). use it as
a with-block:

    with GpuSettings(meter) as gpu:
        gpu.apply(sm_clock=1500, power_limit=250)
        ...measure...

leaving the block for any reason (finished, an error, ctrl+c, being killed with
SIGTERM / SIGHUP) unlocks the clock and restores the default power limit. a gpu
left locked would quietly change every later measurement, by anyone.
"""

import signal
import subprocess

# signals that normally kill the process without running cleanup: SIGTERM (kill, job
# schedulers) and SIGHUP (ssh dropped outside tmux). windows has no SIGHUP
_STOP_SIGNALS = [s for s in ("SIGTERM", "SIGHUP") if hasattr(signal, s)]


def _raise_exit(signum, frame):
    # turn the signal into a normal exception so with-blocks and finally: still run
    raise SystemExit(128 + signum)


def describe(sm_clock, power_limit):
    clock = f"SM clock locked at {sm_clock} MHz" if sm_clock else "SM clock unlocked"
    limit = f"power limit {power_limit:g} W" if power_limit else "default power limit"
    return f"{clock}, {limit}"


class GpuSettings:
    def __init__(self, meter):
        self.meter = meter
        self.bus_id = meter.pci_bus_id()  # so nvidia-smi changes the gpu we're measuring
        self.default_limit_w = meter.default_power_limit_w()
        self._changed = False
        self._old_handlers = {}

    def _nvidia_smi(self, *args):
        cmd = ["sudo", "-n", "nvidia-smi", "-i", self.bus_id, *args]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"`{' '.join(cmd)}` failed: {(r.stderr or r.stdout).strip()}")

    def check(self, sm_clocks, power_limits):
        """refuse values the gpu won't accept, before any time is spent measuring."""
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
        """set both knobs (None = default). both are always set so we start from a known state."""
        self._changed = True
        if sm_clock is None:
            self._nvidia_smi("-rgc")
        else:
            # min = max so the clock can't float (the cap or heat can still pull it lower)
            self._nvidia_smi("-lgc", f"{sm_clock},{sm_clock}")
        self._nvidia_smi("-pl", f"{power_limit or self.default_limit_w:g}")

    def reset(self):
        failed = []
        for args in (["-rgc"], ["-pl", f"{self.default_limit_w:g}"]):
            try:
                self._nvidia_smi(*args)
            except RuntimeError as e:
                failed.append(str(e))
        # print after resetting, since printing can fail if the terminal is gone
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
        return False  # don't swallow the error that ended the block
