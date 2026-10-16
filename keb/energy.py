"""Read GPU energy and power through NVML."""

import pynvml


class GpuEnergyMeter:
    def __init__(self, device_index=0):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        self.name = pynvml.nvmlDeviceGetName(self.handle)

    def energy_j(self):
        """Total energy used by the GPU since the driver loaded, in joules.

        NVML reports millijoules. Only the difference between two readings
        is meaningful.
        """
        return pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle) / 1000

    def power_w(self):
        """Current power draw in watts (NVML reports milliwatts)."""
        return pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000

    def power_limit_w(self):
        """The power cap currently enforced, in watts, or None if the GPU doesn't report one.

        Admins can change it (nvidia-smi -pl), so it's recorded with every result.
        """
        try:
            return pynvml.nvmlDeviceGetEnforcedPowerLimit(self.handle) / 1000
        except pynvml.NVMLError:
            return None

    def sm_clock_mhz(self):
        return pynvml.nvmlDeviceGetClockInfo(self.handle, pynvml.NVML_CLOCK_SM)

    def mem_clock_mhz(self):
        return pynvml.nvmlDeviceGetClockInfo(self.handle, pynvml.NVML_CLOCK_MEM)

    def temp_c(self):
        return pynvml.nvmlDeviceGetTemperature(self.handle, pynvml.NVML_TEMPERATURE_GPU)

    def clock_event_reasons(self):
        """Bitmask of reasons the GPU is currently holding its clocks down
        (power cap, thermal slowdown, ...). See keb/sampler.py for the bits we use."""
        return pynvml.nvmlDeviceGetCurrentClocksEventReasons(self.handle)
