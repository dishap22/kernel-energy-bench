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
