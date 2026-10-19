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

    def default_power_limit_w(self):
        """The power limit the GPU ships with, which is what 'reset' means."""
        return pynvml.nvmlDeviceGetPowerManagementDefaultLimit(self.handle) / 1000

    def power_limit_range_w(self):
        """(min, max) power limit that nvidia-smi -pl accepts, in watts."""
        lo, hi = pynvml.nvmlDeviceGetPowerManagementLimitConstraints(self.handle)
        return lo / 1000, hi / 1000

    def sm_clock_range_mhz(self):
        """(min, max) SM clock the GPU supports, or None if it won't say (e.g. some laptops)."""
        try:
            mem = pynvml.nvmlDeviceGetSupportedMemoryClocks(self.handle)
            sm = pynvml.nvmlDeviceGetSupportedGraphicsClocks(self.handle, max(mem))
        except pynvml.NVMLError:
            return None
        return min(sm), max(sm)

    def pci_bus_id(self):
        """e.g. '00000000:B1:00.0'. nvidia-smi -i accepts this, so settings go to exactly this GPU."""
        bus_id = pynvml.nvmlDeviceGetPciInfo(self.handle).busId
        return bus_id.decode() if isinstance(bus_id, bytes) else bus_id

    def check_matches_torch(self, torch_device=0):
        """Raise if NVML's GPU and PyTorch's cuda:<torch_device> are different cards.

        They number GPUs independently (NVML by PCI slot, CUDA fastest-first by
        default), so on a multi-GPU machine the energy counter could be reading a
        different GPU from the one running the kernels.
        """
        import torch

        props = torch.cuda.get_device_properties(torch_device)
        pci = pynvml.nvmlDeviceGetPciInfo(self.handle)
        if (props.pci_domain_id, props.pci_bus_id, props.pci_device_id) != (pci.domain, pci.bus, pci.device):
            raise RuntimeError(
                f"NVML GPU {self.pci_bus_id()} is not PyTorch's cuda:{torch_device}; "
                "set CUDA_DEVICE_ORDER=PCI_BUS_ID so both number GPUs the same way"
            )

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
