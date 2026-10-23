"""read gpu energy, power, clocks and settings through NVML."""

import os

import pynvml


class GpuEnergyMeter:
    def __init__(self, device_index=0):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        self.name = pynvml.nvmlDeviceGetName(self.handle)

    def energy_j(self):
        """energy used since the driver loaded. only the difference between two readings means anything."""
        return pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle) / 1000  # NVML gives mJ

    def power_w(self):
        return pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000  # NVML gives mW

    def power_limit_w(self):
        """the power cap in force, or None if the gpu doesn't report one."""
        try:
            return pynvml.nvmlDeviceGetEnforcedPowerLimit(self.handle) / 1000
        except pynvml.NVMLError:
            return None

    def default_power_limit_w(self):
        return pynvml.nvmlDeviceGetPowerManagementDefaultLimit(self.handle) / 1000

    def power_limit_range_w(self):
        """(min, max) power limit nvidia-smi -pl accepts."""
        lo, hi = pynvml.nvmlDeviceGetPowerManagementLimitConstraints(self.handle)
        return lo / 1000, hi / 1000

    def sm_clock_range_mhz(self):
        """(min, max) sm clock the gpu supports, or None if it won't say (some laptops)."""
        try:
            mem = pynvml.nvmlDeviceGetSupportedMemoryClocks(self.handle)
            sm = pynvml.nvmlDeviceGetSupportedGraphicsClocks(self.handle, max(mem))
        except pynvml.NVMLError:
            return None
        return min(sm), max(sm)

    def driver_version(self):
        v = pynvml.nvmlSystemGetDriverVersion()
        return v.decode() if isinstance(v, bytes) else v

    def pci_bus_id(self):
        """e.g. '00000000:B1:00.0'. nvidia-smi -i takes this, so settings go to exactly this gpu."""
        bus_id = pynvml.nvmlDeviceGetPciInfo(self.handle).busId
        return bus_id.decode() if isinstance(bus_id, bytes) else bus_id

    def other_processes(self):
        """pids of other processes using this gpu, or None if NVML won't say.

        the energy counter covers the whole board, so anyone else's job on the gpu
        (a teammate's run, ncu) gets added to our numbers.
        """
        try:
            procs = pynvml.nvmlDeviceGetComputeRunningProcesses(self.handle)
        except pynvml.NVMLError:
            return None
        return sorted(p.pid for p in procs if p.pid != os.getpid())

    def check_matches_torch(self, torch_device=0):
        """raise if NVML's gpu and pytorch's cuda:<torch_device> are different cards.

        they number gpus differently (NVML by pci slot, cuda fastest first), so on a
        multi-gpu machine we could be reading energy from a gpu that isn't running the kernels.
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
        """bitmask of why the gpu is holding its clocks down (power cap, heat, ...)."""
        return pynvml.nvmlDeviceGetCurrentClocksEventReasons(self.handle)
