"""Physical VRAM bounds and shared live allocator accounting."""
from dataclasses import dataclass


class PhysicalVRAMProbe:
    def __init__(self, nvml):
        self.nvml = nvml
        self.handles = {}

    def clamp(self, cuda_free, uuid):
        if uuid is None:
            return cuda_free
        try:
            uuid = str(uuid)
            if not uuid.startswith(("GPU-", "MIG-")):
                uuid = "GPU-" + uuid
            handle = self.handles.get(uuid)
            if handle is None:
                handle = self.nvml.nvmlDeviceGetHandleByUUID(uuid)
                self.handles[uuid] = handle
            physical = int(self.nvml.nvmlDeviceGetMemoryInfo(handle).free)
            if physical >= 0:
                return min(cuda_free, physical)
        except Exception:
            # Optional telemetry can fail under WDDM or driver/device changes.
            self.handles.clear()
        return cuda_free


_PROBE = None


def cuda_free_bytes(device):
    """Keep existing driver headroom checks; NVML may only tighten them.

    No initialization, extra dependency or allocator mutation. Forge's
    existing --pynvml initialization owns the NVML lifetime.
    """
    import torch
    free = torch.cuda.mem_get_info(device)[0]
    return clamp_physical_free(free, device)


def clamp_physical_free(free, device):
    import sys
    import torch
    # Telemetry is optional and must not import or initialize the model
    # manager when the caller is a standalone graph or transfer test.
    mm = sys.modules.get("backend.memory_management")
    if not getattr(mm, "PYNVML_IS_AVAILABLE", False):
        return free
    global _PROBE
    if _PROBE is None or _PROBE.nvml is not mm.pynvml:
        _PROBE = PhysicalVRAMProbe(mm.pynvml)
    try:
        uuid = getattr(torch.cuda.get_device_properties(device), "uuid", None)
    except (RuntimeError, AttributeError):
        return free
    return _PROBE.clamp(free, uuid)


@dataclass(frozen=True)
class CudaMemorySample:
    driver_free: int
    total: int
    physical_free: int
    allocated: int
    reserved: int
    active: int
    peak: int

    @property
    def reusable(self):
        return max(0, self.reserved - self.active)

    @property
    def available(self):
        # Reclaimable foreign allocations are not free workspace.
        return min(self.total, self.physical_free + self.reusable)


def sample_cuda_memory(device):
    """One live snapshot; never initialize Torch at module import time."""
    import torch
    free, total = torch.cuda.mem_get_info(device)
    stats = torch.cuda.memory_stats(device)
    allocated = int(stats["allocated_bytes.all.current"])
    return CudaMemorySample(int(free), int(total),
                            max(0, int(clamp_physical_free(free, device))),
                            allocated, int(stats["reserved_bytes.all.current"]),
                            int(stats["active_bytes.all.current"]),
                            int(stats.get("allocated_bytes.all.peak", allocated)))
