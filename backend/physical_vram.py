"""Optional physical VRAM bound, not an estimate of reusable Torch storage."""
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
