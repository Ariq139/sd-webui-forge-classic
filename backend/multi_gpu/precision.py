"""Common compute precision and memory-feasible replica admission."""
import torch

from backend.multi_gpu.selection import checkpoint_subset


def replica_memory_requirement(state_dict, reserve_bytes):
    """Estimate one replica's checkpoint storage plus a caller-provided reserve."""
    return sum(t.numel() * t.element_size() for t in state_dict.values() if isinstance(t, torch.Tensor)) + reserve_bytes


def replica_fits_memory(state_dict, free_bytes, reserve_bytes):
    return free_bytes >= replica_memory_requirement(state_dict, reserve_bytes)


def automatic_multi_gpu_mode(state_dict, gpu_free_bytes, host_free_bytes, reserve_bytes, *, replicas_supported, sharding_supported):
    size = replica_memory_requirement(state_dict, 0)
    free = tuple(gpu_free_bytes)
    if size <= 0 or len(free) < 2 or reserve_bytes < 0 or host_free_bytes < 0:
        return "single"
    if replicas_supported and checkpoint_subset(range(len(free)), free, size, host_free_bytes, reserve_bytes):
        return "replicas"
    return "sharding" if sharding_supported else "single"


def device_supports_dtype(device, dtype):
    """Use real BF16 capability, not emulation or the primary's capability."""
    if dtype == torch.float32:
        return True
    try:
        if dtype == torch.bfloat16:
            with torch.cuda.device(device):
                return bool(torch.cuda.is_bf16_supported(including_emulation=False))
        if dtype == torch.float16:
            return torch.cuda.get_device_capability(device) >= (5, 3)
    except (RuntimeError, TypeError, AttributeError, ValueError, AssertionError) as error:
        from backend.memory.recovery.memory_errors import fatal_cuda_error
        if fatal_cuda_error(error):
            raise
        return False
    return False


def compatible_devices(devices, dtype):
    devices = tuple(devices)
    if not devices or not device_supports_dtype(devices[0], dtype):
        return ()
    return (devices[0], *(d for d in devices[1:] if device_supports_dtype(d, dtype)))


def common_compute_dtype(preferred, supported_dtypes, devices, *, strict=False):
    """Return a common native dtype; never silently change an explicit request."""
    devices = tuple(devices)
    if not devices:
        return None
    order = (preferred,) if strict or preferred == torch.float32 else (
        preferred, torch.bfloat16, torch.float16, torch.float32)
    for dtype in dict.fromkeys(order):
        if dtype not in supported_dtypes and dtype != torch.float32:
            continue
        if all(device_supports_dtype(device, dtype) for device in devices):
            return dtype
    return None


def sharded_compute_dtype(primary_dtype, supported_dtypes, devices=()):
    # Historical callers without a device group keep the old conservative rule.
    if not devices:
        return torch.float32 if primary_dtype == torch.float32 or torch.float16 not in supported_dtypes else torch.float16
    return common_compute_dtype(primary_dtype, supported_dtypes, devices)


def replica_compute_dtype(primary_dtype, supported_dtypes, devices):
    return common_compute_dtype(primary_dtype, supported_dtypes, devices)
