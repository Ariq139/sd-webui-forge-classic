import contextlib

import torch

from backend import memory_management

cpu: torch.device = torch.device("cpu")
fp8: bool = False
device: torch.device = memory_management.get_torch_device()
device_gfpgan = device_esrgan = device_codeformer = device
dtype_vae: torch.dtype = memory_management.vae_dtype()
dtype_unet: torch.dtype = memory_management.unet_dtype()
dtype_inference: torch.dtype = memory_management.inference_cast(dtype_unet, device)
dtype: torch.dtype = torch.float32 if dtype_unet is torch.float32 else torch.float16
unet_needs_upcast: bool = False


def has_xpu() -> bool:
    return memory_management.is_device_xpu(device)


def has_mps() -> bool:
    return memory_management.is_device_mps(device)


def get_cuda_device_id() -> int:
    return device.index


def get_cuda_device_string() -> str:
    return str(device)


def get_optimal_device_name() -> str:
    return device.type


def get_optimal_device() -> torch.device:
    return device


def get_device_for(*args, **kwargs) -> torch.device:
    return device


def torch_gc(force=True):
    memory_management.soft_empty_cache(force=force)


_NATIVE_TORCH_GC = torch_gc


def can_reuse_job_allocator():
    """Conservative admission for skipping a duplicate UI-job allocator trim."""
    if torch_gc is not _NATIVE_TORCH_GC or not torch.cuda.is_initialized():
        return False
    from backend.single_gpu_fastpaths import single_gpu_flag
    from modules.generation.batch.batch_resources import keep_idle_allocator

    if (not single_gpu_flag("memory_safeguards") or device.type != "cuda"
            or torch.version.hip is not None or memory_management.DISABLE_SMART_MEMORY
            or memory_management.signal_empty_cache):
        return False
    try:
        if torch.cuda.device_count() != 1 or memory_management.host_pressure_level(force=True):
            return False
        free, _ = torch.cuda.mem_get_info(device)
        stats = torch.cuda.memory_stats(device)
        cached = stats["reserved_bytes.all.current"] - stats["active_bytes.all.current"]
        return cached >= 0 and keep_idle_allocator(free, memory_management.minimum_inference_memory(), cached)
    except (RuntimeError, OSError, KeyError, ValueError):
        return False


def autocast(*args, **kwargs):
    return contextlib.nullcontext()


def without_autocast(*args, **kwargs):
    return contextlib.nullcontext()


class NansException(Exception):
    pass


def test_for_nans(x: torch.Tensor, *args, **kwargs):
    if torch.isnan(x).any():
        memory_management.logger.warning("Encountered NaN in Latent" + ("; Try --disable-sage" if memory_management.sage_enabled() else ""))
        x.nan_to_num_(nan=0.0, posinf=1.0, neginf=0.0)
        # raise NansException
