"""Explicit CUDA compiler-target and index-geometry checks for native kernels."""
from functools import lru_cache

INT32_MAX = 2**31 - 1
CUDA_GRID_Y_MAX = 65535


def cuda_target_matches(capability, target):
    if (not isinstance(capability, tuple) or len(capability) != 2
            or any(type(v) is not int or v < 0 for v in capability)
            or capability < (8, 0)):
        return False
    return (getattr(target, "backend", None) == "cuda"
            and getattr(target, "arch", None) == capability[0] * 10 + capability[1]
            and getattr(target, "warp_size", None) == 32)


@lru_cache(maxsize=32)
def triton_cuda_supported(device):
    import torch
    if device.type != "cuda" or not torch.version.cuda or torch.version.hip:
        return False
    try:
        import triton
        with torch.cuda.device(device):
            cap = tuple(torch.cuda.get_device_capability(device))
            target = triton.runtime.driver.active.get_current_target()
        return cuda_target_matches(cap, target)
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
        from backend.memory.recovery.memory_errors import fatal_cuda_error
        if fatal_cuda_error(error):
            raise
        return False


def gemm_index_geometry(m, n, k, *, bm=32, bn=32, int8=False, masked_n=False):
    """Bound the actual signed INT32 address arithmetic and CUDA grid.

    INT8 dot products additionally have a worst-case signed accumulation
    of 128*128 per term. Masked lanes still form integer addresses.
    """
    if min(m, n, k, bm, bn) <= 0:
        return False
    grid_m, grid_n = (m + bm - 1) // bm, (n + bn - 1) // bn
    if not masked_n and n % bn:
        return False
    padded_m, padded_n = grid_m * bm, grid_n * bn
    if (grid_m > INT32_MAX or grid_n > CUDA_GRID_Y_MAX
            or max(padded_m*k, padded_n*k, padded_m*n + padded_n-n) > INT32_MAX):
        return False
    return not int8 or k <= INT32_MAX // (128 * 128)
