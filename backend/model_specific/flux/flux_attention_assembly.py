"""Optional one-launch text/image QKV assembly for native FLUX double blocks."""
import torch

MAX_ASSEMBLY_BYTES = 128 * 1024**2
_SAFE_OPTIONS = frozenset({"cond_or_uncond", "sigmas", "cond_mark", "cond_indices",
                           "uncond_indices", "sampling_sigmas", "total_blocks", "block_type", "block_index"})


def assembly_geometry(text, image):
    if len(text) != 3 or len(image) != 3:
        return None
    tensors = (*text, *image)
    if any(type(t) is not torch.Tensor or t.ndim != 4 or not t.numel() for t in tensors):
        return None
    a, b = text[0], image[0]
    if (a.dtype not in (torch.float16, torch.bfloat16)
            or any(t.device != a.device or t.dtype != a.dtype or t.requires_grad for t in tensors)
            or any(t.shape != a.shape for t in text) or any(t.shape != b.shape for t in image)
            or a.shape[:2] != b.shape[:2] or a.shape[-1] != b.shape[-1]):
        return None
    # The copy kernel uses 32-bit indexing relative to each view's data pointer.
    if any(any(s < 0 for s in t.stride()) or sum((n - 1) * s for n, s in zip(t.shape, t.stride())) >= 2**31
           for t in tensors):
        return None
    size = 3 * (a.numel() + b.numel()) * a.element_size()
    if size > MAX_ASSEMBLY_BYTES:
        return None
    return (*a.shape[:2], a.shape[2], b.shape[2], a.shape[-1], size)


def try_flux_attention_assembly(module, text, image, options):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (not single_gpu_flag("fused_flux_attention_assembly") or torch.is_grad_enabled()
            or torch.compiler.is_compiling() or type(options) is not dict or options.keys() - _SAFE_OPTIONS):
        return None
    geometry = assembly_geometry(text, image)
    if geometry is None:
        return None
    x = text[0]
    if (not x.is_cuda or torch.is_autocast_enabled(x.device.type)
            or torch.cuda.get_device_capability(x.device) < (8, 0)
            or torch.cuda.mem_get_info(x.device)[0] < 384 * 1024**2 + geometry[-1]):
        return None
    from backend.sampling.invariant_cache import cache_dependencies_safe
    if not cache_dependencies_safe(module):
        return None
    try:
        from backend.model_specific.flux.flux_attention_assembly_kernel import launch
    except ImportError:
        return None
    from backend.performance import record_region
    with record_region("forge::flux_qkv_assembly"):
        return launch(text, image, geometry[:-1])
