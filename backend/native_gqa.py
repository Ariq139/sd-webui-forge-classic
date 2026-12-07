"""Compact GQA only when native Flash SDPA is explicitly eligible."""
import torch

_SAFE_OPTIONS = frozenset({"cond_or_uncond", "sigmas", "cond_mark", "cond_indices", "uncond_indices",
                           "sampling_sigmas", "total_blocks", "block_type", "block_index"})


def compatible_gqa(q, k, v, mask, options):
    return (mask is None and isinstance(options, dict) and options.keys() <= _SAFE_OPTIONS
            and all(type(t) is torch.Tensor and t.ndim == 4 for t in (q, k, v))
            and q.dtype == k.dtype == v.dtype and q.dtype in (torch.float16, torch.bfloat16)
            and q.device == k.device == v.device
            and k.shape == v.shape and q.shape[0] == k.shape[0]
            and q.shape[2:] == k.shape[2:] and 0 < k.shape[1] < q.shape[1]
            and q.shape[1] % k.shape[1] == 0
            and all(t.stride(-1) == 1 for t in (q, k, v)))


def try_flash_gqa(q, k, v, mask, options):
    if (not compatible_gqa(q, k, v, mask, options) or not q.is_cuda
            or torch.is_grad_enabled() or torch.is_autocast_enabled(q.device.type)):
        return None
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        params = torch.backends.cuda.SDPAParams(q, k, v, None, 0.0, False, True)
        if (not torch.backends.cuda.flash_sdp_enabled()
                or not torch.backends.cuda.can_use_flash_attention(params)):
            return None
    except (AttributeError, ImportError, TypeError):
        return None
    # Explicit opt-in. Do not accidentally dispatch a math kernel which
    # materializes the very KV expansion this path is intended to avoid.
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=0.0,
                                                               is_causal=False, enable_gqa=True)
    return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)


def grouped_attention(q, k, v):
    """Bound explicit KV replication to one group when Flash is unavailable.

    Each group uses the existing SDPA kernel selection. The expanded KV
    views are read-only; even a backend that materializes them only needs
    one KV group at a time. No full expanded K/V tensor is constructed.
    """
    b, heads, length, width = q.shape
    groups = k.shape[1]
    repeat = heads // groups
    out = torch.empty((b, length, heads, width), device=q.device, dtype=q.dtype)
    for index in range(groups):
        first = index * repeat
        last = first + repeat
        query = q[:, first:last]
        keys = k[:, index:index+1].expand(-1, repeat, -1, -1)
        values = v[:, index:index+1].expand(-1, repeat, -1, -1)
        part = torch.nn.functional.scaled_dot_product_attention(query, keys, values, dropout_p=0.0)
        out[:, :, first:last].copy_(part.transpose(1, 2))
        del part
    return out.reshape(b, length, heads * width)


def try_compact_gqa(q, k, v, mask, options, *, flash=True):
    if flash:
        out = try_flash_gqa(q, k, v, mask, options)
        if out is not None:
            return out
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (not single_gpu_flag("memory_safeguards") or not q.is_cuda
            or not compatible_gqa(q, k, v, mask, options)
            or torch.is_grad_enabled() or torch.is_autocast_enabled(q.device.type)
            or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()):
        return None
    # Try another truly native grouped kernel before considering a slower
    # bounded fallback. Never silently admit the expanding math backend.
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        params = torch.backends.cuda.SDPAParams(q, k, v, None, 0.0, False, True)
        efficient = (torch.backends.cuda.mem_efficient_sdp_enabled()
                     and torch.backends.cuda.can_use_efficient_attention(params))
    except (AttributeError, ImportError, TypeError):
        efficient = False
    if efficient:
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=0.0,
                                                                   enable_gqa=True)
        return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)
    from backend import memory_management
    extra = (q.shape[1] // k.shape[1] - 1) * (k.numel() + v.numel()) * k.element_size()
    if extra >= 32 * 1024**2 and memory_management.get_free_memory(q.device) < extra + 512 * 1024**2:
        return grouped_attention(q, k, v)
    return None
