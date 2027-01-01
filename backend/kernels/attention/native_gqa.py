"""Compact GQA only when native Flash SDPA is explicitly eligible."""
import torch

from backend.execution.stages.stage_architectures import STAGE_SAFE_OPTIONS as _SAFE_OPTIONS
from backend.kernels.device_capability import cuda_inference_context


def native_gqa_backend(q, k, v, mask, *, dropout_p=0.0, is_causal=False,
                       flash=True, cudnn=True, efficient=True):
    """Select only a kernel that admits the actual compact Q/K/V layout.

    Shared by ordinary SDPA (including text encoders) and the audited native
    denoiser shortcuts. No math-backend trial or device synchronization.
    """
    if not q.is_cuda or q.device != k.device or q.device != v.device:
        return None
    try:
        from torch.nn.attention import SDPBackend
        cuda = torch.backends.cuda
        with torch.cuda.device(q.device):
            params = cuda.SDPAParams(q, k, v, mask, dropout_p, is_causal, True)
            for requested, name, flag, probe in (
                (flash, "FLASH_ATTENTION", "flash_sdp_enabled", "can_use_flash_attention"),
                (cudnn, "CUDNN_ATTENTION", "cudnn_sdp_enabled", "can_use_cudnn_attention"),
                (efficient, "EFFICIENT_ATTENTION", "mem_efficient_sdp_enabled", "can_use_efficient_attention"),
            ):
                if not requested:
                    continue
                backend = getattr(SDPBackend, name, None)
                enabled = getattr(cuda, flag, None)
                supports = getattr(cuda, probe, None)
                if backend is not None and enabled is not None and supports is not None and enabled() and supports(params):
                    return backend
    except (AttributeError, ImportError, TypeError):
        return None
    return None


def _run_native_gqa(q, k, v, backend):
    from torch.nn.attention import sdpa_kernel
    with torch.cuda.device(q.device), sdpa_kernel(backend):
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=False, enable_gqa=True)
    return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)


def compatible_gqa(q, k, v, mask, options, *, rectangular=False):
    return (mask is None and isinstance(options, dict) and options.keys() <= _SAFE_OPTIONS
            and all(type(t) is torch.Tensor and t.ndim == 4 for t in (q, k, v))
            and q.dtype == k.dtype == v.dtype and q.dtype in (torch.float16, torch.bfloat16)
            and q.device == k.device == v.device
            and k.shape == v.shape and q.shape[0] == k.shape[0]
            and q.shape[-1] == k.shape[-1] and (rectangular or q.shape[2] == k.shape[2])
            and 0 < k.shape[1] < q.shape[1]
            and q.shape[1] % k.shape[1] == 0
            and all(t.stride(-1) == 1 for t in (q, k, v)))


def ck_gqa_eligible(attention_fn, q, k, v, mask, options, *, rectangular=False):
    """Keep K/V compact for the *selected* native Comfy-Kitchen INT8 kernel.

    Pinned CK releases support grouped/rectangular Q/K and V directly.
    Do not bypass extension overrides, patched/custom modules, or other
    backends; preserve mask broadcasting and never select INT8 implicitly.
    """
    from backend import attention as attention_backend
    ck_attention = getattr(attention_backend, "attention_comfy_kitchen_int8", None)
    if ck_attention is None or attention_fn is not ck_attention:
        return False
    from backend.quantization.layouts.kitchen_compat import installed_release, AUDITED_RELEASES
    if installed_release() not in AUDITED_RELEASES:
        return False
    if (not q.is_cuda or q.shape[-1] > 256 or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or torch.is_autocast_enabled(q.device.type)
            or not compatible_gqa(q, k, v, None, options, rectangular=rectangular)):
        return False
    if mask is None:
        return True
    # CK's pinned native attention supports broadcastable bool/additive masks
    # for grouped Q/K heads. Preserve mask semantics without expanding K/V.
    from backend.kernels.attention.ck_attention_policy import ck_int8_layout_supported
    return (type(mask) is torch.Tensor and
            ck_int8_layout_supported(q, k, v, q.shape[1], mask, True, True))


def try_flash_gqa(q, k, v, mask, options, *, rectangular=False):
    if (not compatible_gqa(q, k, v, mask, options, rectangular=rectangular) or not q.is_cuda
            or torch.is_grad_enabled() or torch.is_autocast_enabled(q.device.type)):
        return None
    backend = native_gqa_backend(q, k, v, mask, cudnn=False, efficient=False)
    return _run_native_gqa(q, k, v, backend) if backend is not None else None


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
        keys = k[:, index:index + 1].expand(-1, repeat, -1, -1)
        values = v[:, index:index + 1].expand(-1, repeat, -1, -1)
        part = torch.nn.functional.scaled_dot_product_attention(query, keys, values, dropout_p=0.0)
        out[:, :, first:last].copy_(part.transpose(1, 2))
        del part
    return out.reshape(b, length, heads * width)


def try_compact_gqa(q, k, v, mask, options, *, flash=True, rectangular=False):
    if flash:
        out = try_flash_gqa(q, k, v, mask, options, rectangular=rectangular)
        if out is not None:
            return out
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (not single_gpu_flag("memory_safeguards") or not q.is_cuda
            or not compatible_gqa(q, k, v, mask, options, rectangular=rectangular)
            or not cuda_inference_context(q.device)):
        return None
    # Retain compact K/V whenever another admitted native backend is usable.
    # Never select the expanding math backend as an optional shortcut.
    backend = native_gqa_backend(q, k, v, mask, flash=False)
    if backend is not None:
        return _run_native_gqa(q, k, v, backend)
    from backend.execution.workspace.batch_runtime import batch_guard_active
    # The native Flash/efficient kernels above remain eligible. Avoid
    # serial head-group execution for the constrained batched Krea path.
    if batch_guard_active():
        return None
    from backend import memory_management
    extra = (q.shape[1] // k.shape[1] - 1) * (k.numel() + v.numel()) * k.element_size()
    if extra >= 32 * 1024**2 and memory_management.get_free_memory(q.device) < extra + 512 * 1024**2:
        return grouped_attention(q, k, v)
    return None


def try_model_gqa(attention_fn, q, k, v, mask, options, *, flash, rectangular=False, ck_region):
    """One compact-GQA route for native model adapters; honor their backend."""
    from backend import attention as attention_backend
    from backend.single_gpu_fastpaths import single_gpu_flag
    if attention_fn is attention_backend.attention_pytorch:
        if flash or single_gpu_flag("memory_safeguards"):
            return try_compact_gqa(q, k, v, mask, options, flash=flash, rectangular=rectangular)
    elif ck_gqa_eligible(attention_fn, q, k, v, mask, options, rectangular=rectangular):
        from backend.performance import record_region
        with record_region(ck_region):
            return attention_fn(q, k, v, q.shape[1], mask=mask, skip_reshape=True,
                                transformer_options=options, enable_gqa=True)
    return None


def grouped_masked_attention(q, k, v, mask, *, scale=None):
    """Use one KV head group at a time, including head-specific masks."""
    b, heads, length, _ = q.shape
    groups = k.shape[1]
    repeat = heads // groups
    out = torch.empty((b, heads, length, v.shape[-1]), device=q.device, dtype=q.dtype)
    for index in range(groups):
        first, last = index * repeat, (index + 1) * repeat
        local_mask = mask
        if mask.ndim >= 3 and mask.shape[-3] == heads:
            local_mask = mask[..., first:last, :, :]
        keys = k[:, index:index + 1].expand(-1, repeat, -1, -1)
        values = v[:, index:index + 1].expand(-1, repeat, -1, -1)
        out[:, first:last].copy_(torch.nn.functional.scaled_dot_product_attention(
            q[:, first:last], keys, values, attn_mask=local_mask, dropout_p=0.0, scale=scale))
    return out


def try_masked_gqa(q, k, v, mask, args, kwargs):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend import memory_management
    if (not single_gpu_flag("remaining_experiments") or args
            or not kwargs.keys() <= {"attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa"}
            or kwargs.get("dropout_p", 0.0) != 0.0 or kwargs.get("is_causal", False)
            or not kwargs.get("enable_gqa", False)
            or not all(type(t) is torch.Tensor and t.ndim == 4 for t in (q, k, v))
            or not q.is_cuda or not q.dtype == k.dtype == v.dtype
            or not q.device == k.device == v.device or k.shape != v.shape
            or q.shape[0] != k.shape[0] or q.shape[-1] != k.shape[-1]
            or not 0 < k.shape[1] < q.shape[1] or q.shape[1] % k.shape[1]
            or type(mask) is not torch.Tensor or mask.ndim not in (2, 3, 4)
            or mask.device != q.device or mask.dtype not in (torch.bool, q.dtype, torch.float32)
            or mask.ndim >= 3 and mask.shape[-3] not in (1, q.shape[1])
            or mask.ndim == 4 and mask.shape[0] not in (1, q.shape[0])
            or mask.shape[-2] not in (1, q.shape[-2]) or mask.shape[-1] not in (1, k.shape[-2])
            or not cuda_inference_context(q.device)):
        return None
    extra = (q.shape[1] // k.shape[1] - 1) * (k.numel() + v.numel()) * k.element_size()
    if extra < 16 * 1024**2 or memory_management.get_free_memory(q.device) >= extra + 512 * 1024**2:
        return None
    return grouped_masked_attention(q, k, v, mask, scale=kwargs.get("scale"))
