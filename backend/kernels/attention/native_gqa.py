"""Shared attention admission: compact GQA, CK geometry and safe SDPA scopes."""
from contextlib import contextmanager
from threading import RLock

import torch

from backend.stage_architectures import STAGE_SAFE_OPTIONS as _SAFE_OPTIONS
from backend.device_capability import cuda_inference_context

_SDPA_LOCK = RLock()


def scoped_sdpa_allowed():
    """Never change process-wide SDPA flags from independent GPU workers."""
    from backend.args import args
    from backend.performance_profile import current_component, distributed_execution
    scope = current_component()
    return (not torch.compiler.is_compiling() and not distributed_execution(args)
            and (scope is None or scope[2] == "single"))


@contextmanager
def sdpa_dispatch_scope(backends=None, *, set_priority=False):
    # Single-device Forge dispatchers share the lock; distributed callers
    # do not take a process-global override or serialize GPU submissions.
    if not scoped_sdpa_allowed():
        yield
        return
    with _SDPA_LOCK:
        if backends is None:
            yield
        else:
            from torch.nn.attention import sdpa_kernel
            if set_priority:
                with sdpa_kernel(backends, set_priority=True):
                    yield
            else:
                with sdpa_kernel(backends):
                    yield


def native_gqa_backend(q, k, v, mask, *, dropout_p=0.0, is_causal=False,
                       flash=True, cudnn=False, efficient=True, enable_gqa=True):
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
            params = cuda.SDPAParams(q, k, v, mask, dropout_p, is_causal, enable_gqa)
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
    try:
        with torch.cuda.device(q.device), sdpa_dispatch_scope(backend):
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, dropout_p=0.0, is_causal=False, enable_gqa=True)
    except RuntimeError as error:
        from backend.memory_errors import memory_error_kind
        message = str(error).lower()
        # A capability probe may still be declined by the actual dispatcher.
        # Never reinterpret an allocator, context, or arbitrary kernel error.
        if memory_error_kind(error) is not None or not any(marker in message for marker in (
                "no available kernel", "no viable backend", "no suitable kernel")):
            raise
        return None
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
    from backend.kitchen_compat import installed_release, AUDITED_RELEASES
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
    return (type(mask) is torch.Tensor and
            ck_int8_layout_supported(q, k, v, q.shape[1], mask, True, True))


def try_flash_gqa(q, k, v, mask, options, *, rectangular=False):
    if (not compatible_gqa(q, k, v, mask, options, rectangular=rectangular) or not q.is_cuda
            or torch.is_grad_enabled() or torch.is_autocast_enabled(q.device.type)
            or not scoped_sdpa_allowed()):
        return None
    with sdpa_dispatch_scope():
        backend = native_gqa_backend(q, k, v, mask, efficient=False)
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
        with sdpa_dispatch_scope():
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
    # Retain the established efficient route, without introducing a forced
    # cuDNN GQA workspace or changing backend flags from parallel workers.
    if scoped_sdpa_allowed():
        with sdpa_dispatch_scope():
            backend = native_gqa_backend(q, k, v, mask, flash=False)
            if backend is not None:
                out = _run_native_gqa(q, k, v, backend)
                if out is not None:
                    return out
    from backend.batch_runtime import batch_guard_active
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
        with sdpa_dispatch_scope():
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


# Comfy-Kitchen attention geometry

_FLOAT_DTYPES = frozenset((torch.float16, torch.bfloat16, torch.float32))
_MASK_DTYPES = _FLOAT_DTYPES | frozenset((torch.bool,))


def ck_int8_layout_supported(q, k, v, heads, mask, skip_reshape, enable_gqa=False):
    if (not isinstance(heads, int) or heads <= 0
            or not all(isinstance(t, torch.Tensor) or hasattr(t, "is_cuda") for t in (q, k, v))
            or not q.is_cuda or q.device != k.device or q.device != v.device
            or q.dtype not in _FLOAT_DTYPES or q.dtype != k.dtype or q.dtype != v.dtype):
        return False

    if skip_reshape:
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            return False
        batch, query_heads, query_length, head_dim = q.shape
        if (query_heads != heads or k.shape[0] != batch
                or k.shape[-1] != head_dim or k.shape != v.shape):
            return False
        key_heads, key_length = k.shape[1], k.shape[2]
        if any(t.stride(-1) != 1 for t in (q, k, v)):
            return False
    else:
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            return False
        batch, query_length, q_width = q.shape
        if q_width <= 0 or q_width % heads:
            return False
        query_heads, head_dim = heads, q_width // heads
        if k.shape[0] != batch or k.shape != v.shape or k.shape[-1] % head_dim:
            return False
        key_heads, key_length = k.shape[-1] // head_dim, k.shape[1]

    if (batch <= 0 or query_length <= 0 or key_length <= 0
            or head_dim <= 0 or head_dim > 256 or key_heads <= 0
            or query_heads % key_heads or (key_heads != query_heads and not enable_gqa)):
        return False

    if mask is not None:
        if (mask.device != q.device or mask.dtype not in _MASK_DTYPES
                or mask.ndim not in (2, 3, 4)):
            return False
        # Match _comfy_kitchen_int8_inputs, not a different mask convention.
        dims = tuple(mask.shape)
        if mask.ndim == 2:
            dims = (1, 1, *dims)
        elif mask.ndim == 3:
            dims = (dims[0], 1, dims[1], dims[2])
        target = (batch, query_heads, query_length, key_length)
        try:
            if torch.broadcast_shapes(dims, target) != target:
                return False
        except RuntimeError:
            return False
    return True


def ck_causal_fallback_options(kwargs, mask):
    """Keep masked Qwen segment hints separate from strict Forge causal SDPA."""
    hint = bool(kwargs.get("causal", False))
    explicit = bool(kwargs.get("_forge_causal", False))
    if not hint:
        return explicit, kwargs
    options = dict(kwargs)
    options.pop("causal", None)
    if mask is None:
        options["_forge_causal"] = True
        return True, options
    # Qwen-Image 2.1's segment mask already includes the causal restriction.
    # Keep the selected native CK masked kernel rather than silently sending
    # a potentially huge rectangular segment to the SDPA math fallback.
    return explicit, options


# Comfy-Kitchen in-place rotary admission

def can_inplace_ck_rope(owner, q, k, *source_modules):
    if type(q) is not torch.Tensor or type(k) is not torch.Tensor or not q.is_cuda:
        return False
    from backend.single_gpu_fastpaths import single_gpu_flag
    # Normal non-experimental inference should avoid all metadata work.
    if not single_gpu_flag("remaining_experiments"):
        return False
    if (q.device != k.device
            or q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype
            or q.ndim != 4 or k.ndim != 4
            or q.shape[-1] != k.shape[-1] or q.shape[-1] % 2
            or q.stride(-1) != 1 or k.stride(-1) != 1
            or owner.training or not cuda_inference_context(q.device)
            or owner._forward_hooks or owner._forward_pre_hooks
            or any(name in vars(owner) for name in ("forward", "_forward", "_call_impl"))):
        return False

    from backend.kitchen_compat import installed_release, AUDITED_RELEASES
    if installed_release() not in AUDITED_RELEASES:
        return False
    from backend.quant_ops import ck
    # The eager fallback also exports in-place operations, but should never
    # be mistaken for a new CUDA throughput path.
    if not ck.registry.is_available("cuda"):
        return False
    if q.data_ptr() == k.data_ptr():
        return False
    from backend.sampling.invariant_cache import cache_dependencies_safe
    return cache_dependencies_safe(*source_modules)


def try_video_attention(attention_fn, q, k, v, heads, options):
    """Bound full-context query workspace only for exact, unmasked SDPA.

    A fused native kernel wins whenever it is available and succeeds. Query
    tiles retain every key/value, the original scale and output dtype. They
    are not temporal windows and cannot change frame visibility.
    """
    from backend import attention as attention_backend
    if (attention_fn is not attention_backend.attention_pytorch
            or type(options) is not dict or not options.keys() <= _SAFE_OPTIONS
            or any(type(t) is not torch.Tensor or t.ndim != 3 for t in (q, k, v))
            or q.shape != k.shape or q.shape != v.shape
            or q.device != k.device or q.device != v.device
            or q.dtype != k.dtype or q.dtype != v.dtype
            or q.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or q.shape[1] < 4096 or heads <= 0 or q.shape[-1] % heads
            or not torch.version.cuda or torch.version.hip
            or not cuda_inference_context(q.device)):
        return None
    from backend import memory_management as mm
    from backend.compute_capacity import affordable_rows
    from backend.memory_errors import is_device_allocation_oom
    from backend.physical_vram import cuda_free_bytes

    batch, length, width = q.shape
    # Math SDPA can promote half inputs and materialize score/softmax
    # intermediates. Charge three FP32 matrices plus the complete output.
    row_bytes = 12 * batch * heads * length + batch * width * q.element_size()
    fixed = q.numel() * q.element_size()
    margin = 384 * 1024**2

    def native():
        return attention_fn(q, k, v, heads=heads, transformer_options=options)

    def tile_rows(maximum=None, free=None):
        available = (mm.get_free_memory(q.device) if free is None else free) - margin - fixed
        return affordable_rows(length, row_bytes, available, alignment=32,
                               minimum=32, max_rows=maximum)

    def tiled(rows):
        out = torch.empty(q.shape, device=q.device, dtype=v.dtype)
        for start in range(0, length, rows):
            stop = min(start + rows, length)
            part = attention_fn(q[:, start:stop], k, v, heads=heads,
                                transformer_options=options)
            out[:, start:stop].copy_(part)
            del part
        return out

    # Probe the actual layout and current kernel flags; never select a
    # different backend on behalf of a CK/Sage/Flash/xformers caller.
    query, key, value = (t.unflatten(-1, (heads, width // heads)).transpose(1, 2)
                         for t in (q, k, v))
    fused = native_gqa_backend(query, key, value, None, cudnn=True, enable_gqa=False)
    del query, key, value
    def retry_tiles(rows, failure=None):
        while rows >= 32:
            try:
                return tiled(rows)
            except RuntimeError as error:
                if not is_device_allocation_oom(error, q.device):
                    raise
                failure = error.with_traceback(None)
            mm.soft_empty_cache(force=True)
            rows = (rows // 64) * 32
        raise failure

    native_bytes = row_bytes * length + fixed + margin
    if fused is None and native_bytes > cuda_free_bytes(q.device):
        free = mm.get_free_memory(q.device)
        if native_bytes > free:
            rows = tile_rows(free=free)
            if rows:
                return retry_tiles(rows)

    try:
        return native()
    except RuntimeError as error:
        if not is_device_allocation_oom(error, q.device):
            raise
        failure = error.with_traceback(None)

    # The failed native call is unwound. Retry only a real allocation OOM
    # with a smaller query workspace, not a host or poisoned CUDA failure.
    mm.soft_empty_cache(force=True)
    return retry_tiles(tile_rows(maximum=min(2048, length // 2)), failure)
