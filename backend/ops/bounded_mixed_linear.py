"""Experimental packed-row execution only for an existing dense fallback."""
from contextlib import contextmanager
from dataclasses import fields, replace

import torch
import torch.nn.functional as F


def linear_row_tiles(x, n, rows, dequantize_rows, bias=None):
    out = x.new_empty((*x.shape[:-1], n))
    for start in range(0, n, rows):
        stop = min(start + rows, n)
        with dequantize_rows(start, stop) as dense:
            if tuple(dense.shape) != (stop - start, x.shape[-1]) or dense.dtype != x.dtype or dense.device != x.device:
                raise ValueError("Packed row decoder returned an incompatible dense tile")
            b = None if bias is None else bias[start:stop].to(device=x.device)
            out[..., start:stop].copy_(F.linear(x, dense, b))
            del b
        del dense
    return out


@contextmanager
def transfer_fields(raw, params, device):
    from backend import memory_management
    from backend.memory.transfer.ordinary_transfer import ordinary_pool
    names = tuple(f.name for f in fields(params) if isinstance(getattr(params, f.name), torch.Tensor))
    parts = (raw, *(getattr(params, name) for name in names))
    pool = ordinary_pool(device) if raw.device.type == "cpu" else None
    if pool is not None:
        from backend.memory.transfer.prefetch_runtime import transfer_budget_with_activations
        budget = transfer_budget_with_activations(pool.pool.budget)
        with pool.borrow(parts, device, budget, memory_management.get_free_memory(device)) as values:
            if values is not None:
                yield values[0], replace(params, **dict(zip(names, values[1:])))
                return
    values = tuple(t.to(device=device) for t in parts)
    yield values[0], replace(params, **dict(zip(names, values[1:])))


@contextmanager
def dequantize_packed_rows(weight, start, stop, device):
    from backend.quantization.layouts.embedding_rows import select_fields
    if weight._layout_cls == "TensorCoreMXFP8Layout":
        # Complete 128-row blocks preserve the original blocked-scale
        # storage order; no whole-weight unswizzle or requantization.
        p = weight._params
        n, k = p.orig_shape
        if n % 128 or k % 128 or start % 128 or stop % 128:
            raise ValueError("MXFP8 row tile is not block aligned")
        cols = k // 32
        scale = p.scale.reshape(-1, 128 * cols)[start // 128:stop // 128].reshape(-1, cols).contiguous()
        raw = weight._qdata[start:stop].contiguous()
        params = replace(p, orig_shape=(stop - start, k), scale=scale)
    else:
        indices = torch.arange(start, stop, dtype=torch.long, device=weight.device)
        subset = select_fields(weight._layout_cls, weight._qdata, weight._params, indices)
        if subset is None:
            raise ValueError("Unsupported packed row subset")
        raw, params = subset
    if weight._layout_cls == "TensorCoreNVFP4Layout" and raw.shape[0] % 16:
        # CK NVFP4 pads qdata in 16-row geometry and scales in 128 rows.
        raw = F.pad(raw, (0, 0, 0, -raw.shape[0] % 16))
    with transfer_fields(raw, params, device) as (qdata, tile_params):
        yield type(weight)(qdata, weight._layout_cls, tile_params).dequantize()


def try_bounded_mixed_linear(layer, x, *, allow_lora=False):
    from backend import memory_management
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.quantization.layouts.quantized_storage import rowwise_storage_supported
    from backend.sampling.invariant_cache import cache_dependencies_safe
    from backend.operations_mixed_precision import is_native_mixed_linear
    from backend.execution.workspace.batch_runtime import optional_failed, try_readonly_optional
    if (not single_gpu_flag("remaining_experiments") or not is_native_mixed_linear(layer)
            or type(x) is not torch.Tensor or not x.is_cuda or x.ndim < 2 or not x.is_contiguous()
            or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(x.device.type)
            or (layer.weight_function and not allow_lora) or layer.bias_function or getattr(layer, "forge_force_cast_weights", False)
            or not cache_dependencies_safe(layer)):
        return None
    w, b = layer.weight, layer.bias
    if (not rowwise_storage_supported(w) or w.device.type not in ("cpu", "cuda")
            or w.device.type == "cuda" and w.device != x.device
            or w._params.orig_dtype != x.dtype or w.shape[1] != x.shape[-1]
            or b is not None and (type(b) is not torch.nn.Parameter or b.dtype != x.dtype
                                 or tuple(b.shape) != (w.shape[0],)
                                 or b.device.type != "cpu" and b.device != x.device)):
        return None
    n, k = w.shape
    dense_bytes = n * k * x.element_size()
    output_bytes = x.numel() // k * n * x.element_size()
    free = memory_management.get_free_memory(x.device)
    if dense_bytes < 64 * 1024**2 or free >= dense_bytes + output_bytes + 512 * 1024**2:
        return None
    # Account for packed bytes, scale conversion, dense tile and GEMM output.
    per_row = max(1, 12 * k + output_bytes // n)
    available = free - output_bytes - 128 * 1024**2
    from backend.quantization.packing.packed_row_policy import packed_row_plan
    alignment = 128 if w._layout_cls == "TensorCoreMXFP8Layout" else 1
    plan = packed_row_plan(n, per_row, int(available), dense_bytes, alignment=alignment)
    decode = lambda start, stop: dequantize_packed_rows(w, start, stop, x.device)
    run = lambda count: linear_row_tiles(x, n, count, decode, b)
    cleanup = lambda: memory_management.soft_empty_cache(force=True)
    if plan is not None and not optional_failed("packed_dense_row_tiles"):
        rows, minimum = plan
        result = try_readonly_optional(
            lambda: retry_row_tiles(run, rows, cleanup, minimum=minimum, device=x.device),
            feature="packed_dense_row_tiles")
        if result is not None:
            return result
    # Preserve the pre-expansion emergency fallback for the previously
    # supported formats. The new formats must not introduce an unbounded
    # number of tiny projections; old successful low-VRAM jobs must not
    # instead be forced into a full dense allocation.
    legacy = (w._layout_cls in ("TensorWiseINT8Layout", "TensorCoreAWQW4A16Layout",
                              "TensorCoreNVFP4Layout")
              or w._layout_cls == "AsymW4A8Int8Layout" and w._qdata.shape[1]*2 == k)
    if not legacy:
        return None
    available = memory_management.get_free_memory(x.device) - output_bytes - 128 * 1024**2
    if available < per_row:
        return None
    rows = min(n - 1, int(available) // per_row)
    if rows >= 128:
        rows -= rows % 128
    if not 0 < rows < n:
        return None
    return retry_row_tiles(run, rows, cleanup, device=x.device)


def retry_row_tiles(run, rows, cleanup, *, minimum=1, max_attempts=None, device=None):
    """Retry typed allocation failures with strictly smaller positive tiles."""
    if rows < minimum or minimum < 1 or max_attempts is not None and max_attempts < 1:
        raise ValueError("Invalid tile bounds")
    attempts = 0
    while True:
        attempts += 1
        try:
            return run(rows)
        except torch.OutOfMemoryError as error:
            from backend.memory.recovery.memory_errors import memory_error_kind, is_device_allocation_oom
            if ((device is not None and not is_device_allocation_oom(error, device))
                    or (device is None and memory_error_kind(error) not in ("cuda", "unknown"))
                    or rows <= minimum or max_attempts is not None and attempts >= max_attempts):
                raise
        # Unwind the failed allocation scope before clearing caches.
        cleanup()
        rows = max(minimum, rows // 2)


def convrot_row_tiles(x, qdata, scale, bias, rows):
    """The original ConvRot epilogue, applied to independent output row tiles."""
    out = x.new_empty((*x.shape[:-1], qdata.shape[0]))
    for start in range(0, qdata.shape[0], rows):
        stop = min(start + rows, qdata.shape[0])
        local_scale = scale if scale.numel() == 1 else scale[start:stop]
        local_bias = None if bias is None else bias[start:stop]
        dense = qdata[start:stop].to(dtype=x.dtype)
        if x.dtype == torch.float16:
            dense.mul_(local_scale.reshape(-1, 1))
            part = F.linear(x, dense, local_bias)
        else:
            part = F.linear(x, dense) * local_scale
            if local_bias is not None:
                part = part + local_bias
        out[..., start:stop].copy_(part)
        del dense, part
    return out


def try_convrot_row_tiles(x, qdata, scale, bias, *, allow_safe=False, force=False):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend import memory_management
    if (not (single_gpu_flag("remaining_experiments") or allow_safe) or not x.is_cuda
            or type(x) is not torch.Tensor or type(qdata) is not torch.Tensor
            or x.ndim < 2 or qdata.ndim != 2 or not qdata.is_contiguous()
            or qdata.dtype != torch.int8 or qdata.device != x.device
            or qdata.shape[1] != x.shape[-1] or scale.device != x.device
            or scale.numel() not in (1, qdata.shape[0])
            or bias is not None and (bias.shape != (qdata.shape[0],) or bias.dtype != x.dtype)
            or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(x.device.type)):
        return None
    n, k = qdata.shape
    dense = n * k * x.element_size()
    out = x.numel() // k * n * x.element_size()
    free = memory_management.get_free_memory(x.device)
    if not force and (dense < 64 * 1024**2 or free >= dense * 2 + out + 512 * 1024**2):
        return None
    available = free - out - 128 * 1024**2
    per_row = max(1, 2 * k * x.element_size() + out // n)
    if available < per_row:
        return None
    rows = min(n, int(available) // per_row)
    if rows == n and force:
        rows = n // 2
    if not 0 < rows < n:
        return None
    return retry_row_tiles(lambda count: convrot_row_tiles(x, qdata, scale, bias, count), rows,
                           lambda: memory_management.soft_empty_cache(force=True), device=x.device)
