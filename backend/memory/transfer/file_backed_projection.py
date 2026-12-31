"""Bounded projection from an already file-backed CPU weight.

The OS owns file paging. This path does not open checkpoints or claim
direct SSD DMA; it stages a complete-K output-row tile at a time.
"""
import torch

MIB = 1024**2


def row_plan(rows, columns, tokens, element, free, *, margin=512 * MIB):
    if min(rows, columns, tokens, element) <= 0:
        return 0
    output = rows * tokens * element
    native = rows * columns * element + output
    # Reserve another tile-sized output and copy/BLAS scratch.
    per_row = (columns + 2 * tokens) * element
    tile = min(rows - 1, 32 * MIB // per_row, (free - margin - output) // per_row) // 128 * 128
    if tile < 128 or (rows + tile - 1) // tile > 64:
        return 0
    if output + tile * per_row + margin > free or free >= native + margin:
        return 0
    return tile


def project_rows(x, weight, bias, rows, stage):
    out = x.new_empty((*x.shape[:-1], weight.shape[0]))
    for start in range(0, weight.shape[0], rows):
        stop = min(start + rows, weight.shape[0])
        w = stage(weight[start:stop])
        b = stage(bias[start:stop]) if bias is not None else None
        part = torch.nn.functional.linear(x, w, b)
        out[..., start:stop].copy_(part)
        del w, b, part
    return out


def try_file_backed_projection(layer, x):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.execution.workspace.batch_runtime import batch_guard_active, optional_failed
    from backend.operations import aimdo_mapping_active
    if aimdo_mapping_active(layer):
        return None
    if (not single_gpu_flag("experimental_memory_optimizations") or batch_guard_active()
            or optional_failed("file_backed_projection")
            or type(x) is not torch.Tensor or not x.is_cuda or x.ndim < 2
            or not x.is_contiguous() or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or not x.numel() or x.requires_grad or torch.is_grad_enabled()
            or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()
            or torch.is_autocast_enabled(x.device.type)):
        return None
    from backend.operations import ForgeOperations, _NATIVE_TORCH_LINEAR, _NATIVE_WEIGHTS_MANUAL_CAST, weights_manual_cast
    from backend.memory.transfer.file_backed_weights import is_file_backed, eligible_raw
    from backend.sampling.invariant_cache import cache_dependencies_safe
    from backend.memory.transfer.weight_prefetch import has_prefetched_weights
    w, b = layer.weight, layer.bias
    if (type(layer) is not ForgeOperations.Linear
            or getattr(layer.forward, "__func__", None) is not ForgeOperations.Linear._forge_native_forward
            or not layer.parameters_manual_cast or layer.weight_function or layer.bias_function
            or getattr(layer, "weight_scale", None) is not None or getattr(layer, "forge_force_cast_weights", False)
            or torch.nn.functional.linear is not _NATIVE_TORCH_LINEAR
            or weights_manual_cast is not _NATIVE_WEIGHTS_MANUAL_CAST
            or type(w) is not torch.nn.Parameter or w.requires_grad or w.ndim != 2
            or not eligible_raw(w) or not is_file_backed(w) or w.is_pinned() or w.dtype != x.dtype
            or w.shape[1] != x.shape[-1] or w.shape[0] != layer.out_features
            or b is not None and (type(b) is not torch.nn.Parameter or b.requires_grad
                or b.dtype != x.dtype or b.shape != (w.shape[0],)
                or b.device.type != "cpu" and b.device != x.device)
            or not cache_dependencies_safe(layer) or has_prefetched_weights((layer,))):
        return None
    from backend import memory_management as mm
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    tokens = x.numel() // x.shape[-1]
    native = w.numel() * w.element_size() + tokens * w.shape[0] * x.element_size()
    if native < 32 * MIB or cuda_free_bytes(x.device) >= native + 512 * MIB:
        return None
    rows = row_plan(w.shape[0], w.shape[1], tokens, x.element_size(), mm.get_free_memory(x.device))
    if not rows:
        return None
    from backend.execution.workspace.batch_runtime import try_readonly_optional
    from backend.performance import record_region

    def run():
        with record_region("forge::file_backed_projection_rows"):
            # Synchronous H2D ensures the mapping and page-backed tile
            # cannot be released while the copy stream still reads it.
            return project_rows(x, w, b, rows, lambda value: value.to(x.device, non_blocking=False))
    return try_readonly_optional(run, feature="file_backed_projection",
                                 cleanup = lambda: mm.soft_empty_cache(force=True))
