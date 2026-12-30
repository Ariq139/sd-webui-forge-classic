"""Bounded resident token projections without changing attention's sequence."""
import torch

MIB = 1024**2
_NATIVE_LINEAR = torch.nn.Linear.forward
_NATIVE_LAYERNORM = torch.nn.LayerNorm.forward


def chunk_rows(batch, tokens, width, element, *, limit=16 * MIB):
    if min(batch, tokens, width, element) <= 0:
        return 0
    rows = min(tokens, limit // (batch * width * element))
    # Too many tiny GEMMs are not a useful memory optimization.
    if rows < 32 or rows >= tokens or (tokens + rows - 1) // rows > 16:
        return 0
    return rows


def resident_plain(module, x, *, allow_cpu=False):
    from backend.operations import ForgeOperations
    from backend.sampling.invariant_cache import cache_dependencies_safe
    if not cache_dependencies_safe(module):
        return False
    for layer in module.modules():
        if (getattr(layer, "weight_function", None) or getattr(layer, "bias_function", None)
                or getattr(layer, "weight_scale", None) is not None
                or getattr(layer, "forge_force_cast_weights", False)):
            return False
        if isinstance(layer, torch.nn.Linear):
            native = (_NATIVE_LINEAR if type(layer) is torch.nn.Linear else
                      ForgeOperations.Linear._forge_native_forward if type(layer) is ForgeOperations.Linear else None)
            if native is None or getattr(layer.forward, "__func__", None) is not native:
                return False
        if any(type(p) is not torch.nn.Parameter
               or (p.device != x.device and not (allow_cpu and p.device.type == "cpu"))
               or p.dtype != x.dtype or p.requires_grad for p in layer.parameters(recurse=False)):
            return False
        if any(type(b) is not torch.Tensor or b.device != x.device for b in layer.buffers(recurse=False)):
            return False
    return True


def run_chunks(x, width, rows, operation, *, split_widths=None):
    if split_widths is not None:
        if min(split_widths) <= 0 or sum(split_widths) != width:
            raise ValueError("Invalid independent projection geometry")
        outputs = tuple(x.new_empty((x.shape[0], x.shape[1], w)) for w in split_widths)
        for start in range(0, x.shape[1], rows):
            part = operation(x[:, start:start + rows])
            offset = 0
            for out, w in zip(outputs, split_widths):
                out[:, start:start + rows].copy_(part[..., offset:offset + w])
                offset += w
            del part
        return outputs
    out = x.new_empty((x.shape[0], x.shape[1], width))
    for start in range(0, x.shape[1], rows):
        part = operation(x[:, start:start + rows])
        out[:, start:start + rows].copy_(part)
        del part
    return out


def try_tokenwise(x, output_width, temporary_width, dependencies, operation, *, split_widths=None):
    """Read-only optional path. Never move or repack a weight between tiles."""
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (not single_gpu_flag("remaining_experiments") or type(x) is not torch.Tensor
            or not x.is_cuda or x.ndim != 3 or x.shape[1] < 128
            or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(x.device.type)):
        return None
    batch, tokens = x.shape[:2]
    elem = x.element_size()
    result = batch * tokens * output_width * elem
    native = result + batch * tokens * temporary_width * elem
    from backend import memory_management as mm
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    from backend.execution.workspace.workspace_admission import projection_tile_rows
    margin = 384 * MIB
    # Use the largest affordable aligned tile instead of forcing a fixed
    # 16 MiB tile (and many tiny GEMMs) whenever memory is tight.
    if cuda_free_bytes(x.device) >= native + margin:
        return None
    free = mm.get_free_memory(x.device)
    rows = projection_tile_rows(batch, tokens, output_width, temporary_width, elem, free, margin)
    if not rows:
        return None
    if not all(resident_plain(module, x) for module in dependencies):
        return None
    from backend.model_specific.krea.krea_batch_policy import try_readonly_optional
    from backend.performance import record_region

    def run():
        with record_region("forge::bounded_tokenwise_projection"):
            return run_chunks(x, output_width, rows, operation, split_widths=split_widths)
    return try_readonly_optional(run, feature="bounded_tokenwise_projection")


def try_modulated_projection(x, norm, scale, shift, linear, options, operation, *, split_widths=None):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if not single_gpu_flag("remaining_experiments"):
        return None
    from backend.operations import ForgeOperations
    # Modulation is constant over tokens. Regional or patched attention
    # paths must keep the original full projection contract.
    if (type(norm) not in (torch.nn.LayerNorm, ForgeOperations.LayerNorm)
            or not isinstance(options, dict)
            or options.keys() - {"cond_or_uncond", "sigmas", "cond_mark", "cond_indices",
                                "uncond_indices", "sampling_sigmas", "block_index",
                                "block_type", "total_blocks", "img_slice"}
            or type(scale) is not torch.Tensor or type(shift) is not torch.Tensor
            or scale.ndim != 3 or shift.ndim != 3
            or scale.shape[1] != 1 or shift.shape[1] != 1
            or scale.device != x.device or shift.device != x.device
            or scale.dtype != x.dtype or shift.dtype != x.dtype):
        return None
    native = (_NATIVE_LAYERNORM if type(norm) is torch.nn.LayerNorm
              else ForgeOperations.LayerNorm._forge_native_forward)
    if getattr(norm.forward, "__func__", None) is not native:
        return None
    if type(linear) in (torch.nn.Linear, ForgeOperations.Linear):
        return try_tokenwise(x, linear.out_features, 3 * x.shape[-1], (norm, linear), operation,
                             split_widths = split_widths)
    if split_widths is not None:
        from backend.ops.bounded_native_mlp import try_packed_modulated_projection
        return try_packed_modulated_projection(x, norm, scale, shift, linear, split_widths)
    return None
