"""One-shot CPU row selection for explicitly audited packed embedding layouts."""
import torch


def row_indices(indices, rows):
    if (type(indices) is not torch.Tensor or indices.dtype not in (torch.int32, torch.int64)
            or not 0 < indices.numel() <= 2048 or indices.numel() * 4 >= rows):
        return None
    ids = indices.detach().to(device="cpu", dtype=torch.long).flatten()
    if ids.min().item() < 0 or ids.max().item() >= rows:
        return None
    unique, inverse = torch.unique(ids, sorted=True, return_inverse=True)
    return unique, inverse.reshape(indices.shape)


def select_fields(layout, raw, params, unique):
    """Select only layouts with explicit unblocked row/column metadata."""
    from dataclasses import replace
    n, k = params.orig_shape
    if getattr(params, "transposed", False) or raw.shape[0] != n:
        return None
    if layout == "TensorWiseINT8Layout":
        if (not params.is_weight or params.convrot or raw.dtype != torch.int8
                or tuple(raw.shape) != (n, k) or params.scale.numel() not in (1, n)):
            return None
        scale = params.scale if params.scale.numel() == 1 else params.scale.reshape(n).index_select(0, unique)
        fields = {"scale": scale}
    elif layout == "TensorCoreAWQW4A16Layout":
        fields = {"scale": params.scale.index_select(1, unique).contiguous(),
                  "zeros": params.zeros.index_select(1, unique).contiguous()}
    elif layout == "AsymW4A8Int8Layout":
        if params.mma_packed or raw.shape[1] * 2 != k:
            return None
        # CPU index_select on float8 may be unavailable; copy bytes exactly.
        scale = params.scale
        selected_scale = scale.view(torch.uint8).index_select(0, unique).view(scale.dtype) if scale.element_size() == 1 else scale.index_select(0, unique)
        fields = {"scale": selected_scale, "s_channel": params.s_channel.index_select(0, unique),
                  "correction": None if params.correction is None else params.correction.index_select(1, unique).contiguous()}
    else:
        return None
    return raw.index_select(0, unique).contiguous(), replace(params, orig_shape=(unique.numel(), k), **fields)


def try_mixed_embedding_rows(layer, indices):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.sampling.invariant_cache import cache_dependencies_safe
    from backend.quantized_storage import packed_storage
    from backend.quant_ops import (QuantizedTensor, get_layout_class,
                                   awq_w4a16_embedding_lookup, w4a8_embedding_lookup)
    from backend import memory_management
    if (not single_gpu_flag("remaining_experiments") or torch.is_grad_enabled()
            or torch.compiler.is_compiling() or type(indices) is not torch.Tensor
            or not indices.is_cuda or torch.cuda.is_current_stream_capturing()
            or layer.weight.device.type != "cpu" or layer.padding_idx is not None
            or layer.max_norm is not None or layer.scale_grad_by_freq or layer.sparse
            or layer.weight_function or layer.bias_function
            or getattr(layer, "forge_force_cast_weights", False) or not cache_dependencies_safe(layer)
            or type(layer.weight) is not QuantizedTensor):
        return None
    weight = layer.weight
    layout = weight._layout_cls
    if (layout not in ("TensorWiseINT8Layout", "TensorCoreAWQW4A16Layout", "AsymW4A8Int8Layout")
            or layout == "TensorCoreAWQW4A16Layout" and not memory_management.w4a16_embedding_rowwise_enabled()
            or layout == "AsymW4A8Int8Layout" and not memory_management.w4a8_embedding_rowwise_enabled()):
        return None
    # Reuse the version-pinned metadata and geometry validator. Block-swizzled
    # NVFP4/MXFP8 is deliberately excluded until its row mapping is audited.
    if packed_storage(weight) is None:
        return None
    selected = row_indices(indices, weight._params.orig_shape[0])
    if selected is None:
        return None
    unique, inverse = selected
    subset = select_fields(layout, weight._qdata, weight._params, unique)
    if subset is None:
        return None
    raw, params = subset
    from dataclasses import fields, replace
    params = replace(params, **{field.name: getattr(params, field.name).to(indices.device)
                               for field in fields(params) if isinstance(getattr(params, field.name), torch.Tensor)})
    raw = raw.to(indices.device)
    inverse = inverse.to(indices.device)
    if layout == "TensorWiseINT8Layout":
        q = QuantizedTensor(raw, layout, params)
        return get_layout_class(layout).dequantize_embedding(q, params, inverse)
    if layout == "TensorCoreAWQW4A16Layout":
        return awq_w4a16_embedding_lookup(raw, params, inverse)
    return w4a8_embedding_lookup(raw, params, inverse)
