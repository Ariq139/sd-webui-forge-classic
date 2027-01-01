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


def gather_nvfp4_block_scales(blocked, unique, scale_cols):
    """Gather selected logical rows of Forge's audited 128x4 swizzle.

    Invert the index mapping in quant_ops._nvfp4_from_blocked, then
    repack only the selected rows. Never unswizzle the entire CPU table.
    """
    col = torch.arange(scale_cols, dtype=torch.long, device=unique.device)[None, :]
    row = unique[:, None]
    tile = row // 128 * (scale_cols // 4) + col // 4
    offset = tile * 512 + (row % 32) * 16 + (row % 128 // 32) * 4 + col % 4
    logical = blocked.view(torch.uint8).reshape(-1).index_select(0, offset.flatten()).reshape(unique.numel(), scale_cols)
    padded_rows = (unique.numel() + 127) // 128 * 128
    padded = torch.zeros((padded_rows, scale_cols), dtype=torch.uint8, device=unique.device)
    padded[:unique.numel()] = logical
    packed = padded.reshape(-1, 128, scale_cols // 4, 4).permute(0, 2, 1, 3)
    packed = packed.reshape(-1, 4, 32, 4).transpose(1, 2).contiguous()
    return packed.reshape(padded_rows, scale_cols).view(blocked.dtype)


def select_fields(layout, raw, params, unique):
    """Select only explicitly audited row, column, or block-scale layouts."""
    from dataclasses import replace
    n, k = params.orig_shape
    if getattr(params, "transposed", False) or raw.shape[0] < n:
        return None
    if layout == "TensorCoreNVFP4Layout":
        scale_cols = ((raw.shape[1] * 2 + 63) // 64) * 4
        if (raw.dtype != torch.uint8 or scale_cols <= 0
                or params.block_scale.numel() % (128 * scale_cols)
                or params.block_scale.numel() // scale_cols < n):
            return None
        fields = {"block_scale": gather_nvfp4_block_scales(params.block_scale, unique, scale_cols)}
    elif raw.shape[0] != n:
        return None
    elif layout == "TensorWiseINT8Layout":
        if (not params.is_weight or params.convrot or raw.dtype != torch.int8
                or tuple(raw.shape) != (n, k) or params.scale.numel() not in (1, n)):
            return None
        if params.scale.numel() == 1:
            scale = params.scale
        elif params.scale.ndim and params.scale.shape[0] == n:
            scale = params.scale.index_select(0, unique).contiguous()
        else:
            return None
        fields = {"scale": scale}
    elif layout == "TensorCoreAWQW4A16Layout":
        fields = {"scale": params.scale.index_select(1, unique).contiguous(),
                  "zeros": params.zeros.index_select(1, unique).contiguous()}
    elif layout == "TensorCoreConvRotW4A4Layout":
        if params.scale.ndim not in (1, 2) or params.scale.shape[0] != n:
            return None
        fields = {"scale": params.scale.index_select(0,unique).contiguous()}
    elif layout.startswith("TensorCoreFP8"):
        if tuple(raw.shape) != (n, k) or params.scale.numel() != 1:
            return None
        fields = {}
    elif layout == "AsymW4A8Int8Layout":
        if params.mma_packed or raw.shape[1] * 8 not in (4 * k, 6 * k):
            return None
        # CPU index_select on float8 may be unavailable; copy bytes exactly.
        scale = params.scale
        selected_scale = scale.view(torch.uint8).index_select(0, unique).view(scale.dtype) if scale.element_size() == 1 else scale.index_select(0, unique)
        fields = {"scale": selected_scale, "s_channel": params.s_channel.index_select(0, unique),
                  "correction": None if params.correction is None else params.correction.index_select(1, unique).contiguous()}
    else:
        return None
    selected = (raw.view(torch.uint8).index_select(0, unique).view(raw.dtype)
                if layout.startswith("TensorCoreFP8") else raw.index_select(0, unique))
    return selected.contiguous(), replace(params, orig_shape=(unique.numel(), k), **fields)


def embedding_row_policy(layout, automatic, experimental, explicit):
    """Automatic CPU gathering is separate from legacy resident GPU toggles."""
    if layout not in ("TensorWiseINT8Layout", "TensorCoreAWQW4A16Layout",
                       "AsymW4A8Int8Layout", "TensorCoreNVFP4Layout"):
        return False
    return bool(automatic or experimental and (layout == "TensorWiseINT8Layout" or explicit))


def mixed_row_source(layer, *, resident_equivalent=False, indices=None):
    """Validate a CPU table before choosing scoped or ordinary row decoding."""
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.sampling.invariant_cache import cache_dependencies_safe
    from backend.quantization.layouts.quantized_storage import packed_storage
    from backend.quant_ops import QuantizedTensor
    from backend import memory_management
    from modules import shared
    automatic = (single_gpu_flag("memory_safeguards")
                 and getattr(shared.opts, "forge_auto_quantized_embedding_rows", True))
    experimental = single_gpu_flag("remaining_experiments")
    weight = layer.weight
    if (not (automatic or experimental) or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or indices is not None and (not indices.is_cuda or torch.cuda.is_current_stream_capturing())
            or type(weight) is not QuantizedTensor or weight.device.type != "cpu"
            or layer.padding_idx is not None or layer.max_norm is not None
            or layer.scale_grad_by_freq or layer.sparse or layer.weight_function or layer.bias_function
            or getattr(layer, "forge_force_cast_weights", False) or not cache_dependencies_safe(layer)):
        return None
    layout = weight._layout_cls
    if layout == "AsymW4A8Int8Layout" and weight._qdata.shape[1]*2 != weight._params.orig_shape[1]:
        return None
    explicit = {
        "TensorCoreNVFP4Layout": memory_management.nvfp4_embedding_rowwise_enabled(),
        "TensorCoreAWQW4A16Layout": memory_management.w4a16_embedding_rowwise_enabled(),
        "AsymW4A8Int8Layout": memory_management.w4a8_embedding_rowwise_enabled(),
    }.get(layout, False)
    if not embedding_row_policy(layout, automatic, experimental, explicit):
        return None
    # A new placement must not silently change the existing resident decoder.
    if resident_equivalent:
        from backend.quantization.layouts.quantized_storage import rowwise_storage_supported
        formats = {"TensorWiseINT8Layout": "int8_tensorwise", "TensorCoreNVFP4Layout": "nvfp4",
                   "TensorCoreAWQW4A16Layout": "awq_w4a16", "AsymW4A8Int8Layout": "asym_w4a8_int8"}
        if (layout != "TensorWiseINT8Layout" and not explicit
                or getattr(layer, "layout_type", None) != layout
                or getattr(layer, "quant_format", None) != formats.get(layout)
                or not rowwise_storage_supported(weight)):
            return None
    return packed_storage(weight)


def int8_embedding_from_cast(layer, weight, indices):
    """Keep the quantized wrapper out of the low-level Comfy-Kitchen op.

    A QuantizedTensor advertises its logical floating dtype. Passing the
    wrapper instead of its packed storage triggers __torch_dispatch__'s
    dense fallback before the kernel sees it. Retain the cast owner's
    actual params (including ConvRot and tiled layout flags).
    """
    from backend.quant_ops import QuantizedTensor, get_layout_class
    if isinstance(weight, QuantizedTensor):
        return get_layout_class(weight._layout_cls).dequantize_embedding(
            weight._qdata, weight._params, indices)
    # A weight transform may already have produced a dense table. Do not
    # dequantize or apply its original scale a second time.
    if not weight.is_floating_point():
        raise TypeError("INT8 embedding cast returned storage without quantization metadata")
    return torch.nn.functional.embedding(
        indices, weight, layer.padding_idx, layer.max_norm, layer.norm_type,
        layer.scale_grad_by_freq, layer.sparse).to(dtype=layer.weight._params.orig_dtype)


def decode_mixed_embedding_rows(weight, indices, device):
    from backend.quant_ops import (get_layout_class,
                                   awq_w4a16_embedding_lookup, w4a8_embedding_lookup,
                                   nvfp4_embedding_lookup)
    selected = row_indices(indices, weight._params.orig_shape[0])
    if selected is None:
        return None
    unique, inverse = selected
    layout = weight._layout_cls
    subset = select_fields(layout, weight._qdata, weight._params, unique)
    if subset is None:
        return None
    raw, params = subset
    from dataclasses import fields, replace
    params = replace(params, **{field.name: getattr(params, field.name).to(device)
                               for field in fields(params) if isinstance(getattr(params, field.name), torch.Tensor)})
    raw = raw.to(device)
    inverse = inverse.to(device)
    if layout == "TensorWiseINT8Layout":
        return get_layout_class(layout).dequantize_embedding(raw, params, inverse)
    if layout == "TensorCoreAWQW4A16Layout":
        return awq_w4a16_embedding_lookup(raw, params, inverse)
    if layout == "TensorCoreNVFP4Layout":
        return nvfp4_embedding_lookup(raw, params, inverse)
    return w4a8_embedding_lookup(raw, params, inverse)


def try_mixed_embedding_rows(layer, indices):
    if type(indices) is not torch.Tensor or mixed_row_source(layer, indices=indices) is None:
        return None
    return decode_mixed_embedding_rows(layer.weight, indices, indices.device)


def dense_embedding_rows(weight, indices):
    """Gather the requested dense CPU rows without modifying their values."""
    if (type(weight) not in (torch.Tensor, torch.nn.Parameter)
            or weight.device.type != "cpu" or weight.ndim != 2
            or not weight.is_contiguous()
            or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or type(indices) is not torch.Tensor
            or indices.dtype not in (torch.int32, torch.int64)
            or not 0 < indices.numel() <= 2048
            or indices.numel() * 4 >= weight.shape[0]):
        return None
    ids = indices.detach().to(device="cpu", dtype=torch.long).flatten()
    if ids.min().item() < 0 or ids.max().item() >= weight.shape[0]:
        return None
    return weight.index_select(0, ids).reshape(*indices.shape, weight.shape[1])


def try_dense_embedding_rows(layer, indices):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.sampling.invariant_cache import cache_dependencies_safe
    if (not single_gpu_flag("memory_safeguards")
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or type(indices) is not torch.Tensor or not indices.is_cuda
            or layer.weight is None or layer.weight.device.type != "cpu"
            or type(layer.weight) not in (torch.Tensor, torch.nn.Parameter)
            or layer.max_norm is not None or layer.scale_grad_by_freq or layer.sparse
            or layer.weight_function or layer.bias_function
            or getattr(layer, "weight_scale", None) is not None
            or torch.is_autocast_enabled(indices.device.type)
            or getattr(layer, "forge_force_cast_weights", False)
            or not cache_dependencies_safe(layer)):
        return None
    with torch.cuda.device(indices.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        selected = dense_embedding_rows(layer.weight, indices)
        return None if selected is None else selected.to(indices.device)
