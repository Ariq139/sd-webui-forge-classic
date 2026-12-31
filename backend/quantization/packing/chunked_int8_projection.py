"""Pressure-only token tiling after a single authoritative weight cast.

The caller owns the resident packed weight and its transfer lifetime. Do
not transfer, requantize or repack it per tile. Only the audited native
INT8 layout and CUDA backend are admitted. Other formats remain ordinary.
"""
import torch

MIB = 1024**2
_FEATURE = "native_int8_token_chunks"


def try_chunked_int8(layer, x, weight, bias, *, input_act=None):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.execution.workspace.batch_runtime import batch_guard_active, optional_failed
    if (not single_gpu_flag("remaining_experiments") or batch_guard_active()
            or optional_failed(_FEATURE) or type(x) is not torch.Tensor or not x.is_cuda
            or x.ndim not in (2, 3) or not x.is_contiguous()
            or x.dtype not in (torch.float16, torch.bfloat16)
            or x.requires_grad or torch.is_grad_enabled()
            or torch.compiler.is_compiling() or torch.is_autocast_enabled(x.device.type)
            or torch.cuda.is_current_stream_capturing()
            or input_act not in (None, "gelu_tanh", "swiglu")):
        return None
    from backend.operations_mixed_precision import is_native_mixed_linear
    from backend.ops.lora import native_weight_only_int8
    from backend.sampling.invariant_cache import cache_dependencies_safe
    from backend.quant_ops import QuantizedTensor, TensorWiseINT8Layout, ck
    if (not is_native_mixed_linear(layer) or not native_weight_only_int8(layer)
            or layer.weight_function or layer.bias_function
            or not cache_dependencies_safe(layer)
            or type(weight) is not QuantizedTensor or weight.device != x.device
            or weight.dtype != x.dtype or weight._layout_cls != "TensorWiseINT8Layout"
            or type(weight._params) is not TensorWiseINT8Layout.Params):
        return None
    p = weight._params
    if (p.transposed or getattr(p, "tiled", False) or not p.is_weight
            or p.convrot_groupsize != 256):
        return None
    raw, scale = TensorWiseINT8Layout.get_plain_tensors(weight)
    width = x.shape[-1]
    k = width // (2 if input_act == "swiglu" else 1)
    n = layer.out_features
    if (not k or width != k * (2 if input_act == "swiglu" else 1)
            or k != layer.in_features or raw.shape != (n, k)
            or raw.dtype != torch.int8 or scale.dtype != torch.float32
            or not raw.is_contiguous() or not scale.is_contiguous()
            or raw.device != x.device or scale.device != x.device
            or raw.data_ptr() % 16 or scale.data_ptr() % 16
            or scale.numel() not in (1, n)
            or bias is not None and (bias.device != x.device or bias.dtype != x.dtype
                                    or bias.shape != (n,) or not bias.is_contiguous())):
        return None
    m = x.numel() // width
    if m < 512 or x.data_ptr() % 16:
        return None
    from backend.quantization.layouts.kitchen_compat import native_abi_enabled
    from backend.quantization.packing.native_int8_rows import _cuda_backend, cutlass_eligible
    if not native_abi_enabled():
        return None
    cuda = _cuda_backend()
    if cuda is None or not cutlass_eligible(x, m, n, k, cuda):
        return None
    flat = x.reshape(m, width)
    # Keep the original native activation/rotation regime. Do not tile
    # shapes that use a different eager activation or rotation fallback.
    if p.convrot:
        if (k < 256 or k % 256 or k > cuda._CONVROT_FUSED_MAX_K
                or not cuda._convrot_fused_shared_memory_fits(flat, k, 256)):
            return None
    elif input_act is not None:
        return None
    from backend import memory_management as mm
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    from backend.execution.workspace.workspace_admission import projection_tile_rows
    elem = x.element_size()
    temporary_width = (k + 4 + elem - 1) // elem
    native_bytes = m * (n + temporary_width) * elem
    margin = 512 * MIB
    if cuda_free_bytes(x.device) >= native_bytes + margin:
        return None
    rows = projection_tile_rows(1, m, n, temporary_width, elem, mm.get_free_memory(x.device),
                                margin, minimum_tail=128)
    if not rows:
        return None
    from comfy_kitchen import registry
    from comfy_kitchen.exceptions import NoCapableBackendError

    def arguments(value):
        return dict(x=value, weight=raw, weight_scale=scale, bias=bias, out_dtype=x.dtype,
                    convrot = p.convrot, convrot_groupsize=256, input_act=input_act,
                    input_act_weight = None, input_act_eps=0.0, residual=None, residual_scale=None)
    try:
        if registry.get_capable_backend("int8_linear", arguments(flat)) != "cuda":
            return None
        for count in {rows, m % rows or rows}:
            tile = flat[:count]
            if (not cutlass_eligible(tile, count, n, k, cuda)
                    or p.convrot and not cuda._convrot_fused_shared_memory_fits(tile, k, 256)
                    or registry.get_capable_backend("int8_linear", arguments(tile)) != "cuda"):
                return None
    except NoCapableBackendError:
        return None
    from backend.execution.workspace.batch_runtime import try_readonly_optional
    from backend.performance import record_region

    def project():
        with record_region("forge::native_int8_token_chunks"):
            output = x.new_empty((m, n))
            for start in range(0, m, rows):
                part = ck.int8_linear(**arguments(flat[start:start + rows]))
                output[start:start + rows].copy_(part)
                del part
            return output.reshape(*x.shape[:-1], n)

    return try_readonly_optional(project, feature=_FEATURE)
