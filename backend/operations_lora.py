"""Narrow activation-space execution for standard online linear LoRAs."""
import math
import torch
import torch.nn.functional as functional
from backend import memory_management
from backend.sampling.invariant_cache import cached_adapter_cast

_activation_lora_logged = False


def activation_space_lora_patches(weight_functions, bias_functions, in_features, out_features, *, allow_low_vram=False):
    """Return validated adapters, or None so callers can use legacy merging."""
    global _activation_lora_logged
    from backend.args import args

    if not args.activation_space_lora or not weight_functions or bias_functions:
        return None

    from backend.patcher.base import LowVramPatch, OnlineLoRAPatch
    from modules_forge.packages.comfy.weight_adapter.lora import LoRAAdapter

    # Flatten only exact, additive callbacks. Validate the whole chain
    # before skipping any legacy weight function (including mixed chains).
    chain = []
    for weight_function in weight_functions:
        if type(weight_function) is OnlineLoRAPatch and len(weight_function.patch) == 1:
            chain.extend(weight_function.patch)
        elif allow_low_vram and type(weight_function) is LowVramPatch:
            patches = weight_function.patches.get(weight_function.key)
            if not isinstance(patches, (list, tuple)) or not patches:
                return None
            chain.extend(patches)
        else:
            return None
    result = []
    for patch in chain:
        if not isinstance(patch, (tuple, list)) or len(patch) != 5:
            return None
        strength, adapter, strength_model, offset, function = patch
        if (type(adapter) is not LoRAAdapter or strength_model != 1.0 or offset is not None
                or function is not None):
            return None
        up, down, alpha, mid, dora_scale, reshape = adapter.weights
        if (mid is not None or dora_scale is not None or reshape is not None
                or not isinstance(up, torch.Tensor) or not isinstance(down, torch.Tensor)
                or up.ndim != 2 or down.ndim != 2 or down.shape[0] <= 0
                or down.shape[1] != in_features or up.shape[0] != out_features
                or up.shape[1] != down.shape[0]):
            return None
        if allow_low_vram and any(type(t) not in (torch.Tensor, torch.nn.Parameter)
                                  or t.layout != torch.strided or not t.is_floating_point()
                                  or t.device.type == "meta" for t in (up, down)):
            return None
        if alpha is not None and (not isinstance(alpha, (int, float)) or not math.isfinite(alpha)):
            return None
        if not isinstance(strength, (int, float)) or not math.isfinite(strength):
            return None
        scale = strength * (alpha / down.shape[0] if alpha is not None else 1.0)
        if not math.isfinite(scale):
            return None
        result.append((up, down, scale))
    if result and not _activation_lora_logged:
        memory_management.logger.info(
            "Activation-space LoRA is active for compatible linear adapters; unsupported patches use the standard path"
        )
        _activation_lora_logged = True
    return result


def native_weight_only_int8(layer):
    from backend.quant_ops import QuantizedTensor, QUANT_ALGOS
    weight = getattr(layer, "weight", None)
    return (getattr(layer, "layout_type", None) == "TensorWiseINT8Layout"
            and not getattr(layer, "_full_precision_mm", True)
            and not getattr(layer, "forge_force_cast_weights", False)
            and type(weight) is QuantizedTensor and weight._layout_cls == "TensorWiseINT8Layout"
            and getattr(weight._params, "is_weight", True)
            and not getattr(weight._params, "transposed", False)
            and not QUANT_ALGOS.get(getattr(layer, "quant_format", None), {}).get("quantize_input", True)
            and getattr(layer, "input_scale", None) is None)


def mixed_int8_activation_lora(layer):
    """Audit the exact mixed INT8 path; other low-VRAM formats keep merging."""
    from backend.args import args
    if not args.activation_space_lora or not native_weight_only_int8(layer):
        return None
    return activation_space_lora_patches(layer.weight_function, layer.bias_function,
                                         layer.in_features, layer.out_features, allow_low_vram=True)


def apply_activation_space_lora(output, inputs, patches):
    if not patches:
        return output
    for up, down, scale in patches:
        if scale == 0:
            continue
        down = cached_adapter_cast(down, inputs, memory_management.cast_to_device)
        up = cached_adapter_cast(up, inputs, memory_management.cast_to_device)
        hidden = functional.linear(inputs, down)
        from backend.bounded_execution import try_bounded_lora
        bounded = try_bounded_lora(output, hidden, up, scale)
        if bounded is not None:
            output = bounded
            continue
        from backend.remaining_performance import try_lora_addmm
        fused = try_lora_addmm(output, hidden, up, scale)
        if fused is not None:
            output = fused
            continue
        delta = functional.linear(hidden, up)
        if scale != 1:
            delta = delta * scale
        output = output + delta.to(dtype=output.dtype)
    return output
