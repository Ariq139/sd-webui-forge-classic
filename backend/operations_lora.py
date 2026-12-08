"""Audited activation-space execution for standard additive linear LoRAs."""
import math
import torch
import torch.nn.functional as functional
from backend import memory_management
from backend.sampling.invariant_cache import cached_adapter_cast
from backend.performance import record_region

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
    return linear_activation_lora(layer, allow_low_vram=True)


def linear_activation_lora(layer, *, allow_low_vram=False):
    """Reuse an already validated read-only projection-group plan."""
    if allow_low_vram:
        from backend.activation_quantization import active_lora_plan
        found, plan = active_lora_plan(layer)
        if found:
            return plan
    return activation_space_lora_patches(layer.weight_function, layer.bias_function,
                                         layer.in_features, layer.out_features,
                                         allow_low_vram=allow_low_vram)


def native_mixed_activation_lora(layer):
    """Additional formats are admitted only through the audited native forward."""
    from backend.operations_mixed_precision import is_native_mixed_linear
    from backend.quant_ops import QuantizedTensor
    weight = getattr(layer, "weight", None)
    if (not is_native_mixed_linear(layer) or getattr(layer, "forge_force_cast_weights", False)
            or weight is None or len(weight.shape) != 2):
        return None
    if type(weight) is QuantizedTensor:
        if (weight._layout_cls not in ("TensorWiseINT8Layout", "TensorCoreFP8E4M3Layout",
                                       "TensorCoreFP8E5M2Layout", "TensorCoreFP8Layout")
                or getattr(weight._params, "transposed", False)
                or not getattr(weight._params, "is_weight", True)):
            return None
    elif type(weight) not in (torch.Tensor, torch.nn.Parameter) or not weight.is_floating_point():
        return None
    return linear_activation_lora(layer, allow_low_vram=True)


def apply_activation_space_lora(output, inputs, patches, *, owned_output=False):
    if not patches:
        return output
    from backend.activation_quantization import shared_lora_hidden
    from backend.bounded_execution import try_bounded_lora
    from backend.remaining_performance import try_lora_addmm
    # In-place writes are limited to callers that own a fresh native linear
    # output. The public helper remains out-of-place, including packed views.
    owned_output = (owned_output and type(output) is torch.Tensor
                    and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
                    and not torch.is_autocast_enabled(output.device.type)
                    and (not output.is_cuda or not torch.cuda.is_current_stream_capturing()))
    for up, down, scale in patches:
        if scale == 0:
            continue
        def project_down():
            with record_region("forge::lora_down"):
                return functional.linear(inputs, cached_adapter_cast(down, inputs, memory_management.cast_to_device))
        hidden = shared_lora_hidden(inputs, down, project_down)
        up = cached_adapter_cast(up, inputs, memory_management.cast_to_device)
        with record_region("forge::lora_residual"):
            bounded = try_bounded_lora(output, hidden, up, scale, owned_output=owned_output)
            if bounded is not None:
                output = bounded
                continue
            fused = try_lora_addmm(output, hidden, up, scale)
            if fused is not None:
                output = fused
                continue
            delta = functional.linear(hidden, up)
            if scale != 1:
                if not torch.is_grad_enabled() and type(delta) is torch.Tensor:
                    delta.mul_(scale)
                else:
                    delta = delta * scale
            delta = delta.to(dtype=output.dtype)
            if owned_output and delta.shape == output.shape and delta.device == output.device:
                output.add_(delta)
            else:
                output = output + delta
    return output
