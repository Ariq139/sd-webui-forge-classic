"""Opt-in factorized additive linear adapters without a dense weight delta.

Only exact callback chains and audited native bases are admitted. The
ordinary merge remains authoritative on unsupported geometry or allocation
OOM. This path is deliberately dense-only: factorized execution changes
floating-point contraction order, and a quantized base is not equivalent
to the existing dequantize/merge/dense execution.
"""
import math
import torch
import torch.nn.functional as F

MIB = 1024**2
_FEATURE = "complex_adapter_bypass"


def _plans(layer):
    from backend.patcher.base import LowVramPatch, OnlineLoRAPatch
    from backend.adapters.fusion.bounded_complex_adapter import plan_adapter
    from modules_forge.packages.comfy.weight_adapter.lora import LoRAAdapter
    chain = []
    for callback in layer.weight_function:
        if type(callback) is OnlineLoRAPatch and len(callback.patch) == 1:
            chain.extend(callback.patch)
        elif type(callback) is LowVramPatch:
            patches = callback.patches.get(callback.key)
            if not isinstance(patches, (tuple, list)) or not patches:
                return None
            chain.extend(patches)
        else:
            return None
    plans = []
    complex_seen = False
    for patch in chain:
        if not isinstance(patch, (tuple, list)) or len(patch) != 5:
            return None
        strength, adapter, base_strength, offset, function = patch
        if (base_strength != 1.0 or offset is not None or function is not None
                or type(strength) not in (int, float) or not math.isfinite(strength)):
            return None
        if type(adapter) is LoRAAdapter:
            up, down, alpha, mid, dora, reshape = adapter.weights
            if (any(v is not None for v in (mid, dora, reshape))
                    or not _matrix(up) or not _matrix(down)
                    or tuple(up.shape) != (layer.out_features, down.shape[0])
                    or down.shape[1] != layer.in_features
                    or alpha is not None and (type(alpha) not in (int, float) or not math.isfinite(alpha))):
                return None
            scale = strength * (alpha / down.shape[0] if alpha is not None else 1.0)
            if not math.isfinite(scale):
                return None
            plans.append(("lora", (up, down), scale, ()))
        else:
            plan = plan_adapter(adapter, (layer.out_features, layer.in_features), strength)
            if plan is None:
                return None
            plans.append(plan)
            complex_seen = True
    return plans if complex_seen and len(plans) <= 8 else None


def _matrix(value):
    return (type(value) in (torch.Tensor, torch.nn.Parameter)
            and value.ndim == 2 and value.numel() > 0 and value.is_floating_point()
            and value.layout == torch.strided
            and not value.requires_grad and value.device.type != "meta")


def prepare_factors(plan, device):
    """Build the small FP32 operators once, never a dense adapter delta."""
    kind, factors, _, shapes = plan
    factors = tuple(None if t is None else t.to(device=device, dtype=torch.float32) for t in factors)
    if kind == "lora":
        return factors
    if kind == "loha":
        a, b, c, d, t1, t2 = factors
        if t1 is not None or t2 is not None:
            raise ValueError("CP adapters are not linear bypass candidates")
        # (A B) * (C D) = rowwise_Kronecker(A,C) @ colwise_Kronecker(B,D).
        up = (a[:, :, None] * c[:, None, :]).flatten(1)
        down = (b[:, None, :] * d[None, :, :]).flatten(0, 1)
        return up, down
    a, b, a1, a2, b1, b2, t2 = factors
    if t2 is not None:
        raise ValueError("CP adapters are not linear bypass candidates")
    a = a1 @ a2 if a is None else a
    b = b1 @ b2 if b is None else b
    return a, b


def apply_prepared_delta(x, kind, factors):
    if kind in ("lora", "loha"):
        up, down = factors
        return F.linear(F.linear(x, down), up)
    a, b = factors
    # For row-major kron(A,B), reshape the input to [A_in,B_in].
    # First contract B_in, then A_in; never materialize kron(A,B).
    value = F.linear(x.reshape(-1, a.shape[1], b.shape[1]), b)
    value = F.linear(value.transpose(1, 2), a).transpose(1, 2)
    return value.reshape(*x.shape[:-1], a.shape[0] * b.shape[0])


def factorized_delta(x, plan):
    """Reference helper; inference uses revision-scoped prepared operators."""
    return apply_prepared_delta(x, plan[0], prepare_factors(plan, x.device))


def prepared_bytes(plan, n, k):
    kind, factors, _, shapes = plan
    if kind == "loha":
        return 4 * (n + k) * factors[0].shape[1] * factors[2].shape[1]
    if kind == "lora":
        return 4 * (n + k) * factors[1].shape[0]
    return 4 * sum(math.prod(shape) for shape in shapes)


def workspace_bytes(plan, rows, n, k):
    kind, factors, _, shapes = plan
    if any(t is not None and not _matrix(t) for t in factors):
        return None
    factor_bytes = 4 * sum(t.numel() for t in factors if t is not None)
    if kind == "loha":
        a, b, c, d, t1, t2 = factors
        rank = a.shape[1] * c.shape[1]
        if rank > 128 or rank >= min(n, k):
            return None
        return factor_bytes + 4 * rank * (n + k + rows)
    if kind == "lora":
        rank = factors[1].shape[0]
        return factor_bytes + 4 * rows * rank
    (an, ak), (bn, bk) = shapes
    return factor_bytes + 4 * (an * ak + bn * bk + rows * ak * bn)


def try_complex_linear(layer, x):
    from backend.args import args
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.model_specific.krea.krea_batch_policy import batch_guard_active, optional_failed, try_readonly_optional
    if (not getattr(args, "experimental_complex_adapter_bypass", False)
            or not single_gpu_flag("remaining_experiments") or batch_guard_active()
            or optional_failed(_FEATURE) or type(x) is not torch.Tensor
            or not x.is_cuda or x.ndim not in (2, 3) or not x.is_contiguous()
            or x.dtype not in (torch.float16, torch.bfloat16)
            or not layer.weight_function or layer.bias_function
            or x.requires_grad or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(x.device.type)):
        return None
    from backend.operations import (ForgeOperations, _NATIVE_TORCH_LINEAR, _NATIVE_WEIGHTS_MANUAL_CAST,
                                    main_stream_worker, weights_manual_cast)
    from backend.sampling.invariant_cache import (
        cache_dependencies_safe, cached_complex_adapter_group, drop_complex_adapter_group)
    from backend.quant_ops import QuantizedTensor
    w = layer.weight
    if (not cache_dependencies_safe(layer) or F.linear is not _NATIVE_TORCH_LINEAR
            or weights_manual_cast is not _NATIVE_WEIGHTS_MANUAL_CAST
            or getattr(layer, "forge_force_cast_weights", False)
            or getattr(layer, "weight_scale", None) is not None
            or getattr(layer, "input_scale", None) is not None
            or w is None or w.ndim != 2 or x.shape[-1] != w.shape[1]
            or w.device.type not in ("cpu", "cuda") or w.is_cuda and w.device != x.device):
        return None
    # Do not approximate quantized merging or change its activation
    # quantization regime. The existing mixed-linear path remains intact.
    if (isinstance(w, QuantizedTensor) or type(layer) is not ForgeOperations.Linear
            or getattr(layer.forward, "__func__", None) is not ForgeOperations.Linear._forge_native_forward):
        return None
    if not layer.parameters_manual_cast and w.device != x.device:
        return None
    bias = layer.bias
    if bias is not None and (type(bias) not in (torch.Tensor, torch.nn.Parameter)
            or bias.shape != (layer.out_features,) or bias.dtype != x.dtype
            or bias.device.type not in ("cpu", "cuda") or bias.is_cuda and bias.device != x.device
            or not layer.parameters_manual_cast and bias.device != x.device):
        return None
    if (type(w) not in (torch.Tensor, torch.nn.Parameter) or w.dtype != x.dtype
            or w.requires_grad or not w.is_contiguous()):
        return None
    n, k = tuple(w.shape)
    rows = x.numel() // k
    if not rows or n * k * 4 < 16 * MIB:
        return None
    plans = _plans(layer)
    if plans is None or any(plan[2] == 0 for plan in plans):
        # The legacy callback remains authoritative, even for zero-strength
        # or non-finite adapter tensors.
        return None
    scratch = [workspace_bytes(plan, rows, n, k) for plan in plans]
    if any(size is None for size in scratch):
        return None
    # Bound FP32 input, delta and factor temporaries; leave the native base
    # output and possible weight transfer enough headroom as well.
    need = 4 * rows * (k + 2 * n) + rows * n * x.element_size() + max(scratch)
    if need > min(64 * MIB, n * k * 4):
        return None
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    if cuda_free_bytes(x.device) < need + w.numel() * x.element_size() + 512 * MIB:
        drop_complex_adapter_group(layer)
        return None
    from backend.performance import record_region

    def run():
        prepared = cached_complex_adapter_group(
            layer, x, plans, sum(prepared_bytes(plan, n, k) for plan in plans),
            lambda: tuple(prepare_factors(plan, x.device) for plan in plans))
        if prepared is None:
            # No cache owner/room: do not rebuild all factors on every step.
            return None
        if layer.parameters_manual_cast:
            base, bias, signal = weights_manual_cast(layer, x, skip_weight_functions=True)
        else:
            base, bias, signal = layer.weight, layer.bias, None
        with main_stream_worker(base, bias, signal), record_region("forge::complex_adapter_bypass"):
            result = F.linear(x, base, bias)
        if layer.parameters_manual_cast:
            # The exact native dense GEMM has completed submission. A
            # staged base can be recycled only after its consumer event.
            from backend.memory.transfer.weight_prefetch import mark_native_prefetch_consumed
            mark_native_prefetch_consumed(layer)
        del base, bias, signal
        source = x.float()
        for plan, factors in zip(plans, prepared):
            delta = apply_prepared_delta(source, plan[0], factors).mul_(plan[2]).to(result.dtype)
            result.add_(delta)
            del delta
        return result

    return try_readonly_optional(run, feature=_FEATURE,
                                 cleanup = lambda: drop_complex_adapter_group(layer))
