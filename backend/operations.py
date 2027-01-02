# Copyright (C) 2024 Forge - Establish the Structures
# Copyright (C) 2025 ComfyUI - where Optimization is Stolen
# Copyright (C) 2026 Haoming02 - Burnt the Kitchen

import contextlib
import inspect
import time
from functools import lru_cache
from typing import Callable, Union

import torch

from backend import memory_management, stream, utils
from backend.args import args, dynamic_args
from backend.ops.lora import activation_space_lora_patches, apply_activation_space_lora, linear_activation_lora
from backend.weight_prefetch import take_prefetched_weight, mark_native_gguf_prefetch_consumed
from backend.memory.residency.runtime_residency import begin_transfer
from backend.performance import record_region, record_module_region
from backend.performance_profile import feature_value
from backend.transfer_ownership import ensure_transfer_healthy, quarantine, synchronize_owned


def gqa_repeat_factor(query_heads: int, key_heads: int, value_heads: int) -> int:
    assert key_heads == value_heads
    if query_heads == key_heads:
        return 1
    assert query_heads % key_heads == 0
    return query_heads // key_heads


def repeat_kv_for_gqa(k: torch.Tensor, v: torch.Tensor, query_heads: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    n_rep = gqa_repeat_factor(query_heads, k.shape[head_dim], v.shape[head_dim])
    if n_rep > 1:
        k = k.repeat_interleave(n_rep, dim=head_dim)
        v = v.repeat_interleave(n_rep, dim=head_dim)
    return k, v


def match_attention_dtypes(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not memory_management.attention_dtype_alignment_enabled():
        return q, k, v
    if q.dtype == k.dtype == v.dtype:
        return q, k, v

    low_precision_dtypes = (torch.float16, torch.bfloat16)
    if v.dtype in low_precision_dtypes:
        target_dtype = v.dtype
    elif q.dtype in low_precision_dtypes:
        target_dtype = q.dtype
    elif k.dtype in low_precision_dtypes:
        target_dtype = k.dtype
    else:
        target_dtype = torch.float32 if torch.float32 in (q.dtype, k.dtype, v.dtype) else q.dtype
    return tuple(t if t.dtype == target_dtype else t.to(target_dtype) for t in (q, k, v))


def _attention_dtype_hint(error: RuntimeError) -> RuntimeError:
    message = str(error)
    lowered = message.lower()
    if "dtype" in lowered and all(term in lowered for term in ("query", "key", "value")):
        from backend.memory_errors import memory_error_kind
        if memory_error_kind(error) is None:
            return RuntimeError(message + " Enable Settings > Miscellaneous > Enable mixed-dtype attention alignment to convert mismatched Q/K/V dtypes.")
    # Keep the original allocator/context exception type for recovery owners.
    return error


SDPA_BACKEND_PRIORITY = None
SDPA_CONTIGUOUS_THRESHOLD = None
_SDPA_CONTIGUOUS_DEVICE = None


@lru_cache(maxsize=16)
def _sdpa_contiguous_threshold(device):
    props = torch.cuda.get_device_properties(device)
    return getattr(props, "L2_cache_size", None) if getattr(props, "gcnArchName", "").split(":")[0] == "gfx1151" else None


try:
    if torch.cuda.is_available():
        from torch.nn.attention import SDPBackend, sdpa_kernel as sdpa_kernel

        if "set_priority" in inspect.signature(sdpa_kernel).parameters:
            SDPA_BACKEND_PRIORITY = [
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.CUDNN_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.MATH,
            ]
            if memory_management.is_amd():
                _SDPA_CONTIGUOUS_DEVICE = memory_management.get_torch_device()
                SDPA_CONTIGUOUS_THRESHOLD = _sdpa_contiguous_threshold(_SDPA_CONTIGUOUS_DEVICE)
except Exception:
    SDPA_BACKEND_PRIORITY = None


def scaled_dot_product_attention(q, k, v, *args, **kwargs):
    """Shared exact SDPA dispatch; parallel devices keep PyTorch's own policy."""
    q, k, v = match_attention_dtypes(q, k, v)
    attn_mask = args[0] if len(args) > 0 else kwargs.get("attn_mask")
    scope = contextlib.nullcontext()
    if q.device.type == "cuda":
        from backend.attention_policy import sdpa_dispatch_scope
        threshold = SDPA_CONTIGUOUS_THRESHOLD
        if SDPA_BACKEND_PRIORITY is not None and torch.version.hip and q.device != _SDPA_CONTIGUOUS_DEVICE:
            threshold = _sdpa_contiguous_threshold(q.device)
        if threshold and sum(t.shape[-2] * t.shape[-1] for t in (k, v)) * k.element_size() > threshold:
            k, v = k.contiguous(), v.contiguous()
        scope = sdpa_dispatch_scope(SDPA_BACKEND_PRIORITY, set_priority=True)
    with scope:
        if kwargs.get("enable_gqa", False) and attn_mask is not None:
            if q.shape[-3] == k.shape[-3] == v.shape[-3]:
                # Equal head counts need no grouped backend, including on CPU.
                kwargs["enable_gqa"] = False
            else:
                from backend.attention_policy import native_gqa_backend, try_masked_gqa
                dropout_p = args[1] if len(args) > 1 else kwargs.get("dropout_p", 0.0)
                is_causal = args[2] if len(args) > 2 else kwargs.get("is_causal", False)
                # Keep the original modern-SDPA admission; do not add a
                # forced cuDNN route to optional denoiser GQA or older Torch.
                native = (SDPA_BACKEND_PRIORITY is not None and q.device.type == "cuda"
                          and torch.version.cuda and not torch.version.hip
                          and native_gqa_backend(q, k, v, attn_mask, dropout_p=dropout_p,
                                                 is_causal=is_causal, cudnn=True) is not None)
                if not native:
                    grouped = try_masked_gqa(q, k, v, attn_mask, args, kwargs)
                    if grouped is not None:
                        return grouped
                    k, v = repeat_kv_for_gqa(k, v, q.shape[-3], -3)
                    kwargs["enable_gqa"] = False
        try:
            return torch.nn.functional.scaled_dot_product_attention(q, k, v, *args, **kwargs)
        except RuntimeError as error:
            hinted = _attention_dtype_hint(error)
            if hinted is error:
                raise
            raise hinted from error


# region Cast


def aimdo_mapping_active(layer, device=None, dtype=None) -> bool:
    """Check mapping admission for the actual consumer, not just registration."""
    if getattr(layer, "_aimdo_entry", None) is None:
        return False
    from backend import aimdo_runtime
    return aimdo_runtime.is_managed(layer, device, dtype)


def get_weight_and_bias(layer: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """Forge-Specific Function for on-the-fly LoRA"""

    weight: torch.Tensor = getattr(layer, "weight", None)
    weight_functions: list[Callable] = getattr(layer, "weight_function", [])
    if weight is not None and weight_functions:
        weight = weight.clone()
        for f in weight_functions:
            weight = f(weight)

    bias: torch.Tensor = getattr(layer, "bias", None)
    bias_functions: list[Callable] = getattr(layer, "bias_function", [])
    if bias is not None and bias_functions:
        bias = bias.clone()
        for f in bias_functions:
            bias = f(bias)

    return weight, bias


def weights_manual_cast(
    layer: Union[torch.nn.Module, "ForgeWeights"],
    x: torch.Tensor = None,
    *,
    dtype: torch.dtype = None,
    device: torch.device = None,
    bias_dtype: torch.dtype = None,
    weight_fn: Callable = None,
    bias_fn: Callable = None,
    skip_weight_dtype: bool = False,
    skip_bias_dtype: bool = False,
    skip_weight_functions: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, tuple]:
    """
    Cast layer to input dtype/device
    * Reference: https://github.com/Comfy-Org/ComfyUI/blob/v0.16.4/comfy/ops.py#L210
    """

    ensure_transfer_healthy()
    if x is not None:
        target_dtype, target_device = x.dtype, x.device
    else:
        target_dtype, target_device = dtype, device

    non_blocking = memory_management.device_supports_non_blocking(target_device)
    weight, bias = None, None

    fp8_scale = getattr(layer, "weight_scale", None)
    weight_has_function: bool = (len(layer.weight_function) > 0 and not skip_weight_functions) or weight_fn is not None or fp8_scale is not None
    bias_has_function: bool = len(layer.bias_function) > 0 or bias_fn is not None

    weight_args = dict(device=target_device, dtype=dtype or target_dtype, non_blocking=non_blocking)
    if skip_weight_dtype or weight_has_function:
        weight_args.pop("dtype")

    bias_args = dict(device=target_device, dtype=bias_dtype or target_dtype, non_blocking=non_blocking)
    if skip_bias_dtype or bias_has_function:
        bias_args.pop("dtype")

    # Skipping the callbacks is legal only after the caller has validated
    # the complete activation-space chain. Prefetch must transfer the base,
    # never a reconstructed dense weight or a custom weight transform.
    if layer.weight is not None and not weight_has_function and not bias_has_function and fp8_scale is None:
        weight = take_prefetched_weight(layer, layer.weight, target_device, weight_args.get("dtype"))
        if (weight is None and target_device.type == "cuda" and layer.weight.device.type == "cpu"
                and getattr(layer, "_forge_demand_pin", False)):
            from backend.memory.transfer.deferred_pins import ensure_demand_pin
            ensure_demand_pin(layer)

    # AIMDO owns this CPU-offloaded native weight through a VBAR slot. A valid
    # mapped page is reused directly; evicted/changed pages are repopulated by
    # the residency manager, and fault/allocation failures leave this branch
    # returning None so the ordinary transfer path below remains authoritative.
    if (weight is None and target_device.type == "cuda"
            and layer.weight is not None and layer.weight.device.type == "cpu"
            and not weight_has_function and not bias_has_function
            and not getattr(layer, "weight_function", None)
            and not getattr(layer, "bias_function", None)
            and not torch.is_grad_enabled()
            and (x is None or not x.requires_grad)
            and getattr(layer, "_aimdo_entry", None) is not None
            and weight_args.get("dtype") in (None, layer.weight.dtype)
            and (layer.bias is None or bias_args.get("dtype") in (None, layer.bias.dtype))):
        from backend import aimdo_runtime
        lease = aimdo_runtime.acquire(layer, target_device,
                                      weight_args.get("dtype"), bias_args.get("dtype"))
        if lease is not None:
            weight, bias = lease.weight, lease.bias
            return weight, bias, (None, weight, bias, lease)

    needs_offload_transfer = (
        weight is None and layer.weight is not None and layer.weight.device != target_device
        or layer.bias is not None and layer.bias.device != target_device
    )
    if (needs_offload_transfer and target_device.type == "cuda" and getattr(args, "aimdo", False)
            and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()):
        from backend import aimdo_runtime
        if aimdo_runtime.enabled(target_device):
            from backend.memory.pressure.native_pressure import required_bytes
            required = sum(required_bytes(source, cast_args.get("dtype"))
                           for source, cast_args, mapped in ((layer.weight, weight_args, weight),
                                                            (layer.bias, bias_args, bias))
                           if source is not None and mapped is None and source.device != target_device)
            deficit = required - memory_management.get_free_memory(target_device)
            if deficit > 0:
                aimdo_runtime.reclaim(target_device, deficit)
    if (needs_offload_transfer and target_device.type == "cuda" and feature_value(args, "experimental_memory_optimizations")
            and weight is None and layer.weight is not None and layer.weight.device.type == "cpu"
            and not weight_has_function and not bias_has_function):
        from backend.memory.pressure.native_pressure import required_bytes, relieve
        relieve(target_device, required_bytes(layer.weight, weight_args.get("dtype")))
    if needs_offload_transfer and stream.should_use_stream():
        offload_stream = memory_management.get_offload_stream(target_device)
        context = stream.stream_context()(offload_stream) if offload_stream is not None else None
    else:
        offload_stream = None
        context = None

    weight_a = bias_a = None
    try:
        residency_ticket = None
        if layer.weight is not None and weight is None:
            region = "forge::weight_transfer" if layer.weight.device != target_device else "forge::weight_prepare"
            with record_module_region(region, layer, "weight"):
                ticket = None
                if (layer.weight.device.type == "cpu" and target_device.type == "cuda"
                        and not weight_has_function and not bias_has_function
                        and (not layer.weight_function or skip_weight_functions) and not layer.bias_function
                        and weight_args.get("dtype") in (None, layer.weight.dtype)):
                    ticket = begin_transfer(layer, target_device, offload_stream if context is not None else None)
                weight = memory_management.cast_to(
                    layer.weight,
                    **weight_args,
                    copy = weight_has_function,
                    context = context if layer.weight.device != target_device else None,
                )
                if ticket is not None:
                    ticket.finish()
                    residency_ticket = ticket

        if layer.bias is not None:
            region = "forge::weight_transfer" if layer.bias.device != target_device else "forge::weight_prepare"
            with record_module_region(region, layer, "bias"):
                bias = memory_management.cast_to(
                    layer.bias,
                    **bias_args,
                    copy = bias_has_function,
                    context = context if layer.bias.device != target_device else None,
                )

        if offload_stream is not None:
            consumer = torch.cuda.current_stream(target_device) if residency_ticket is not None else None
            wait_start = residency_ticket.begin_wait(consumer) if residency_ticket is not None else None
            memory_management.sync_stream(target_device, offload_stream)
            if residency_ticket is not None:
                residency_ticket.accept(wait_start, consumer)
        elif residency_ticket is not None:
            residency_ticket.accept()

        weight_a = weight
        bias_a = bias

        if weight_has_function:
            if isinstance(weight, QuantizedTensor):
                weight = weight.dequantize()
            if fp8_scale is not None and weight.dtype in memory_management.FLOAT8_TYPES:
                scale = fp8_scale.to(device=weight.device, dtype=target_dtype or torch.float32)
                weight = weight.to(dtype=target_dtype or torch.float32) * scale
            if weight_fn is not None:
                weight = weight_fn(weight)
            if not skip_weight_dtype:
                weight = weight.to(dtype=target_dtype)
            if not skip_weight_functions:
                for f in layer.weight_function:
                    weight = f(weight)

        if bias_has_function:
            if bias_fn is not None:
                bias = bias_fn(bias)
            if not skip_bias_dtype:
                bias = bias.to(dtype=target_dtype)
            for f in layer.bias_function:
                bias = f(bias)

        return weight, bias, (offload_stream, weight_a, bias_a)
    except BaseException as error:
        # If bias allocation, a wait, or a weight callback fails before the
        # worker context starts, it still owns any already submitted copy.
        if target_device.type == "cuda":
            from backend.memory_errors import fatal_cuda_error
            owners = (layer.weight, layer.bias, weight, bias, weight_a, bias_a)
            if fatal_cuda_error(error):
                quarantine((owners, offload_stream), error, "Manual cast CUDA context failure")
            if offload_stream is not None:
                synchronize_owned(offload_stream, owners, "Failed manual weight cast")
                try:
                    consumer = memory_management.current_stream(target_device)
                except BaseException as stream_error:
                    quarantine((owners, offload_stream), stream_error, "Failed manual cast consumer lookup")
                synchronize_owned(consumer, owners, "Failed manual cast consumer drain")
        raise


_NATIVE_WEIGHTS_MANUAL_CAST = weights_manual_cast
_NATIVE_TORCH_LINEAR = torch.nn.functional.linear


def main_stream_worker(weight, bias, offload_stream: tuple[torch.Stream, torch.Tensor, torch.Tensor]):
    if isinstance(offload_stream, tuple):
        stream = offload_stream[0] if offload_stream else None
        lease = offload_stream[3] if len(offload_stream) > 3 else None
    else:
        stream = offload_stream
        lease = None
    if stream is None and lease is None:
        return contextlib.nullcontext()
    return _main_stream_worker_offload(weight, bias, offload_stream)


@contextlib.contextmanager
def _main_stream_worker_offload(weight, bias, offload_stream):
    if isinstance(offload_stream, tuple) and offload_stream:
        stream = offload_stream[0]
        weight_a = offload_stream[1] if len(offload_stream) > 1 else None
        bias_a = offload_stream[2] if len(offload_stream) > 2 else None
        lease = offload_stream[3] if len(offload_stream) > 3 else None
    else:
        stream, weight_a, bias_a, lease = offload_stream, None, None, None
    fatal = False
    try:
        yield
    except BaseException as error:
        from backend.memory_errors import fatal_cuda_error
        fatal = fatal_cuda_error(error)
        if fatal:
            quarantine((weight, bias, weight_a, bias_a, stream, lease), error,
                       "Manual weight consumer failed")
        raise
    finally:
        if not fatal:
            if stream is not None:
                source = weight_a if weight_a is not None else bias_a
                if source is not None:
                    with record_region("forge::weight_transfer_wait"):
                        try:
                            stream.wait_stream(memory_management.current_stream(source.device))
                        except BaseException as error:
                            quarantine((weight, bias, weight_a, bias_a, stream, lease),
                                       error, "Ordinary offload consumer handoff")
            if lease is not None:
                from backend import aimdo_runtime
                aimdo_runtime.release(lease)


current_device: torch.device = None
current_dtype: torch.dtype = None
current_manual_cast_enabled: bool = False


# region Forge OPs


class ForgeWeights:
    parameters_manual_cast = False
    weight_function = []
    bias_function = []


class ForgeOperations:
    class Linear(torch.nn.Linear, ForgeWeights):
        def __init__(self, *args, **kwargs):
            kwargs["device"] = current_device
            kwargs["dtype"] = current_dtype
            super().__init__(*args, **kwargs)
            self.parameters_manual_cast = current_manual_cast_enabled

        def reset_parameters(self):
            return None

        def forward(self, x):
            aimdo_managed = aimdo_mapping_active(self, x.device, x.dtype)
            if self.weight_function and getattr(args, "experimental_complex_adapter_bypass", False):
                from backend.adapters.fusion.complex_adapter_bypass import try_complex_linear
                result = try_complex_linear(self, x)
                if result is not None:
                    return result
            native = False
            activation_loras = None
            if self.weight_function and feature_value(args, "activation_space_lora"):
                from backend.sampling.invariant_cache import cache_dependencies_safe
                native = (type(self) in (ForgeOperations.Linear, ForgeOperationsFP8.Linear)
                          and torch.nn.functional.linear is _NATIVE_TORCH_LINEAR
                          and weights_manual_cast is _NATIVE_WEIGHTS_MANUAL_CAST
                          and not torch.is_grad_enabled() and cache_dependencies_safe(self))
                activation_loras = linear_activation_lora(self, allow_low_vram=native
                        and not getattr(self, "forge_force_cast_weights", False))
            if not aimdo_managed and self.parameters_manual_cast and feature_value(args, "experimental_memory_optimizations"):
                from backend.memory.transfer.file_backed_projection import try_file_backed_projection
                streamed = try_file_backed_projection(self, x)
                if streamed is not None:
                    return streamed
            if not aimdo_managed and self.parameters_manual_cast and feature_value(args, "remaining_experiments"):
                from backend.memory.transfer.ordinary_transfer import try_pooled_dense_linear
                pooled = try_pooled_dense_linear(self, x, allow_lora=activation_loras is not None and native)
                if pooled is not None:
                    return apply_activation_space_lora(pooled, x, activation_loras, owned_output=native)
            if self.parameters_manual_cast:
                weight, bias, signal = weights_manual_cast(self, x, skip_weight_functions=activation_loras is not None)
                with main_stream_worker(weight, bias, signal):
                    with record_module_region("forge::linear", self, "compute"):
                        output = torch.nn.functional.linear(x, weight, bias)
            else:
                if activation_loras is None:
                    weight, bias = get_weight_and_bias(self)
                else:
                    weight, bias = self.weight, self.bias
                with record_module_region("forge::linear", self, "compute"):
                    output = torch.nn.functional.linear(x, weight, bias)
            if activation_loras is not None:
                output = apply_activation_space_lora(output, x, activation_loras, owned_output=native)
            if (feature_value(args, "reuse_prefetch_buffers") and type(self) is ForgeOperations.Linear
                    and getattr(self.forward, "__func__", None) is ForgeOperations.Linear._forge_native_forward
                    and weights_manual_cast is _NATIVE_WEIGHTS_MANUAL_CAST
                    and torch.nn.functional.linear is _NATIVE_TORCH_LINEAR
                    and self.parameters_manual_cast and not self.training and not torch.is_grad_enabled()
                    and (not self.weight_function or activation_loras is not None and native) and not self.bias_function
                    and not any(name in vars(self) for name in ("forward", "_forward", "_call_impl"))
                    and not self._forward_hooks and not self._forward_pre_hooks
                    and not torch.nn.modules.module._global_forward_hooks
                    and not torch.nn.modules.module._global_forward_pre_hooks):
                from backend.weight_prefetch import mark_native_prefetch_consumed
                mark_native_prefetch_consumed(self)
            return output

        _forge_native_forward = forward

    class Conv1d(torch.nn.Conv1d, ForgeWeights):

        def __init__(self, *args, **kwargs):
            kwargs["device"] = current_device
            kwargs["dtype"] = current_dtype
            super().__init__(*args, **kwargs)
            self.parameters_manual_cast = current_manual_cast_enabled

        def reset_parameters(self):
            return None

        def forward(self, x):
            if self.parameters_manual_cast:
                weight, bias, signal = weights_manual_cast(self, x)
                with main_stream_worker(weight, bias, signal):
                    return self._conv_forward(x, weight, bias)
            else:
                weight, bias = get_weight_and_bias(self)
                return super()._conv_forward(x, weight, bias)

    class Conv2d(torch.nn.Conv2d, ForgeWeights):

        def __init__(self, *args, **kwargs):
            kwargs["device"] = current_device
            kwargs["dtype"] = current_dtype
            super().__init__(*args, **kwargs)
            self.parameters_manual_cast = current_manual_cast_enabled

        def reset_parameters(self):
            return None

        def forward(self, x):
            if self.parameters_manual_cast:
                weight, bias, signal = weights_manual_cast(self, x)
                with main_stream_worker(weight, bias, signal):
                    return self._conv_forward(x, weight, bias)
            else:
                weight, bias = get_weight_and_bias(self)
                return super()._conv_forward(x, weight, bias)

    class Conv3d(torch.nn.Conv3d, ForgeWeights):

        def __init__(self, *args, **kwargs):
            kwargs["device"] = current_device
            kwargs["dtype"] = current_dtype
            super().__init__(*args, **kwargs)
            self.parameters_manual_cast = current_manual_cast_enabled

        def reset_parameters(self):
            return None

        def _conv_forward(self, input, weight, bias, autopad=None, *args, **kwargs):
            if autopad == "causal_zero":
                if input.ndim == 5 and input.shape[2] == 1 and self.padding[0] == 0 and self.padding_mode == "zeros":
                    return torch.nn.functional.conv2d(input.squeeze(2), weight[:, :, -1], bias, self.stride[1:], self.padding[1:], self.dilation[1:], self.groups).unsqueeze(2)
                weight = weight[:, :, -input.shape[2] :, :, :]
            if memory_management.NVIDIA_CONV3D_WORKAROUND and weight.dtype in (torch.float16, torch.bfloat16):
                out = torch.cudnn_convolution(input, weight, self.padding, self.stride, self.dilation, self.groups, benchmark=False, deterministic=False, allow_tf32=True)
                if bias is not None:
                    out += bias.reshape((1, -1) + (1,) * (out.ndim - 2))
                return out
            else:
                return super()._conv_forward(input, weight, bias, *args, **kwargs)

        def forward(self, x, *, autopad=None):
            if self.parameters_manual_cast or autopad is not None:
                weight, bias, signal = weights_manual_cast(self, x)
                with main_stream_worker(weight, bias, signal):
                    return self._conv_forward(x, weight, bias, autopad)
            else:
                weight, bias = get_weight_and_bias(self)
                return super()._conv_forward(x, weight, bias)

    class GroupNorm(torch.nn.GroupNorm, ForgeWeights):

        def __init__(self, *args, **kwargs):
            kwargs["device"] = current_device
            kwargs["dtype"] = current_dtype
            super().__init__(*args, **kwargs)
            self.parameters_manual_cast = current_manual_cast_enabled

        def reset_parameters(self):
            return None

        def forward(self, x):
            if self.parameters_manual_cast:
                weight, bias, signal = weights_manual_cast(self, x)
                with main_stream_worker(weight, bias, signal):
                    return torch.nn.functional.group_norm(x, self.num_groups, weight, bias, self.eps)
            else:
                return super().forward(x)

    class LayerNorm(torch.nn.LayerNorm, ForgeWeights):

        def __init__(self, *args, **kwargs):
            kwargs["device"] = current_device
            kwargs["dtype"] = current_dtype
            super().__init__(*args, **kwargs)
            self.parameters_manual_cast = current_manual_cast_enabled

        def reset_parameters(self):
            return None

        def forward(self, x):
            if self.parameters_manual_cast:
                weight, bias, signal = weights_manual_cast(self, x)
                with main_stream_worker(weight, bias, signal):
                    return torch.nn.functional.layer_norm(x, self.normalized_shape, weight, bias, self.eps)
            else:
                return super().forward(x)

        _forge_native_forward = forward

    class RMSNorm(torch.nn.RMSNorm, ForgeWeights):

        def __init__(self, *args, add=False, **kwargs):
            kwargs["device"] = current_device
            kwargs["dtype"] = current_dtype
            super().__init__(*args, **kwargs)
            self.parameters_manual_cast = current_manual_cast_enabled
            self.bias = None
            self.add = add  # used by llama.py

        def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
            if prefix + "scale" in state_dict:  # Flux
                state_dict[prefix + "weight"] = state_dict.pop(prefix + "scale")
            super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

        def reset_parameters(self):
            self.bias = None
            return None

        def forward(self, x):
            if self.parameters_manual_cast:
                weight, bias, signal = weights_manual_cast(self, x)
                with main_stream_worker(weight, bias, signal):
                    return torch.nn.functional.rms_norm(x, self.normalized_shape, (weight + 1.0) if self.add else weight, self.eps)
            elif self.add:
                return torch.nn.functional.rms_norm(x, self.normalized_shape, self.weight + 1.0, self.eps)
            else:
                return super().forward(x)

        _forge_native_forward = forward

    class Embedding(torch.nn.Embedding, ForgeWeights):

        def __init__(self, *args, **kwargs):
            kwargs["device"] = current_device
            super().__init__(*args, **kwargs)
            self.parameters_manual_cast = current_manual_cast_enabled
            self.out_dtype = None
            self.bias = None

        def reset_parameters(self):
            self.bias = None
            return None

        def forward(self, x):
            if self.parameters_manual_cast:
                from backend.quantization.layouts.embedding_rows import try_dense_embedding_rows
                selected = try_dense_embedding_rows(self, x)
                if selected is not None:
                    return selected.to(dtype=self.out_dtype)
                weight, bias, signal = weights_manual_cast(self, device=x.device, dtype=self.out_dtype, skip_weight_dtype=self.out_dtype is None or not self.weight_function, skip_bias_dtype=True)
                with main_stream_worker(weight, bias, signal):
                    return torch.nn.functional.embedding(x, weight, self.padding_idx, self.max_norm, self.norm_type, self.scale_grad_by_freq, self.sparse).to(dtype=self.out_dtype)
            else:
                return super().forward(x)

        _forge_native_forward = forward


# region GGUF


from backend.operations_gguf import (can_use_llamacpp_cuda_linear, dequantize_tensor,
    try_llamacpp_cuda_embedding, try_llamacpp_cuda_linear, try_cpu_gguf_embedding,
    chunked_gguf_linear_candidate, chunked_gguf_linear_eligible, packed_transfer_pressure, try_chunked_gguf_linear,
    gguf_allocation_oom,
    fused_gguf_linear_candidate, try_fused_gguf_linear, try_packed_linear_with_recovery)


def _gguf_nvfp4_to_tensorcore(weight, device, dtype):
    from backend.float import to_blocked
    from backend.operations_mixed_precision import QuantizedTensor
    from backend.quant_ops import TensorCoreNVFP4Layout
    from modules_forge.packages.gguf import quants

    if getattr(weight, "gguf_cls", None) is not quants.NVFP4:
        return None

    rows, columns = weight.shape
    if rows % 128 != 0 or columns % 64 != 0:
        return None

    blocks = weight.data.to(device=device).contiguous().reshape(rows, columns // 64, 36)
    packed = blocks[..., 4:].reshape(rows, columns // 64, 4, 8)
    nibbles = torch.cat((packed & 0xF, packed >> 4), dim=-1)
    qdata = ((nibbles[..., ::2] << 4) | nibbles[..., 1::2]).reshape(rows, columns // 2).contiguous()

    scale_codes = blocks[..., :4].reshape(rows, columns // 16)
    scale_codes = torch.where(scale_codes == 0x7F, 0, scale_codes).to(torch.uint8).contiguous()
    block_scale = to_blocked(scale_codes.view(torch.float8_e4m3fn), flatten=False)
    scale = torch.ones((), device=device, dtype=torch.float32)
    params = TensorCoreNVFP4Layout.Params(
        scale=scale,
        orig_dtype=dtype,
        orig_shape=(rows, columns),
        block_scale=block_scale,
    )
    return QuantizedTensor(qdata, "TensorCoreNVFP4Layout", params)


class ForgeOperationsGGUF(ForgeOperations):
    class Linear(torch.nn.Module, ForgeWeights):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self._initial_device = current_device
            self._computation_dtype = current_dtype if current_dtype in (torch.float16, torch.bfloat16) else torch.float16
            self.weight = None
            self.bias = None

        def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
            if prefix + "weight" in state_dict:
                weight = state_dict[prefix + "weight"].to(device=self._initial_device)
                weight.computation_dtype = self._computation_dtype
                if memory_management.supports_nvfp4_compute(memory_management.get_torch_device()):
                    quantized_weight = _gguf_nvfp4_to_tensorcore(weight, weight.device, self._computation_dtype)
                    if quantized_weight is not None:
                        weight = quantized_weight
                self.weight = utils.tensor2parameter(weight)
            if prefix + "bias" in state_dict:
                self.bias = utils.tensor2parameter(state_dict[prefix + "bias"].to(device=self._initial_device))
                self.bias.computation_dtype = self._computation_dtype
            self._initial_device = None

        def _apply(self, fn, recurse=True):
            for k, p in self.named_parameters(recurse=False, remove_duplicate=True):
                setattr(self, k, utils.tensor2parameter(fn(p)))
            return self

        def forward(self, x):
            if self.bias is not None and self.bias.dtype != x.dtype:
                self.bias = utils.tensor2parameter(dequantize_tensor(self.bias).to(x.dtype))
            if self.weight is not None and self.weight.dtype != x.dtype and getattr(self.weight, "gguf_cls", None) is None:
                self.weight = utils.tensor2parameter(self.weight.to(x.dtype))

            activation_loras = None
            if (feature_value(args, "activation_space_lora") and self.weight is not None and len(self.weight.shape) == 2
                    and not getattr(self, "forge_force_cast_weights", False)
                    and not isinstance(x, QuantizedTensor)):
                activation_loras = activation_space_lora_patches(
                    self.weight_function, self.bias_function, self.weight.shape[1], self.weight.shape[0],
                    allow_low_vram = type(self) is ForgeOperationsGGUF.Linear
                    and not torch.is_grad_enabled() and not self.training
                    and weights_manual_cast is _NATIVE_WEIGHTS_MANUAL_CAST
                    and torch.nn.functional.linear is _NATIVE_TORCH_LINEAR)
            base_only = not self.weight_function or activation_loras is not None

            if isinstance(self.weight, QuantizedTensor) and base_only and not self.bias_function and x.ndim >= 2:
                input_shape = x.shape
                input_reshaped = x.reshape(-1, input_shape[-1]) if x.ndim >= 3 else x
                quantized_input = QuantizedTensor.from_float(input_reshaped, self.weight._layout_cls)
                weight, bias, signal = weights_manual_cast(
                    self,
                    quantized_input,
                    skip_weight_dtype=True,
                    skip_bias_dtype=True,
                    skip_weight_functions = activation_loras is not None,
                )
                with main_stream_worker(weight, bias, signal):
                    output = torch.nn.functional.linear(quantized_input, weight, bias)
                if x.ndim >= 3:
                    output = output.reshape((*input_shape[:-1], self.weight.shape[0]))
                return apply_activation_space_lora(output, x, activation_loras)

            # Unknown wrappers and patched weights keep the legacy cast.
            bounded = False
            native_packed = False
            if getattr(self.weight, "gguf_cls", None) is not None and base_only and not self.bias_function:
                from backend.sampling.invariant_cache import cache_dependencies_safe
                bounded = (weights_manual_cast is _NATIVE_WEIGHTS_MANUAL_CAST
                           and torch.nn.functional.linear is _NATIVE_TORCH_LINEAR
                           and not getattr(self, "forge_force_cast_weights", False)
                           and chunked_gguf_linear_eligible(self.weight, x, self.bias)
                           and cache_dependencies_safe(self))
                native_packed = (can_use_llamacpp_cuda_linear(self.weight, x, self.bias)
                                 or fused_gguf_linear_candidate(self.weight, x, self.bias))
            mapped = (native_packed and getattr(self, "_aimdo_entry", None) is not None
                      and native_gguf_linear(self) and aimdo_mapping_active(self, x.device))
            if not native_packed and base_only and not self.bias_function:
                from backend.operations_gguf import try_reused_gguf_dense
                output = try_reused_gguf_dense(self, x)
                if output is not None:
                    return output
            if bounded and not mapped:
                transfer_pressure = packed_transfer_pressure(self.weight, x)
                if transfer_pressure or not native_packed and chunked_gguf_linear_candidate(self.weight, x, self.bias):
                    output = try_chunked_gguf_linear(self.weight, x, self.bias, after_oom=transfer_pressure)
                    if output is not None:
                        return apply_activation_space_lora(output, x, activation_loras)

            if native_packed or bounded:
                def run_prepared():
                    # Read-only packed kernels need no extra resident copy.
                    weight, bias, signal = weights_manual_cast(
                        self, x, weight_fn = None if bounded or mapped else lambda value: value,
                        skip_weight_dtype = True, skip_bias_dtype=True,
                        skip_weight_functions = activation_loras is not None
                    )
                    with main_stream_worker(weight, bias, signal):
                        leased = isinstance(signal, tuple) and len(signal) > 3 and signal[3] is not None
                        fast_output = try_packed_linear_with_recovery(
                            weight, x, bias, allow_chunked=not bounded and not leased,
                            on_native=lambda packed: mark_native_gguf_prefetch_consumed(self, packed))
                        if fast_output is not None:
                            return fast_output
                        # Mapped pages and staged canonical bytes cannot be
                        # baked in place. The legacy decoder gets a private
                        # wrapper and storage only on its actual fallback.
                        if leased or (bounded and not weight.baked
                                      and weight.device == self.weight.device
                                      and weight.data.data_ptr() == self.weight.data.data_ptr()):
                            weight = weight.copy_with_data(weight.data.clone())
                        with record_region("forge::gguf_dequantize_fallback"):
                            dense = dequantize_tensor(weight, input=x) if args.enable_triton_backend else dequantize_tensor(weight)
                        return torch.nn.functional.linear(x, dense, bias)

                try:
                    output = run_prepared()
                except RuntimeError as error:
                    if not bounded or not gguf_allocation_oom(error):
                        raise
                else:
                    return apply_activation_space_lora(output, x, activation_loras)

                # Cover transfer, native GEMM, baking and dense GEMM with
                # one recovery boundary. Failed temporaries are no longer
                # live; the original CPU source can be staged rowwise.
                memory_management.soft_empty_cache(force=True)
                output = try_chunked_gguf_linear(self.weight, x, self.bias, after_oom=True)
                if output is None:
                    raise torch.OutOfMemoryError("GGUF allocation failed and bounded source-row retry could not fit")
                return apply_activation_space_lora(output, x, activation_loras)

            weight_fn = (lambda weight: dequantize_tensor(weight, input=x)) if args.enable_triton_backend else dequantize_tensor
            weight, bias, signal = weights_manual_cast(self, x, weight_fn=weight_fn, skip_bias_dtype=True,
                                                       skip_weight_functions = activation_loras is not None)
            with main_stream_worker(weight, bias, signal):
                with record_region("forge::gguf_dequantized_linear"):
                    output = torch.nn.functional.linear(x, weight, bias)
            return apply_activation_space_lora(output, x, activation_loras)

    class Conv2d(torch.nn.Conv2d, ForgeWeights):
        def __init__(self, *args, **kwargs):
            kwargs["device"] = current_device
            kwargs["dtype"] = current_dtype
            super().__init__(*args, **kwargs)
            self._initial_device = current_device
            self._computation_dtype = current_dtype if current_dtype in (torch.float16, torch.bfloat16) else torch.float16
            self.weight = None
            self.bias = None

        def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
            if prefix + "weight" in state_dict:
                self.weight = utils.tensor2parameter(state_dict[prefix + "weight"].to(device=self._initial_device))
                self.weight.computation_dtype = self._computation_dtype
            if prefix + "bias" in state_dict:
                self.bias = utils.tensor2parameter(state_dict[prefix + "bias"].to(device=self._initial_device))
                self.bias.computation_dtype = self._computation_dtype
            self._initial_device = None

        def _apply(self, fn, recurse=True):
            for k, p in self.named_parameters(recurse=False, remove_duplicate=True):
                setattr(self, k, utils.tensor2parameter(fn(p)))
            return self

        def forward(self, x):
            if self.bias is not None and self.bias.dtype != x.dtype:
                self.bias = utils.tensor2parameter(dequantize_tensor(self.bias).to(x.dtype))
            if self.weight is not None and self.weight.dtype != x.dtype and getattr(self.weight, "gguf_cls", None) is None:
                self.weight = utils.tensor2parameter(self.weight.to(x.dtype))

            weight, bias, signal = weights_manual_cast(self, x, weight_fn=dequantize_tensor, skip_bias_dtype=True)
            with main_stream_worker(weight, bias, signal):
                return super()._conv_forward(x, weight, bias)

    class Embedding(torch.nn.Embedding, ForgeWeights):
        def __init__(self, *args, **kwargs):
            kwargs["device"] = current_device
            kwargs["dtype"] = current_dtype
            super().__init__(*args, **kwargs)
            self._initial_device = current_device
            self._computation_dtype = current_dtype if current_dtype in (torch.float16, torch.bfloat16) else torch.float16
            self.weight = None
            self.bias = None

            self._dtype = current_dtype

        def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
            if prefix + "weight" in state_dict:
                source = state_dict[prefix + "weight"]
                retained = getattr(source, "_forge_preserved_embedding_fp16", False)
                if retained and (self.max_norm is not None or self.scale_grad_by_freq or self.sparse):
                    source = source.dequantize_as_pytorch_parameter()
                    retained = False
                self.weight = utils.tensor2parameter(source.to(device=self._initial_device))
                self.weight.computation_dtype = torch.float16 if retained else self._computation_dtype
            self._initial_device = None

        def _apply(self, fn, recurse=True):
            for k, p in self.named_parameters(recurse=False, remove_duplicate=True):
                setattr(self, k, utils.tensor2parameter(fn(p)))
            return self

        def reset_parameters(self):
            self.bias = None
            return None

        def forward(self, x):
            if getattr(self.weight, "gguf_cls", None) is not None:
                selected = try_cpu_gguf_embedding(self, x)
                if selected is not None:
                    return selected
                if getattr(self.weight, "_forge_preserved_embedding_fp16", False):
                    # Patched/unsupported calls retain the eager dense
                    # semantics, including FP16 rounding before the cast.
                    weight, bias, signal = weights_manual_cast(self, x, weight_fn=dequantize_tensor,
                                                               skip_weight_dtype = True, skip_bias_dtype=True)
                    with main_stream_worker(weight, bias, signal):
                        return torch.nn.functional.embedding(x, weight, self.padding_idx, self.max_norm,
                                                             self.norm_type, self.scale_grad_by_freq, self.sparse).to(self._dtype)
                weight, bias, signal = weights_manual_cast(self, x, weight_fn=lambda value: value, skip_weight_dtype=True, skip_bias_dtype=True)
                with main_stream_worker(weight, bias, signal):
                    fast_output = try_llamacpp_cuda_embedding(weight, x, self._dtype)
                    if fast_output is not None:
                        return fast_output
                    dense = dequantize_tensor(weight)
                    o = torch.nn.functional.embedding(x, dense, self.padding_idx, self.max_norm, self.norm_type, self.scale_grad_by_freq, self.sparse)
                    return o.to(dtype=self._dtype)
            from backend.quantization.layouts.embedding_rows import try_dense_embedding_rows
            selected = try_dense_embedding_rows(self, x)
            if selected is not None:
                return selected.to(dtype=self._dtype)
            weight, bias, signal = weights_manual_cast(self, x, weight_fn=dequantize_tensor, skip_weight_dtype=True, skip_bias_dtype=True)
            with main_stream_worker(weight, bias, signal):
                o = torch.nn.functional.embedding(x, weight, self.padding_idx, self.max_norm, self.norm_type, self.scale_grad_by_freq, self.sparse)
                return o.to(dtype=self._dtype)

        _forge_native_forward = forward


# region fp8


from backend.operations_mixed_precision import (
    QuantizedTensor,
    TensorCoreFP8Layout,
    mixed_precision_ops,
)


def fp8_linear(self: torch.nn.Linear, input: torch.Tensor, *, skip_weight_functions=False):
    # https://github.com/Comfy-Org/ComfyUI/blob/v0.16.4/comfy/ops.py#L615
    dtype = self.weight.dtype
    if dtype is not torch.float8_e4m3fn:
        return None

    input_dtype = input.dtype
    input_shape = input.shape
    tensor_3d = input.ndim == 3

    if tensor_3d:
        input = input.reshape(-1, input_shape[2])

    if input.ndim != 2:
        return None

    scale_weight = torch.ones((), device=input.device, dtype=torch.float32)
    scale_input = torch.ones((), device=input.device, dtype=torch.float32)

    w, bias, signal = weights_manual_cast(self, input, dtype=dtype,
                                         skip_weight_functions = skip_weight_functions)

    with main_stream_worker(w, bias, signal):
        # A LoRA residual must read the original, unclamped activation.
        input = torch.clamp(input, min=-448, max=448) if skip_weight_functions else torch.clamp(input, min=-448, max=448, out=input)
        input_fp8 = input.to(dtype).contiguous()
        layout_params_input = TensorCoreFP8Layout.Params(scale=scale_input, orig_dtype=input_dtype, orig_shape=tuple(input_fp8.shape))
        quantized_input = QuantizedTensor(input_fp8, "TensorCoreFP8Layout", layout_params_input)

        layout_params_weight = TensorCoreFP8Layout.Params(scale=scale_weight, orig_dtype=input_dtype, orig_shape=tuple(w.shape))
        quantized_weight = QuantizedTensor(w, "TensorCoreFP8Layout", layout_params_weight)
        o = torch.nn.functional.linear(quantized_input, quantized_weight, bias)

    if tensor_3d:
        o = o.reshape((input_shape[0], input_shape[1], w.shape[0]))

    return o


class ForgeOperationsFP8(ForgeOperations):
    class Linear(ForgeOperations.Linear, ForgeWeights):
        def forward(self, x):
            loras = None
            if self.weight_function or self.bias_function:
                from backend.sampling.invariant_cache import cache_dependencies_safe
                from backend.single_gpu_fastpaths import single_gpu_flag
                if (type(self) is ForgeOperationsFP8.Linear and single_gpu_flag("activation_space_lora")
                        and type(x) is torch.Tensor and x.is_cuda and x.dtype in (torch.float16, torch.bfloat16)
                        and not torch.is_grad_enabled() and not torch.is_autocast_enabled(x.device.type)
                        and not torch.compiler.is_compiling() and not torch.cuda.is_current_stream_capturing()
                        and not getattr(self, "forge_force_cast_weights", False)
                        and getattr(self, "weight_scale", None) is None
                        and cache_dependencies_safe(self)):
                    loras = linear_activation_lora(self, allow_low_vram=True)
                if loras is None:
                    return super().forward(x)

            try:
                out = fp8_linear(self, x) if loras is None else fp8_linear(self, x, skip_weight_functions=True)
            except Exception as e:
                from backend.memory.aimdo.safety import AimdoOwnershipError
                if isinstance(e, AimdoOwnershipError) or memory_management.is_oom(e):
                    raise
                memory_management.logger.error(f"Error during fp8_fast: {e}")
            else:
                if out is not None:
                    return apply_activation_space_lora(out, x, loras, owned_output=True)

            return super().forward(x)


# region Tiled


class TiledOperations(ForgeOperations):
    class Conv2d(ForgeOperations.Conv2d):
        tile_size: int

        def __init__(self, *arg, **kwargs):
            super().__init__(*arg, **kwargs)
            self._3x1x1: bool = self.kernel_size == (3, 3) and self.stride == (1, 1) and self.padding == (1, 1)
            self.tile_size = args.tiled_conv2d

        @torch.inference_mode()
        def forward(self, x: torch.Tensor):
            if not self._3x1x1:
                return super().forward(x)

            B, C, H, W = x.shape

            if H <= self.tile_size and W <= self.tile_size:
                return super().forward(x)

            orig_forward = super().forward
            out_channels = self.out_channels if self.out_channels is not None else C

            out = torch.empty((B, out_channels, H, W), device=x.device, dtype=x.dtype, memory_format=torch.contiguous_format)
            non_blocking = memory_management.device_supports_non_blocking(x.device)

            for i in range(0, H, self.tile_size):
                i0 = max(i - 1, 0)
                i1 = min(i + self.tile_size + 1, H)
                pi = i - i0
                ph = min(self.tile_size, H - i)

                for j in range(0, W, self.tile_size):
                    j0 = max(j - 1, 0)
                    j1 = min(j + self.tile_size + 1, W)

                    tile = x[:, :, i0:i1, j0:j1]
                    tile_conv = orig_forward(tile)

                    pj = j - j0
                    pw = min(self.tile_size, W - j)

                    out[:, :, i : i + ph, j : j + pw].copy_(tile_conv[:, :, pi : pi + ph, pj : pj + pw], non_blocking=non_blocking)
                    del tile_conv

            return out


# region Pick OPs


def _get_disabled_quants(device):
    disabled = set()

    if not memory_management.supports_nvfp4_compute(device):
        disabled.add("nvfp4")
    if not memory_management.supports_mxfp8_compute(device):
        disabled.add("mxfp8")
    if not memory_management.supports_fp8_compute(device):
        disabled.add("float8_e4m3fn")
        disabled.add("float8_e5m2")
    if not memory_management.supports_int8_compute(device):
        disabled.add("int8_tensorwise")
        disabled.add("convrot_w4a4")
        disabled.add("asym_w4a8_int8")
        disabled.add("w6a8_int8")

    return disabled


@contextlib.contextmanager
def using_forge_operations(
    *,
    operations: "ForgeOperations" = None,
    device: torch.device = None,
    dtype: torch.dtype = None,
    manual_cast_enabled: bool = False,
    sd_dtype: torch.dtype = None,
    extra_dtype: str | dict = None,
    quant_compute_dtype: torch.dtype = None,
    quant_devices: tuple = (),
    sharded_quant_dispatch: bool = False,
):

    if extra_dtype is None and dtype == sd_dtype and memory_management.is_device_cpu(device):
        device = torch.device("meta")

    global current_device, current_dtype, current_manual_cast_enabled

    current_device, current_dtype, current_manual_cast_enabled = device, dtype, manual_cast_enabled

    if isinstance(extra_dtype, dict):
        # https://github.com/Comfy-Org/ComfyUI/blob/v0.16.4/comfy/ops.py#L950

        _device = memory_management.get_torch_device()
        _dtype = quant_compute_dtype or (torch.bfloat16 if memory_management.should_use_bf16(_device) else torch.float32)
        disabled = _get_disabled_quants(_device)
        device_disabled = {_device: set(disabled)}
        for quant_device in quant_devices:
            local_disabled = _get_disabled_quants(quant_device)
            device_disabled[quant_device] = local_disabled
            disabled.update(local_disabled)

        local_formats = {}
        if (sharded_quant_dispatch and quant_devices and args.experimental_performance
                and not args.disable_auto_performance and not args.deterministic
                and _dtype in (torch.float16, torch.bfloat16) and torch.version.cuda is not None):
            from backend.multi_gpu.quant_policy import eligible_formats
            from backend.quant_ops import ck
            if ck.registry.is_available("cuda"):
                for target, local_disabled in device_disabled.items():
                    if target.type == "cuda":
                        capability = torch.cuda.get_device_capability(target)
                        local_formats[str(target)] = eligible_formats(capability, local_disabled, cuda_available=True)

        _full: bool = extra_dtype.pop("TE", False)  # https://github.com/Comfy-Org/ComfyUI/blob/v0.16.4/comfy/sd1_clip.py#L114
        operations = mixed_precision_ops(quant_config=extra_dtype, compute_dtype=_dtype, full_precision_mm=_full,
                                         disabled = disabled, device_quant_formats=local_formats)

    if operations is None:
        if extra_dtype in ["gguf"]:
            operations = ForgeOperationsGGUF
        elif extra_dtype in ["vae"] and args.tiled_conv2d:
            memory_management.logger.info(f"Using TiledOperations ({args.tiled_conv2d}) for VAE")
            operations = TiledOperations
        elif dtype is torch.float8_e4m3fn and args.fast_fp8 and memory_management.supports_fp8_compute(memory_management.get_torch_device()) and all(memory_management.supports_fp8_compute(device) for device in quant_devices):
            operations = ForgeOperationsFP8
        else:
            operations = ForgeOperations

    if dynamic_args.ops is None:
        dynamic_args.ops = str(operations.__name__)

    op_names = ("Linear", "Conv1d", "Conv2d", "Conv3d", "GroupNorm", "LayerNorm", "RMSNorm", "Embedding")
    backups = {op_name: getattr(torch.nn, op_name) for op_name in op_names}

    try:
        for op_name in op_names:
            setattr(torch.nn, op_name, getattr(operations, op_name))

        yield

    finally:
        for op_name in op_names:
            setattr(torch.nn, op_name, backups[op_name])


from functools import wraps


@contextlib.contextmanager
def automatic_memory_management():
    memory_management.free_memory(memory_required=3 * 1024 * 1024 * 1024, device=memory_management.get_torch_device())

    module_list: list[torch.nn.Module] = []

    original_init = torch.nn.Module.__init__
    original_to = torch.nn.Module.to

    @wraps(original_init)
    def patched_init(self, *args, **kwargs):
        module_list.append(self)
        return original_init(self, *args, **kwargs)

    @wraps(original_to)
    def patched_to(self, *args, **kwargs):
        module_list.append(self)
        return original_to(self, *args, **kwargs)

    try:
        torch.nn.Module.__init__ = patched_init
        torch.nn.Module.to = patched_to
        yield
    finally:
        torch.nn.Module.__init__ = original_init
        torch.nn.Module.to = original_to

    start = time.perf_counter()
    module_list = set(module_list)

    for module in module_list:
        module.cpu()

    memory_management.soft_empty_cache(force=True)
    end = time.perf_counter()

    memory_management.logger.debug(f"Automatic Memory Management: {len(module_list)} Modules in {(end - start):.2f} seconds")

# Only these native forward implementations consume a VBAR view entirely
# inside main_stream_worker. Do not admit arbitrary backend.* subclasses.
_AIMDO_NATIVE_FORWARDS = {
    cls: (cls.forward, getattr(cls, "_conv_forward", None))
    for cls in (ForgeOperations.Linear, ForgeOperations.Conv1d, ForgeOperations.Conv2d,
                ForgeOperations.Conv3d, ForgeOperations.GroupNorm, ForgeOperations.LayerNorm,
                ForgeOperations.RMSNorm, ForgeOperations.Embedding, ForgeOperationsFP8.Linear)
}
_AIMDO_NATIVE_KERNELS = {
    name: getattr(torch.nn.functional, name) for name in
    ("linear", "conv1d", "conv2d", "conv3d", "group_norm", "layer_norm", "rms_norm", "embedding")
}
_AIMDO_NATIVE_WORKER = main_stream_worker


def native_aimdo_consumer(layer, *, allow_wan_causal=False):
    from backend.sampling.invariant_cache import cache_dependencies_safe
    if (not cache_dependencies_safe(layer) or weights_manual_cast is not _NATIVE_WEIGHTS_MANUAL_CAST
            or main_stream_worker is not _AIMDO_NATIVE_WORKER
            or any(getattr(torch.nn.functional, name) is not original
                   for name, original in _AIMDO_NATIVE_KERNELS.items())
            or any(name in vars(layer) for name in ("_conv_forward", "_slow_forward"))):
        return False
    cls = type(layer)
    if allow_wan_causal:
        from backend.nn._wan_cache import CausalConv3d, _NATIVE_CAUSAL_CONV_FORWARD
        if cls is CausalConv3d:
            forward, conv = _AIMDO_NATIVE_FORWARDS[ForgeOperations.Conv3d]
            return (getattr(layer.forward, "__func__", None) is _NATIVE_CAUSAL_CONV_FORWARD
                    and ForgeOperations.Conv3d.forward is forward
                    and getattr(cls, "_conv_forward", None) is conv)
    if cls in _AIMDO_NATIVE_FORWARDS:
        forward, conv = _AIMDO_NATIVE_FORWARDS[cls]
        return (getattr(layer.forward, "__func__", None) is forward
                and getattr(cls, "_conv_forward", None) is conv
                and not (cls is ForgeOperations.Embedding and
                         (layer.max_norm is not None or layer.sparse)))
    if cls is ForgeOperationsGGUF.Linear:
        from backend.operations_gguf import gguf_cuda_linear_layout_compatible, _packed_k_rows
        weight = getattr(layer, "weight", None)
        return (native_gguf_linear(layer) and gguf_cuda_linear_layout_compatible(weight)
                and _packed_k_rows(weight) is not None
                and weight.computation_dtype in (torch.float16, torch.bfloat16))
    # Packed mixed linears retain their audited native contract.
    from backend.operations_mixed_precision import is_native_mixed_linear
    return is_native_mixed_linear(layer)


_NATIVE_GGUF_LINEAR_FORWARD = ForgeOperationsGGUF.Linear.forward


def native_gguf_linear(layer):
    """Exact unmodified GGUF linear consumer, not arbitrary tensor wrappers."""
    from backend.sampling.invariant_cache import cache_dependencies_safe
    return (type(layer) is ForgeOperationsGGUF.Linear
            and getattr(layer.forward, "__func__", None) is _NATIVE_GGUF_LINEAR_FORWARD
            and weights_manual_cast is _NATIVE_WEIGHTS_MANUAL_CAST
            and main_stream_worker is _AIMDO_NATIVE_WORKER
            and torch.nn.functional.linear is _NATIVE_TORCH_LINEAR
            and not getattr(layer, "forge_force_cast_weights", False)
            and not layer.weight_function and not layer.bias_function
            and cache_dependencies_safe(layer))
