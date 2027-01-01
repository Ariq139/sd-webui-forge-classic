# https://github.com/Comfy-Org/ComfyUI/blob/v0.27.0/comfy/ops.py#L1163

import json

import torch

from backend import memory_management
from backend.args import args as cli_args
from backend.memory_management import cast_to_device, logger
from backend.ops.lora import activation_space_lora_patches, apply_activation_space_lora, native_mixed_activation_lora, mixed_int8_activation_lora
from backend.quantization.layouts.activation_quantization import quantize_shared_activation, try_shared_int8_linear
from backend.performance import record_region, record_module_region

from backend.operations import (
    ForgeOperations,
    ForgeWeights,
    _NATIVE_TORCH_LINEAR,
    _NATIVE_WEIGHTS_MANUAL_CAST,
    aimdo_mapping_active,
    main_stream_worker,
    weights_manual_cast,
)
from backend.quant_ops import (  # noqa
    QUANT_ALGOS,
    QuantizedTensor,
    TensorCoreFP8Layout,
    TensorWiseINT8Layout,
    awq_w4a16_embedding_lookup,
    ck,
    get_layout_class,
    nvfp4_embedding_lookup,
    w4a8_embedding_lookup,
)

_GROUPED_INT8_FORMATS = {"w3a8_int8": 3, "asym_w4a8_int8": 4, "w5a8_int8": 5, "w6a8_int8": 6}

_COMPILE_UNSAFE_LAYOUTS = {"TensorCoreConvRotW4A4Layout", "AsymW4A8Int8Layout"}


def _convrot_rotate_input(module: torch.nn.Linear, x: torch.Tensor) -> bool:
    weight = module.weight
    return module._full_precision_mm and isinstance(weight, QuantizedTensor) and weight._layout_cls == "TensorWiseINT8Layout" and getattr(weight._params, "convrot", False) and not getattr(weight._params, "transposed", False) and not isinstance(x, QuantizedTensor) and x.numel() // max(x.shape[-1], 1) < module.out_features and len(module.weight_function) == 0 and not getattr(module, "forge_force_cast_weights", False)


def _convrot_linear(x: torch.Tensor, weight: QuantizedTensor, bias: torch.Tensor, module=None) -> torch.Tensor:
    qdata, scale = TensorWiseINT8Layout.get_plain_tensors(weight)
    group_size = weight._params.convrot_groupsize
    x = ck.tensor.int8_utils._rotate_activation(x, ck.tensor.int8_utils._build_hadamard(group_size, device=x.device, dtype=x.dtype), group_size)
    scale = scale.to(dtype=x.dtype).reshape(-1)
    from backend.ops.bounded_mixed_linear import try_convrot_row_tiles
    from backend.text_processing.krea_text_experiments import active_text_linear, try_fused_convrot
    safe_text = x.is_cuda and active_text_linear(module)
    if safe_text:
        fused = try_fused_convrot(module, x, qdata, scale, bias)
        if fused is not None:
            return fused
    bounded = try_convrot_row_tiles(x, qdata, scale, bias, allow_safe=safe_text)
    if bounded is not None:
        return bounded

    def dense():
        w = qdata.to(dtype=x.dtype)
        if x.dtype == torch.float16:
            w.mul_(scale.reshape(-1, 1))
            return torch.nn.functional.linear(x, w, bias)
        out = torch.nn.functional.linear(x, w) * scale
        return out if bias is None else out + bias

    try:
        return dense()
    except torch.OutOfMemoryError:
        if not safe_text:
            raise
    # Only retry the read-only linear after unwinding its failed allocation.
    memory_management.soft_empty_cache(force=True)
    bounded = try_convrot_row_tiles(x, qdata, scale, bias, allow_safe=True, force=True)
    if bounded is None:
        raise torch.OutOfMemoryError("Krea text ConvRot linear could not allocate bounded output tiles")
    return bounded


@torch.compiler.disable
def _run_eager(fn, *args, **kwargs):
    return fn(*args, **kwargs)


def _quantized_apply(module: torch.nn.Module, fn, recurse=True):
    if recurse:
        for child in module.children():
            child._apply(fn)
    for key, param in module._parameters.items():
        if param is None:
            continue
        p: torch.Tensor = fn(param)
        try:
            module.register_parameter(key, torch.nn.Parameter(p, requires_grad=False))
        except RuntimeError as error:
            if memory_management.is_oom(error):
                raise
            module.register_parameter(key, torch.nn.Parameter(p.clone(), requires_grad=False))
    for key, buf in module._buffers.items():
        if buf is not None:
            module._buffers[key] = fn(buf)
    return module


def _infer_quant_format(weight: torch.Tensor, state_dict: dict[str, torch.Tensor], prefix: str) -> str | None:
    """Recover the format used by older/incomplete Comfy quant metadata."""
    scale = state_dict.get(f"{prefix}weight_scale")
    scale_2 = state_dict.get(f"{prefix}weight_scale_2")
    zero = state_dict.get(f"{prefix}weight_zero")
    if zero is None:
        zero = state_dict.get(f"{prefix}weight_zeros")
    relative_scale = state_dict.get(f"{prefix}weight_s_rel")
    channel_scale = state_dict.get(f"{prefix}weight_s_channel")
    if weight.dtype == torch.int8 and scale is not None and zero is not None:
        return "awq_w4a16"
    if weight.dtype == torch.int8 and relative_scale is not None and channel_scale is not None:
        return "asym_w4a8_int8"
    if scale_2 is not None and weight.dtype == torch.uint8 and weight.ndim == 2:
        return "nvfp4"
    if scale is not None and getattr(torch, "float8_e8m0fnu", None) is not None and scale.dtype == torch.float8_e8m0fnu:
        return "mxfp8"
    if weight.dtype == torch.float8_e4m3fn and scale is not None and scale.dtype == torch.uint8 and scale.ndim == 2:
        return "mxfp8"
    if weight.dtype == torch.int8 and scale is not None:
        return "int8_tensorwise"
    if weight.dtype == torch.float8_e4m3fn:
        return "float8_e4m3fn"
    if weight.dtype == torch.float8_e5m2:
        return "float8_e5m2"
    # Some older files stored FP8 bytes in uint8 containers. Without a
    # format marker, a single weight scale is the only safe legacy signal.
    if weight.dtype == torch.uint8 and scale is not None:
        return "float8_e4m3fn"
    return None


def _normalize_quant_format(value):
    if not isinstance(value, str):
        return None
    return {
        "int8": "int8_tensorwise",
        "fp8": "float8_e4m3fn",
        "fp8_e4m3": "float8_e4m3fn",
        "fp8_e5m2": "float8_e5m2",
        "nvfp4_mixed": "nvfp4",
        "w4a8": "asym_w4a8_int8",
        "w4a16": "awq_w4a16",
        "awq": "awq_w4a16",
    }.get(value.strip().lower(), value.strip().lower())


def _load_quantized_module(module: torch.nn.Module, super_load, state_dict: dict[str, torch.Tensor], prefix: str, local_metadata, strict, missing_keys, unexpected_keys, error_msgs, load_extra_params=False):
    device = module.factory_kwargs["device"]
    compute_dtype = module.factory_kwargs["dtype"]
    disabled_formats = module._disabled_formats
    layer_name = prefix.rstrip(".")

    weight = state_dict.pop(f"{prefix}weight", None)
    if weight is None:
        module.weight = None
        return
    manually_loaded_keys = [f"{prefix}weight"]

    def pop_scale(name, dtype=None):
        key = f"{prefix}{name}"
        v = state_dict.pop(key, None)
        if v is not None:
            v = v.to(device=device)
            if dtype is not None:
                v = v.view(dtype=dtype)
            manually_loaded_keys.append(key)
        return v

    layer_conf = state_dict.pop(f"{prefix}comfy_quant", None)
    if layer_conf is not None:
        if isinstance(layer_conf, torch.Tensor):
            layer_conf = json.loads(layer_conf.detach().cpu().numpy().tobytes())
        elif isinstance(layer_conf, (bytes, bytearray)):
            layer_conf = json.loads(layer_conf)
        if not isinstance(layer_conf, dict):
            layer_conf = {}

    if layer_conf is None:
        module.weight = torch.nn.Parameter(weight.to(device=device, dtype=compute_dtype), requires_grad=False)
    else:
        module.quant_format = _normalize_quant_format(layer_conf.get("format"))
        if module.quant_format is None:
            module.quant_format = _infer_quant_format(weight, state_dict, prefix)
        module._full_precision_mm_config = layer_conf.get("full_precision_matrix_mult", False)
        if not module._full_precision_mm:
            module._full_precision_mm = module._full_precision_mm_config
        if module.quant_format in disabled_formats:
            module._full_precision_mm = True
        if module.quant_format is None:
            raise ValueError(
                f"Unknown quantization format for layer {layer_name}; "
                "the checkpoint has incomplete quantization metadata"
            )
        if module.quant_format not in QUANT_ALGOS:
            raise ValueError(f"Unsupported quantization format for layer {layer_name}: {module.quant_format}")

        qconfig = QUANT_ALGOS[module.quant_format]
        module.layout_type = qconfig["comfy_tensor_layout"]
        layout_cls = get_layout_class(module.layout_type)

        if module.quant_format in ("float8_e4m3fn", "float8_e5m2"):
            scales = {"scale": pop_scale("weight_scale")}
        elif module.quant_format == "mxfp8":
            bs = pop_scale("weight_scale", torch.float8_e8m0fnu)
            if bs is None:
                raise ValueError(f"Missing MXFP8 block scales for layer {layer_name}")
            scales = {"scale": bs}
        elif module.quant_format == "nvfp4":
            ts = pop_scale("weight_scale_2")
            bs = pop_scale("weight_scale", torch.float8_e4m3fn)
            if ts is None or bs is None:
                raise ValueError(f"Missing NVFP4 scales for layer {layer_name}")
            scales = {"scale": ts, "block_scale": bs}
        elif module.quant_format == "int8_tensorwise":
            scale = pop_scale("weight_scale")
            if scale is None:
                raise ValueError(f"Missing INT8 weight scale for layer {layer_name}")
            module._per_row = scale.dim() == 2 and scale.shape[1] == 1
            scales = {"scale": scale}
            params_conf = layer_conf.get("params", {})
            if not isinstance(params_conf, dict):
                params_conf = {}
            if layer_conf.get("convrot", params_conf.get("convrot", False)):
                scales["convrot"] = True
                scales["convrot_groupsize"] = int(layer_conf.get("convrot_groupsize", params_conf.get("convrot_groupsize", 256)))
        elif module.quant_format == "convrot_w4a4":
            scale = pop_scale("weight_scale")
            if scale is None:
                raise ValueError(f"Missing ConvRot W4A4 weight scale for layer {layer_name}")
            params_conf = layer_conf.get("params", {})
            if not isinstance(params_conf, dict):
                params_conf = {}
            scales = {
                "scale": scale,
                "convrot_groupsize": int(layer_conf.get("convrot_groupsize", params_conf.get("convrot_groupsize", 256))),
                "quant_group_size": 64,
                "linear_dtype": "int8" if cli_args.force_w4a8 else layer_conf.get("linear_dtype", params_conf.get("linear_dtype", "int4")),
            }
        elif module.quant_format in _GROUPED_INT8_FORMATS:
            bits = _GROUPED_INT8_FORMATS[module.quant_format]
            if weight.shape[1] * 8 != module._orig_shape[1] * bits:
                raise ValueError(f'Invalid Layer "{layer_name}" ([{module.quant_format}] packed weight width {weight.shape[1]} does not match K={module._orig_shape[1]} at {bits} bits)')
            scale = pop_scale("weight_s_rel")
            if scale is None:
                raise ValueError(f"Missing {module.quant_format} group scale (weight_s_rel) for layer {layer_name}")
            if scale.dtype == torch.uint8:
                scale = scale.view(torch.float8_e4m3fn)
            params_conf = layer_conf.get("params", {})
            if not isinstance(params_conf, dict):
                params_conf = {}
            scales = {
                "scale": scale,
                "s_channel": pop_scale("weight_s_channel"),
                "correction": pop_scale("weight_correction"),
                "codebook": pop_scale("weight_codebook"),
                "group_size": int(layer_conf.get("group_size", params_conf.get("group_size", 16))),
                "convrot_groupsize": int(layer_conf.get("convrot_groupsize", params_conf.get("convrot_groupsize", 256))),
            }
            if scales["s_channel"] is None:
                raise ValueError(f"Missing W4A8 channel scale for layer {layer_name}")
        elif module.quant_format == "awq_w4a16":
            scale = pop_scale("weight_scale")
            zero = pop_scale("weight_zero")
            if zero is None:
                zero = pop_scale("weight_zeros")
            if scale is None or zero is None:
                raise ValueError(f"Missing AWQ W4A16 scales for layer {layer_name}")
            params_conf = layer_conf.get("params", {})
            if not isinstance(params_conf, dict):
                params_conf = {}
            scales = {
                "scale": scale,
                "zeros": zero,
                "group_size": int(layer_conf.get("group_size", params_conf.get("group_size", 64))),
            }
        else:
            raise ValueError(f"Unsupported quantization format: {module.quant_format}")

        from backend.single_gpu_fastpaths import single_gpu_flag
        # A deferred native packed payload can be read as a normal versioned
        # tensor without a second large allocation. Clone only small
        # versionless companions; large eager payloads retain the old path.
        generalized = single_gpu_flag("experimental_memory_optimizations")
        known_format = module.quant_format in (
            "int8_tensorwise", "float8_e4m3fn", "float8_e5m2", "nvfp4", "mxfp8",
            "convrot_w4a4", "awq_w4a16", *_GROUPED_INT8_FORMATS)
        small_inference = sum(t.numel() * t.element_size() for t in scales.values()
                              if isinstance(t, torch.Tensor) and t.is_inference()) if generalized else 0
        versioned = (single_gpu_flag("resident_weight_transfers")
                     and (module.quant_format == "int8_tensorwise" or generalized and known_format)
                     and device is not None and torch.device(device).type == "cpu"
                     and weight.device.type == "cpu" and weight.dtype == qconfig["storage_t"]
                     and not weight.is_inference()
                     and (small_inference <= 256 * 1024 if generalized
                          else scales["scale"].numel() * scales["scale"].element_size() <= 256 * 1024))
        if versioned:
            with torch.inference_mode(False), torch.no_grad():
                for name, value in scales.items():
                    if isinstance(value, torch.Tensor) and value.is_inference():
                        scales[name] = value.clone()
                params = layout_cls.Params(**scales, orig_dtype=compute_dtype, orig_shape=module._orig_shape)
                module.weight = torch.nn.Parameter(
                    QuantizedTensor(weight.to(device=device, dtype=qconfig["storage_t"]), module.layout_type, params),
                    requires_grad = False,
                )
        else:
            params = layout_cls.Params(**scales, orig_dtype=compute_dtype, orig_shape=module._orig_shape)
            module.weight = torch.nn.Parameter(
                QuantizedTensor(weight.to(device=device, dtype=qconfig["storage_t"]), module.layout_type, params),
                requires_grad = False,
            )

        if load_extra_params:
            for param_name in qconfig["parameters"]:
                if param_name in {"weight_scale", "weight_scale_2"}:
                    continue
                param_key = f"{prefix}{param_name}"
                _v = state_dict.pop(param_key, None)
                if _v is None:
                    continue
                module.register_parameter(param_name, torch.nn.Parameter(_v.to(device=device), requires_grad=False))
                manually_loaded_keys.append(param_key)

    super_load(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
    for key in manually_loaded_keys:
        if key in missing_keys:
            missing_keys.remove(key)


def _quantized_weight_state_dict(module: torch.nn.Module, sd: dict[str, torch.Tensor], prefix: str, extra_quant_conf: dict = None, extra_quant_params: tuple[str] = ()):
    if not hasattr(module, "weight"):
        logger.warning(f"uninitialized op {prefix}")
        return sd
    bias = getattr(module, "bias", None)
    if bias is not None:
        sd[f"{prefix}bias"] = bias
    if module.weight is None:
        return sd

    if not isinstance(module.weight, QuantizedTensor):
        sd[f"{prefix}weight"] = module.weight
    else:
        sd.update(module.weight.state_dict(f"{prefix}weight"))
        quant_conf = {"format": module.quant_format}
        if getattr(module, "_full_precision_mm_config", False):
            quant_conf["full_precision_matrix_mult"] = True
        params = getattr(module.weight, "_params", None)
        if module.quant_format == "int8_tensorwise" and getattr(params, "convrot", False):
            quant_conf["convrot"] = True
            quant_conf["convrot_groupsize"] = getattr(params, "convrot_groupsize", 256)
        elif module.quant_format == "convrot_w4a4":
            quant_conf["convrot_groupsize"] = getattr(params, "convrot_groupsize", 256)
            linear_dtype = getattr(params, "linear_dtype", "int4")
            if linear_dtype != "int4":
                quant_conf["linear_dtype"] = linear_dtype
        elif module.quant_format in _GROUPED_INT8_FORMATS:
            quant_conf["group_size"] = getattr(params, "group_size", 16)
            quant_conf["convrot_groupsize"] = getattr(params, "convrot_groupsize", 256)
        elif module.quant_format == "awq_w4a16":
            quant_conf["group_size"] = getattr(params, "group_size", 64)
            plural_key = f"{prefix}weight_zeros"
            if plural_key in sd:
                sd[f"{prefix}weight_zero"] = sd.pop(plural_key)
        if extra_quant_conf:
            quant_conf.update(extra_quant_conf)
        sd[f"{prefix}comfy_quant"] = torch.tensor(list(json.dumps(quant_conf).encode("utf-8")), dtype=torch.uint8)
        for name in extra_quant_params:
            value = getattr(module, name, None)
            if value is not None:
                sd[f"{prefix}{name}"] = value

    return sd


def mixed_precision_ops(quant_config={}, compute_dtype=torch.bfloat16, full_precision_mm=False, disabled=[], device_quant_formats=None):
    class MixedPrecisionOps(ForgeOperations):
        _quant_config = quant_config
        _compute_dtype = compute_dtype
        _full_precision_mm = full_precision_mm
        _disabled = disabled

        class Linear(torch.nn.Module, ForgeWeights):
            _disabled_formats = disabled

            def __init__(self, in_features: int, out_features: int, bias: bool = True, device=None, dtype=None):
                super().__init__()

                self.factory_kwargs = {"device": device, "dtype": MixedPrecisionOps._compute_dtype}

                self.in_features = in_features
                self.out_features = out_features
                self._orig_shape = (out_features, in_features)
                if bias:
                    self.bias = torch.nn.Parameter(torch.empty(out_features, **self.factory_kwargs))
                else:
                    self.register_parameter("bias", None)

                self._full_precision_mm = MixedPrecisionOps._full_precision_mm
                self._full_precision_mm_config = False

            def reset_parameters(self):
                return None

            def _load_from_state_dict(self, *args):
                _load_quantized_module(self, super()._load_from_state_dict, *args, load_extra_params=True)

            def state_dict(self, *args, destination=None, prefix="", **kwargs):
                sd = destination if destination is not None else {}
                return _quantized_weight_state_dict(self, sd, prefix, extra_quant_params=("input_scale",))

            def forward(self, input, *args, **kwargs):
                if getattr(self, "layout_type", None) in _COMPILE_UNSAFE_LAYOUTS:
                    return _run_eager(self._forward, input, *args, **kwargs)
                return self._forward(input, *args, **kwargs)

            def _forward(self, input, *args, **kwargs):
                from backend.performance.performance_profile import feature_value
                aimdo_managed = aimdo_mapping_active(self)
                if (not aimdo_managed and feature_value(cli_args, "experimental_memory_optimizations")
                        and getattr(self.weight, "_layout_cls", None) == "AsymW4A8Int8Layout"):
                    from backend.quantization.packing.small_m_layout import try_small_m_linear
                    optimized = try_small_m_linear(self, input)
                    if optimized is not None:
                        return optimized
                if not aimdo_managed and feature_value(cli_args, "krea_streamed_int8"):
                    from backend.model_specific.krea.krea_streamed_int8 import try_streamed_int8
                    streamed = try_streamed_int8(self, input)
                    if streamed is not None:
                        return streamed
                if not aimdo_managed and feature_value(cli_args, "krea_text_int8_activations"):
                    from backend.text_processing.krea_text_experiments import try_int8_activations
                    accelerated = try_int8_activations(self, input)
                    if accelerated is not None:
                        return accelerated
                input_shape = input.shape
                reshaped_nd = False

                activation_loras = None
                if self.weight_function and feature_value(cli_args, "activation_space_lora"):
                    if type(input) is torch.Tensor:
                        activation_loras = native_mixed_activation_lora(self)
                    if activation_loras is None:
                        activation_loras = activation_space_lora_patches(self.weight_function, self.bias_function,
                                                                       self.in_features, self.out_features)
                full_precision = self._full_precision_mm
                if (full_precision and device_quant_formats and cli_args.experimental_performance
                        and not cli_args.disable_auto_performance and not cli_args.deterministic
                        and input.device.type == "cuda" and input.dtype in (torch.float16, torch.bfloat16)
                        and not torch.compiler.is_compiling() and not torch.is_grad_enabled()
                        and not self.training and not self.weight_function and not self.bias_function
                        and not getattr(self, "forge_force_cast_weights", False)
                        and ck.registry.is_available("cuda")):
                    from backend.multi_gpu.quant_policy import effective_full_precision
                    quant_format = getattr(self, "quant_format", None)
                    full_precision = effective_full_precision(
                        full_precision,
                        bool(MixedPrecisionOps._full_precision_mm or self._full_precision_mm_config
                             or quant_format not in self._disabled_formats),
                        quant_format, input.device, device_quant_formats, enabled=True)
                _use_quantized = getattr(self, "layout_type", None) is not None and not isinstance(input, QuantizedTensor) and not full_precision and not getattr(self, "forge_force_cast_weights", False) and (len(self.weight_function) == 0 or activation_loras is not None) and len(self.bias_function) == 0
                lora_input = input
                quantize_input = QUANT_ALGOS.get(getattr(self, "quant_format", None), {}).get("quantize_input", True)

                assert not input.requires_grad

                if _use_quantized and quantize_input:
                    input_reshaped = input.reshape(-1, input_shape[-1]) if input.ndim >= 3 else input

                    if input_reshaped.ndim == 2:
                        reshaped_nd = input.ndim >= 3
                        scale = getattr(self, "input_scale", None)
                        if scale is not None:
                            scale = cast_to_device(scale, input.device, None)
                        input = quantize_shared_activation(input, input_reshaped, self.layout_type, scale, QuantizedTensor.from_float)

                weight_only_quant = _use_quantized and not quantize_input and isinstance(self.weight, QuantizedTensor)

                if not weight_only_quant and _convrot_rotate_input(self, input):
                    weight, bias, signal = weights_manual_cast(self, x=input, dtype=self.weight.dtype)
                    with main_stream_worker(weight, bias, signal):
                        if isinstance(weight, QuantizedTensor):
                            return _convrot_linear(input, weight, bias, self)
                        return torch.nn.functional.linear(input, weight.to(dtype=input.dtype), bias)

                if not aimdo_managed and full_precision and isinstance(self.weight, QuantizedTensor):
                    from backend.ops.bounded_mixed_linear import try_bounded_mixed_linear
                    bounded = try_bounded_mixed_linear(self, input, allow_lora=activation_loras is not None)
                    if bounded is not None:
                        return apply_activation_space_lora(bounded, input, activation_loras, owned_output=True)

                if weight_only_quant:
                    weight, bias, signal = weights_manual_cast(self, x=None, dtype=self.weight.dtype, device=input.device, bias_dtype=input.dtype, skip_weight_functions=activation_loras is not None)
                else:
                    weight, bias, signal = weights_manual_cast(self, x=input, skip_weight_functions=activation_loras is not None)

                with main_stream_worker(weight, bias, signal):
                    if weight_only_quant:
                        weight = weight.to(dtype=input.dtype)
                    region = "forge::quantized_linear" if isinstance(weight, QuantizedTensor) and not full_precision else "forge::linear"
                    with record_module_region(region, self, "compute"):
                        if full_precision and isinstance(weight, QuantizedTensor):
                            weight = weight.dequantize()
                        output = None
                        # The audited native linear consumes mapped storage
                        # within this lease. Optional caching/chunking paths
                        # may retain weight aliases beyond the call.
                        mapped_lease = isinstance(signal, tuple) and len(signal) > 3 and signal[3] is not None
                        if (not mapped_lease and weight_only_quant and feature_value(cli_args, "shared_activation_quantization")
                                and isinstance(weight, QuantizedTensor) and weight._layout_cls == "TensorWiseINT8Layout"
                                and not getattr(weight._params, "tiled", False)
                                and getattr(weight._params, "is_weight", True)
                                and getattr(weight._params, "convrot_groupsize", 256) == 256):
                            raw_weight, scale = TensorWiseINT8Layout.get_plain_tensors(weight)
                            output = try_shared_int8_linear(input, raw_weight, scale, bias,
                                                            convrot = getattr(weight._params, "convrot", False),
                                                            transposed = getattr(weight._params, "transposed", False), module=self)
                        if (not mapped_lease and output is None and weight_only_quant and activation_loras is None
                                and feature_value(cli_args, "remaining_experiments")):
                            from backend.quantization.packing.chunked_int8_projection import try_chunked_int8
                            output = try_chunked_int8(self, input, weight, bias)
                        if output is None:
                            output = torch.nn.functional.linear(input, weight, bias)

                if reshaped_nd:
                    output = output.reshape((*input_shape[:-1], self.weight.shape[0]))

                if activation_loras is not None:
                    output = apply_activation_space_lora(output, lora_input, activation_loras,
                                                         owned_output = is_native_mixed_linear(self)
                                                         and torch.nn.functional.linear is _NATIVE_TORCH_LINEAR
                                                         and weights_manual_cast is _NATIVE_WEIGHTS_MANUAL_CAST)
                return output

            def convert_weight(self, weight, inplace=False, **kwargs):
                if isinstance(weight, QuantizedTensor):
                    return weight.dequantize()
                else:
                    return weight

            def set_weight(self, weight, inplace_update=False, seed=None, return_weight=False, **kwargs):
                if getattr(self, "layout_type", None) is not None:
                    weight = self.weight.requantize_from_float(weight, scale="recalculate", stochastic_rounding=seed, inplace_ops=True).to(self.weight.dtype)
                else:
                    weight = weight.to(self.weight.dtype)
                if return_weight:
                    return weight

                assert inplace_update is False
                self.weight = torch.nn.Parameter(weight, requires_grad=False)

            def _apply(self, fn, recurse=True):
                return _quantized_apply(self, fn, recurse)

        class Embedding(ForgeOperations.Embedding):
            def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
                weight_key = f"{prefix}weight"
                layer_conf = state_dict.pop(f"{prefix}comfy_quant", None)
                if layer_conf is not None:
                    if isinstance(layer_conf, torch.Tensor):
                        layer_conf = json.loads(layer_conf.detach().cpu().numpy().tobytes())
                    elif isinstance(layer_conf, (bytes, bytearray)):
                        layer_conf = json.loads(layer_conf)
                    if not isinstance(layer_conf, dict):
                        layer_conf = {}

                quant_format = _normalize_quant_format(layer_conf.get("format")) if layer_conf is not None else None
                if quant_format is None and weight_key in state_dict:
                    quant_format = _infer_quant_format(state_dict[weight_key], state_dict, prefix)
                manually_loaded_keys = []

                embedding_quant_formats = {"float8_e4m3fn", "float8_e5m2", "int8_tensorwise", "nvfp4", "mxfp8", "asym_w4a8_int8", "awq_w4a16"}
                if quant_format in embedding_quant_formats and weight_key in state_dict:
                    self.quant_format = quant_format
                    qconfig = QUANT_ALGOS[quant_format]
                    self.layout_type = qconfig["comfy_tensor_layout"]
                    layout_cls = get_layout_class(self.layout_type)
                    weight = state_dict.pop(weight_key)
                    manually_loaded_keys.append(weight_key)

                    scales = {}
                    scale_names = ("weight_scale", "weight_scale_2")
                    if quant_format == "awq_w4a16":
                        scale_names += ("weight_zero", "weight_zeros")
                    for scale_name in scale_names:
                        scale_key = f"{prefix}{scale_name}"
                        scale = state_dict.pop(scale_key, None)
                        if scale is not None:
                            if quant_format == "nvfp4" and scale_name == "weight_scale":
                                scale = scale.view(torch.float8_e4m3fn)
                            elif quant_format == "mxfp8" and scale_name == "weight_scale":
                                scale = scale.view(torch.float8_e8m0fnu)
                            else:
                                scale = scale.float()
                            scales[scale_name] = scale
                            manually_loaded_keys.append(scale_key)

                    extra = {}
                    if quant_format == "nvfp4":
                        scales = {"scale": scales.get("weight_scale_2"), "block_scale": scales.get("weight_scale")}
                    elif quant_format == "asym_w4a8_int8":
                        relative_key = f"{prefix}weight_s_rel"
                        relative_scale = state_dict.pop(relative_key, None)
                        if relative_scale is not None:
                            relative_scale = relative_scale.view(torch.float8_e4m3fn) if relative_scale.dtype == torch.uint8 else relative_scale
                            manually_loaded_keys.append(relative_key)
                        scales = {"scale": relative_scale}
                    elif quant_format == "awq_w4a16":
                        zero = scales.get("weight_zero")
                        if zero is None:
                            zero = scales.get("weight_zeros")
                        scales = {"scale": scales.get("weight_scale"), "zeros": zero}
                    else:
                        scales = {"scale": scales.get("weight_scale")}
                    if quant_format == "mxfp8":
                        scales = {"scale": scales.get("weight_scale")}
                    elif quant_format == "asym_w4a8_int8":
                        for param_name, scale_name in (
                            ("s_channel", "weight_s_channel"),
                            ("correction", "weight_correction"),
                            ("codebook", "weight_codebook"),
                        ):
                            param_key = f"{prefix}{scale_name}"
                            value = state_dict.pop(param_key, None)
                            scales[param_name] = value
                            if value is not None:
                                manually_loaded_keys.append(param_key)
                        params_conf = (layer_conf or {}).get("params", {})
                        if not isinstance(params_conf, dict):
                            params_conf = {}
                        extra["group_size"] = int((layer_conf or {}).get("group_size", params_conf.get("group_size", 16)))
                        extra["convrot_groupsize"] = int((layer_conf or {}).get("convrot_groupsize", params_conf.get("convrot_groupsize", 256)))
                        if scales["scale"] is None or scales.get("s_channel") is None:
                            raise ValueError("Missing W4A8 embedding scales")
                    elif quant_format == "awq_w4a16":
                        params_conf = (layer_conf or {}).get("params", {})
                        if not isinstance(params_conf, dict):
                            params_conf = {}
                        extra["group_size"] = int((layer_conf or {}).get("group_size", params_conf.get("group_size", 64)))
                        if scales["scale"] is None or scales.get("zeros") is None:
                            raise ValueError("Missing AWQ W4A16 embedding scales")
                    elif quant_format == "nvfp4" and (scales["scale"] is None or scales["block_scale"] is None):
                        raise ValueError("Missing NVFP4 embedding scales")
                    elif quant_format == "mxfp8" and scales["scale"] is None:
                        raise ValueError("Missing MXFP8 embedding scales")
                    if quant_format == "int8_tensorwise" and (layer_conf or {}).get("convrot", False):
                        extra["convrot"] = True
                        extra["convrot_groupsize"] = int((layer_conf or {}).get("convrot_groupsize", 256))

                    parameter_values = {key: value for key, value in scales.items() if value is not None}
                    if quant_format in {"float8_e4m3fn", "float8_e5m2", "int8_tensorwise"} and "scale" not in parameter_values:
                        parameter_values["scale"] = torch.ones((), dtype=torch.float32)
                    params = layout_cls.Params(
                        **parameter_values,
                        orig_dtype=MixedPrecisionOps._compute_dtype,
                        orig_shape=(self.num_embeddings, self.embedding_dim),
                        **extra,
                    )
                    self.weight = torch.nn.Parameter(QuantizedTensor(weight.to(dtype=qconfig["storage_t"]), qconfig["comfy_tensor_layout"], params), requires_grad=False)
                elif layer_conf is not None:
                    state_dict[f"{prefix}comfy_quant"] = torch.tensor(list(json.dumps(layer_conf).encode("utf-8")), dtype=torch.uint8)

                super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

                for k in manually_loaded_keys:
                    if k in missing_keys:
                        missing_keys.remove(k)

            def state_dict(self, *args, destination=None, prefix="", **kwargs):
                sd = destination if destination is not None else {}
                return _quantized_weight_state_dict(self, sd, prefix)

            def forward(self, input):
                if getattr(self, "layout_type", None) in _COMPILE_UNSAFE_LAYOUTS:
                    return _run_eager(self._forward, input)
                return self._forward(input)

            def _forward(self, input):
                weight = self.weight
                if isinstance(weight, QuantizedTensor) and weight.device.type == "cpu":
                    from backend.quantization.layouts.embedding_rows import try_mixed_embedding_rows
                    gathered = try_mixed_embedding_rows(self, input)
                    if gathered is not None:
                        return gathered

                if isinstance(weight, QuantizedTensor) and len(self.weight_function) == 0:
                    qdata, _, signal = weights_manual_cast(self, device=input.device, dtype=weight.dtype)
                    if isinstance(qdata, QuantizedTensor):
                        params = qdata._params
                        scale = params.scale
                        raw_qdata = qdata._qdata
                    else:
                        params = weight._params
                        scale = None
                        raw_qdata = qdata

                    with main_stream_worker(qdata, None, signal):
                        if self.quant_format == "int8_tensorwise":
                            from backend.quantization.layouts.embedding_rows import int8_embedding_from_cast
                            return int8_embedding_from_cast(self, qdata, input)

                        if self.quant_format == "nvfp4":
                            if (
                                memory_management.nvfp4_embedding_rowwise_enabled()
                                and self.padding_idx is None
                                and self.max_norm is None
                                and not self.scale_grad_by_freq
                                and not self.sparse
                            ):
                                return nvfp4_embedding_lookup(raw_qdata, params, input)

                            qdata = raw_qdata
                            qdata = get_layout_class(self.layout_type).dequantize(qdata, params)
                            scale = None
                        elif self.quant_format == "asym_w4a8_int8":
                            if (
                                memory_management.w4a8_embedding_rowwise_enabled()
                                and self.padding_idx is None
                                and self.max_norm is None
                                and not self.scale_grad_by_freq
                                and not self.sparse
                            ):
                                return w4a8_embedding_lookup(raw_qdata, params, input)

                            qdata = raw_qdata
                            qdata = get_layout_class(self.layout_type).dequantize(qdata, params)
                            scale = None
                        elif self.quant_format == "awq_w4a16":
                            if (
                                memory_management.w4a16_embedding_rowwise_enabled()
                                and self.padding_idx is None
                                and self.max_norm is None
                                and not self.scale_grad_by_freq
                                and not self.sparse
                            ):
                                return awq_w4a16_embedding_lookup(raw_qdata, params, input)

                            qdata = raw_qdata
                            qdata = get_layout_class(self.layout_type).dequantize(qdata, params)
                            scale = None

                        x = torch.nn.functional.embedding(input, qdata, self.padding_idx, self.max_norm, self.norm_type, self.scale_grad_by_freq, self.sparse)

                    target_dtype = weight._params.orig_dtype
                    x = x.to(dtype=target_dtype)
                    if scale is not None and scale != 1.0:
                        x = x * scale.to(dtype=target_dtype)

                    return x

                return super().forward(input)

    MixedPrecisionOps.Linear._forge_native_apply = MixedPrecisionOps.Linear._apply
    MixedPrecisionOps.Linear._forge_native_set_weight = MixedPrecisionOps.Linear.set_weight
    MixedPrecisionOps.Linear._forge_native_convert_weight = MixedPrecisionOps.Linear.convert_weight
    MixedPrecisionOps.Linear._forge_native_linear_methods = (MixedPrecisionOps.Linear.forward, MixedPrecisionOps.Linear._forward)
    MixedPrecisionOps.Embedding._forge_native_embedding_methods = (MixedPrecisionOps.Embedding.forward, MixedPrecisionOps.Embedding._forward)
    return MixedPrecisionOps


def is_native_mixed_embedding(layer):
    cls = type(layer)
    originals = cls.__dict__.get("_forge_native_embedding_methods")
    return (cls.__module__ == __name__
            and cls.__qualname__ == "mixed_precision_ops.<locals>.MixedPrecisionOps.Embedding"
            and originals is not None
            and getattr(layer.forward, "__func__", None) is originals[0]
            and getattr(layer._forward, "__func__", None) is originals[1])


def is_native_mixed_linear(layer):
    cls = type(layer)
    originals = cls.__dict__.get("_forge_native_linear_methods")
    return (cls.__module__ == __name__
            and cls.__qualname__ == "mixed_precision_ops.<locals>.MixedPrecisionOps.Linear"
            and originals is not None
            and getattr(layer.forward, "__func__", None) is originals[0]
            and getattr(layer._forward, "__func__", None) is originals[1])


# region ops

import torch.nn.functional as F


def _swiglu_eager(x: torch.Tensor) -> torch.Tensor:
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate).mul_(up)


def _situ_eager(x: torch.Tensor) -> torch.Tensor:
    hidden, gate = x.chunk(2, dim=-1)
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


INPUT_ACT_EAGER = {
    "gelu_tanh": lambda x: F.gelu(x, approximate="tanh"),
    "swiglu": _swiglu_eager,
    "situ": _situ_eager,
}


def _eager_input_act(x: torch.Tensor, input_act: str, act_weight: torch.Tensor = None, act_eps: float = 0.0) -> torch.Tensor:
    if input_act is None:
        return x
    if input_act == "rms_norm":
        return F.rms_norm(x, act_weight.shape, cast_to_device(act_weight, x.device, x.dtype), act_eps)
    return INPUT_ACT_EAGER[input_act](x)


def _fp16_linear_wanted(x: torch.Tensor) -> bool:
    return getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False) and x.dtype == torch.float16 and x.is_cuda


@torch.compiler.disable
def linear_input_act(linear: torch.nn.Linear, x: torch.Tensor, input_act: str, act_weight: torch.Tensor = None, act_eps: float = 0.0, residual: torch.Tensor = None, residual_scale: float = None) -> torch.Tensor:
    """https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ops.py#L976"""

    def _residual_out(out):
        if residual is None:
            return out
        return torch.addcmul(residual, out, residual_scale)

    from backend.single_gpu_fastpaths import single_gpu_flag
    if single_gpu_flag("experimental_memory_optimizations") and input_act in ("rms_norm", "situ"):
        compound = try_native_int8_input_act(linear, x, input_act, act_weight=act_weight,
                                            act_eps = act_eps, residual=residual, residual_scale=residual_scale)
        if compound is not None:
            return compound
    weight = linear.weight
    full_precision_mm = getattr(linear, "_full_precision_mm", False)

    if not isinstance(weight, QuantizedTensor) or weight._layout_cls != "TensorWiseINT8Layout" or getattr(weight._params, "transposed", False) or full_precision_mm:
        if not isinstance(weight, QuantizedTensor) and not full_precision_mm and _fp16_linear_wanted(x) and getattr(weight, "gguf_cls", None) is None:
            weight, bias, offload_stream = weights_manual_cast(linear, x)
            with main_stream_worker(weight, bias, offload_stream):
                return ck.fp16_linear(_eager_input_act(x, input_act, act_weight, act_eps), weight, bias, residual=residual, residual_scale=residual_scale)

        return _residual_out(linear(_eager_input_act(x, input_act, act_weight, act_eps)))

    # Keep the original module forward authoritative for tiled layouts.
    # Mixed-dtype dispatch is experimental and only for audited native leaves.
    if (getattr(weight._params, "tiled", False)
            or (single_gpu_flag("experimental_memory_optimizations") and is_native_mixed_linear(linear)
                and weight.dtype != x.dtype and not linear.weight_function and not linear.bias_function)):
        return _residual_out(linear(_eager_input_act(x, input_act, act_weight, act_eps)))
    weight, bias, offload_stream = weights_manual_cast(linear, x)
    with main_stream_worker(weight, bias, offload_stream):
        if not isinstance(weight, QuantizedTensor):
            return _residual_out(torch.nn.functional.linear(_eager_input_act(x, input_act, act_weight, act_eps), weight, bias))

        qdata, scale = TensorWiseINT8Layout.get_plain_tensors(weight)
        mapped_lease = isinstance(offload_stream, tuple) and len(offload_stream) > 3 and offload_stream[3] is not None
        if (not mapped_lease and single_gpu_flag("remaining_experiments") and residual is None
                and act_weight is None and residual_scale is None):
            from backend.quantization.packing.chunked_int8_projection import try_chunked_int8
            bounded = try_chunked_int8(linear, x, weight, bias, input_act=input_act)
            if bounded is not None:
                return bounded
        with record_region("forge::int8_linear"):
            return ck.int8_linear(
                x,
                qdata,
                scale,
                bias,
                x.dtype,
                convrot = getattr(weight._params, "convrot", False),
                convrot_groupsize = getattr(weight._params, "convrot_groupsize", 256),
                input_act = input_act,
                input_act_weight = act_weight,
                input_act_eps = act_eps,
                residual = residual,
                residual_scale = residual_scale,
            )


def try_native_int8_input_act(linear, x, input_act, *, act_weight=None, act_eps=0.0,
                             residual = None, residual_scale=None):
    """Opt-in activation fusion only for the pinned native ConvRot implementation.

    Unlike linear_input_act, this helper deliberately does not bypass the
    ordinary module forward for unsupported patches or offloaded weights.
    For a small admitted additive projection, fuse the base and apply the
    residual to the original eager activation. Larger cases retain the normal
    path rather than duplicate a large activation buffer.
    A tuple is a pair of separate gate/up outputs, packed only after eligibility.
    """
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.sampling.invariant_cache import cache_dependencies_safe

    from backend.execution.workspace.batch_runtime import optional_failed
    if (not single_gpu_flag("native_int8_mlp_activation") or torch.is_grad_enabled()
            or optional_failed("native_int8_mlp_activation")):
        return None
    extended = input_act in ("rms_norm", "situ") or residual is not None
    sample = x[0] if isinstance(x, tuple) and x else x
    if (type(sample) is not torch.Tensor or not sample.is_cuda
            or sample.dtype not in (torch.float16, torch.bfloat16)
            or torch.is_autocast_enabled(sample.device.type)
            or not is_native_mixed_linear(linear)
            or not cache_dependencies_safe(linear)
            or linear.bias_function
            or linear._full_precision_mm or getattr(linear, "forge_force_cast_weights", False)
            or getattr(linear, "input_scale", None) is not None
            or QUANT_ALGOS.get(getattr(linear, "quant_format", None), {}).get("quantize_input", True)):
        return None
    if extended and (not single_gpu_flag("experimental_memory_optimizations")
                     or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()):
        return None
    loras = mixed_int8_activation_lora(linear) if linear.weight_function else None
    if linear.weight_function and loras is None:
        return None
    weight = linear.weight
    if (not isinstance(weight, QuantizedTensor) or weight._layout_cls != "TensorWiseINT8Layout"
            or weight.device != sample.device or weight.dtype != sample.dtype
            or not getattr(weight._params, "is_weight", True)
            or not getattr(weight._params, "convrot", False)
            or getattr(weight._params, "transposed", False)
            or getattr(weight._params, "tiled", False)
            or getattr(weight._params, "convrot_groupsize", 256) != 256):
        return None
    if isinstance(x, tuple):
        if (input_act != "swiglu" or len(x) != 2 or sample.dtype != torch.bfloat16
                or any(type(t) is not torch.Tensor or t.shape != sample.shape
                       or t.device != sample.device or t.dtype != sample.dtype for t in x)):
            return None
        k = sample.shape[-1]
    else:
        if input_act not in ("gelu_tanh", "swiglu", "situ", "rms_norm"):
            return None
        gated = input_act in ("swiglu", "situ")
        if gated and sample.shape[-1] % 2:
            return None
        k = sample.shape[-1] // (2 if gated else 1)
    if not k or k != linear.in_features or k % 256:
        return None
    if input_act == "rms_norm":
        import math
        if (type(act_weight) not in (torch.Tensor, torch.nn.Parameter)
                or act_weight.shape != (k,) or act_weight.device != sample.device
                or act_weight.dtype != sample.dtype or not act_weight.is_contiguous()
                or not isinstance(act_eps, (int, float)) or not math.isfinite(act_eps) or act_eps <= 0):
            return None
    elif act_weight is not None:
        return None
    if extended and loras is not None:
        # Fused normalization/residual must not bypass adapter semantics.
        return None
    if residual is not None:
        if (type(residual) is not torch.Tensor or type(residual_scale) is not torch.Tensor
                or residual.shape != (*sample.shape[:-1], linear.out_features)
                or residual_scale.numel() != linear.out_features
                or residual_scale.ndim == 0 or residual_scale.shape[-1] != linear.out_features
                or any(t.device != sample.device or t.dtype != sample.dtype or not t.is_contiguous()
                       for t in (residual, residual_scale))
                or residual.requires_grad or residual_scale.requires_grad):
            return None
        residual_scale = residual_scale.reshape(-1)
    elif residual_scale is not None:
        return None
    original = x
    if loras is not None:
        rows = sample.numel() // sample.shape[-1]
        element = sample.element_size()
        hidden_bytes = rows * k * element
        adapter_bytes = sum((up.numel() + down.numel()) * element for up, down, _ in loras)
        output_bytes = rows * linear.out_features * element
        # No speculative fusion when a large duplicated activation would
        # defeat its purpose or exhaust live headroom.
        if (hidden_bytes > 16 * 1024**2
                or torch.cuda.mem_get_info(sample.device)[0] < 512 * 1024**2 + 3 * hidden_bytes
                   + 2 * output_bytes + adapter_bytes):
            return None
    raw, scale = TensorWiseINT8Layout.get_plain_tensors(weight)
    bias = linear.bias
    if (raw.device != sample.device or scale.device != sample.device or raw.dtype != torch.int8
            or raw.ndim != 2 or raw.shape != (linear.out_features, k)
            or not raw.is_contiguous() or (bias is not None and
                (bias.device != sample.device or bias.dtype != sample.dtype))):
        return None
    # The private capacity predicate is version-pinned. If it changes, retain
    # the authoritative original module path rather than guess at fusion.
    from importlib.metadata import version, PackageNotFoundError
    try:
        from backend.quantization.layouts.kitchen_compat import native_abi_enabled
        if not native_abi_enabled():
            return None
        from comfy_kitchen.backends import cuda
        from comfy_kitchen import registry
        from comfy_kitchen.exceptions import NoCapableBackendError
        capacity = cuda._convrot_fused_shared_memory_fits
        max_k = cuda._CONVROT_FUSED_MAX_K
    except (ImportError, AttributeError, PackageNotFoundError):
        return None
    if k > max_k:
        return None
    # Keep all speculative allocations in the same read-only frame, so a
    # failed concatenation, projection or adapter releases its temporary
    # storage before the authoritative ordinary forward is attempted.
    from backend.execution.workspace.batch_runtime import try_readonly_optional

    def project():
        if not capacity(sample.reshape(-1, sample.shape[-1]), k, 256):
            return None
        if isinstance(x, tuple):
            if torch.cuda.mem_get_info(sample.device)[0] < 256 * 1024**2 + sum(t.numel() * t.element_size() for t in x):
                return None
            packed = torch.cat(x, dim=-1)
        else:
            packed = x
        kwargs = dict(x=packed, weight=raw, weight_scale=scale, bias=bias,
                      out_dtype = packed.dtype, convrot=True, convrot_groupsize=256,
                      input_act = input_act, input_act_weight=act_weight, input_act_eps=act_eps,
                      residual = residual, residual_scale=residual_scale)
        try:
            if registry.get_capable_backend("int8_linear", kwargs) != "cuda":
                return None
        except NoCapableBackendError:
            return None
        output = None
        if (not extended and loras is None and not isinstance(original, tuple)
                and single_gpu_flag("remaining_experiments")):
            from backend.quantization.packing.chunked_int8_projection import try_chunked_int8
            output = try_chunked_int8(linear, packed, weight, bias, input_act=input_act)
        if output is None:
            with record_region("forge::native_int8_compound" if extended else "forge::native_int8_mlp_activation"):
                output = ck.int8_linear(**kwargs)
        if loras is None:
            return output
        hidden = F.silu(original[0]).mul_(original[1]) if isinstance(original, tuple) else _eager_input_act(original, input_act)
        return apply_activation_space_lora(output, hidden, loras, owned_output=True)

    return try_readonly_optional(project, feature="native_int8_mlp_activation")
