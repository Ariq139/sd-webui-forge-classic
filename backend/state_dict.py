import json

import torch


def load_state_dict(model: torch.nn.Module, sd: dict[str, torch.Tensor], ignore_errors: list[str] = [], log_name: str = None, ignore_start: str | list[str] = None, *, consume=False, preserve_embedding_dtype: bool = True):
    from backend.loading.checkpoint.consuming_loader import can_consume, consume_state_dict
    from backend.single_gpu_fastpaths import single_gpu_flag

    is_meta = any(p.is_meta for p in model.parameters())
    consume = (consume and single_gpu_flag("memory_safeguards") and can_consume(model, sd)
               # Custom non-leaf loaders can depend on normalization of
               # descendants before they run; keep those on the native path.
               and all(not m._modules or type(m)._load_from_state_dict is torch.nn.Module._load_from_state_dict
                       for m in model.modules()))
    from backend.loading.checkpoint.metadata_checkpoint import DeferredTensor, materialize_component, materialize_entry
    deferred = any(type(value) is DeferredTensor for value in sd.values())
    if deferred and not consume:
        # Hooks and custom non-leaf loaders keep their original eager contract.
        materialize_component(sd)
    # Prepare the destination dtype from metadata without eagerly reading
    # DeferredTensor payloads. The consuming loader still owns materialization.
    from backend.operations import ForgeOperations
    for name, module in model.named_modules():
        if (not isinstance(module, ForgeOperations.Embedding) or not module.parameters_manual_cast
                or module.weight is None):
            continue
        prefix = f"{name}." if name else ""
        entry = sd.get(prefix + "weight")
        if (entry is None or entry.shape != module.weight.shape
                or prefix + "comfy_quant" in sd or getattr(entry, "gguf_cls", None) is not None):
            continue
        out_dtype = getattr(module, "out_dtype", None) or module.weight.dtype
        storage_dtype = entry.dtype if preserve_embedding_dtype and entry.dtype in (torch.float16, torch.bfloat16) else out_dtype
        if storage_dtype != module.weight.dtype:
            module.weight = torch.nn.Parameter(torch.empty_like(module.weight, dtype=storage_dtype),
                                                requires_grad=module.weight.requires_grad)
        module.out_dtype = out_dtype if storage_dtype != out_dtype else None

    target_dtypes = {name: value.dtype for name, value in model.named_parameters()}
    target_dtypes.update((name, value.dtype) for name, value in model.named_buffers())
    gguf_keys = {name for name, tensor in sd.items()
                 if name in target_dtypes and getattr(tensor, "gguf_cls", None) is not None}
    if gguf_keys:
        from backend.loader_gguf import dequantize
        from backend.operations import ForgeOperationsGGUF
        gguf_layers = (ForgeOperationsGGUF.Linear, ForgeOperationsGGUF.Conv2d, ForgeOperationsGGUF.Embedding)
        gguf_keys = {name for name in gguf_keys
                     if not isinstance(model.get_submodule(name.rpartition(".")[0]), gguf_layers)}

    def normalize(name, entry):
        dtype = target_dtypes.get(name)
        if name in gguf_keys:
            entry = dequantize(entry, dtype=dtype)
        if is_meta and dtype is not None and entry.dtype != dtype and getattr(entry, "gguf_cls", None) is None:
            entry = entry.to(dtype)
        return entry

    if consume:
        materialize = materialize_entry if deferred else None
        if deferred and single_gpu_flag("resident_weight_transfers"):
            from backend.nn.krea import SingleStreamDiT
            generalized = single_gpu_flag("experimental_memory_optimizations")
            if (type(model) is SingleStreamDiT or generalized) and not is_meta:
                packed_dtypes = ((torch.int8, torch.uint8, torch.float8_e4m3fn, torch.float8_e5m2,
                                  getattr(torch, "float8_e8m0fnu", None)) if generalized else (torch.int8,))
                def materialize(value):
                    if type(value) is DeferredTensor and value.dtype in packed_dtypes and value.ndim == 2:
                        with torch.inference_mode(False), torch.no_grad():
                            return value.materialize()
                    return materialize_entry(value)
        direct_read = None
        if deferred and not is_meta and single_gpu_flag("experimental_memory_optimizations"):
            from backend.operations import ForgeOperations
            from backend.loading.storage.checkpoint_destination import read_native_destination
            if not torch.__future__.get_swap_module_params_on_conversion():
                def direct_read(module, name, value):
                    if (type(value) is DeferredTensor and name == "weight"
                            and type(module) in (torch.nn.Linear, ForgeOperations.Linear)
                            and not module._modules):
                        return read_native_destination(value, module.weight)
                    return None
        missing, unexpected = consume_state_dict(model, sd, assign=is_meta, normalize=normalize,
                                                 materialize = materialize, direct_read=direct_read)
    else:
        for name in target_dtypes:
            if name in sd:
                sd[name] = normalize(name, sd[name])
        missing, unexpected = model.load_state_dict(sd, strict=False, assign=is_meta)

    if is_meta:
        for module in model.modules():
            for name, param in module._parameters.items():
                if param is not None and param.is_meta:
                    module._parameters[name] = torch.nn.Parameter(torch.zeros(param.shape, dtype=param.dtype), requires_grad=False)
            for name, buffer in module._buffers.items():
                if buffer is not None and buffer.is_meta:
                    module._buffers[name] = torch.zeros(buffer.shape, dtype=buffer.dtype)

    missing = [x for x in missing if x not in ignore_errors]
    unexpected = [x for x in unexpected if x not in ignore_errors]

    if ignore_start is not None:
        prefixes = (ignore_start,) if isinstance(ignore_start, str) else tuple(ignore_start)
        missing = [x for x in missing if not x.startswith(prefixes)]
        unexpected = [x for x in unexpected if not x.startswith(prefixes)]

    unexpected = [x for x in unexpected if "comfy_attention" not in x]

    log_name = log_name or type(model).__name__
    if len(missing) > 0:
        print(f"{log_name} Missing: {missing}")
    if len(unexpected) > 0:
        print(f"{log_name} Unexpected: {unexpected}")


def state_dict_has(sd, prefix):
    return any(x.startswith(prefix) for x in sd.keys())


def filter_state_dict_with_prefix(sd, prefix, new_prefix=""):
    new_sd = {}

    for k, v in list(sd.items()):
        if k.startswith(prefix):
            new_sd[new_prefix + k[len(prefix) :]] = v
            del sd[k]

    return new_sd


def try_filter_state_dict(sd, prefix_list, new_prefix=""):
    for prefix in prefix_list:
        if state_dict_has(sd, prefix):
            return filter_state_dict_with_prefix(sd, prefix, new_prefix)
    return {}


def transformers_convert(sd, prefix_from, prefix_to, number):
    keys_to_replace = {
        "{}positional_embedding": "{}embeddings.position_embedding.weight",
        "{}token_embedding.weight": "{}embeddings.token_embedding.weight",
        "{}ln_final.weight": "{}final_layer_norm.weight",
        "{}ln_final.bias": "{}final_layer_norm.bias",
    }

    for k in keys_to_replace:
        x = k.format(prefix_from)
        if x in sd:
            sd[keys_to_replace[k].format(prefix_to)] = sd.pop(x)

    resblock_to_replace = {
        "ln_1": "layer_norm1",
        "ln_2": "layer_norm2",
        "mlp.c_fc": "mlp.fc1",
        "mlp.c_proj": "mlp.fc2",
        "attn.out_proj": "self_attn.out_proj",
    }

    for resblock in range(number):
        for x in resblock_to_replace:
            for y in ["weight", "bias"]:
                k = "{}transformer.resblocks.{}.{}.{}".format(prefix_from, resblock, x, y)
                k_to = "{}encoder.layers.{}.{}.{}".format(prefix_to, resblock, resblock_to_replace[x], y)
                if k in sd:
                    sd[k_to] = sd.pop(k)

        for y in ["weight", "bias"]:
            k_from = "{}transformer.resblocks.{}.attn.in_proj_{}".format(prefix_from, resblock, y)
            if k_from in sd:
                weights = sd.pop(k_from)
                shape_from = weights.shape[0] // 3
                for x in range(3):
                    p = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
                    k_to = "{}encoder.layers.{}.{}.{}".format(prefix_to, resblock, p[x], y)
                    sd[k_to] = weights[shape_from * x : shape_from * (x + 1)]
    return sd


def state_dict_key_replace(state_dict, keys_to_replace):
    for x in keys_to_replace:
        if x in state_dict:
            state_dict[keys_to_replace[x]] = state_dict.pop(x)
    return state_dict


def state_dict_prefix_replace(state_dict, replace_prefix, filter_keys=False):
    if filter_keys:
        out = {}
    else:
        out = state_dict
    for rp in replace_prefix:
        replace = list(map(lambda a: (a, "{}{}".format(replace_prefix[rp], a[len(rp) :])), filter(lambda a: a.startswith(rp), state_dict.keys())))
        for x in replace:
            w = state_dict.pop(x[0])
            out[x[1]] = w
    return out


def _ensure_nvfp4_markers(state_dict: dict[str, torch.Tensor]) -> bool:
    """Recognize native NVFP4 weights even when exporters omit its marker."""
    found = False
    marker = json.dumps({"format": "nvfp4"}).encode("utf-8")
    for scale_key in list(state_dict):
        if not scale_key.endswith(".weight_scale_2"):
            continue

        layer = scale_key[: -len(".weight_scale_2")]
        weight_key = f"{layer}.weight"
        block_scale_key = f"{layer}.weight_scale"
        weight = state_dict.get(weight_key)
        block_scale = state_dict.get(block_scale_key)
        if not isinstance(weight, torch.Tensor) or not isinstance(block_scale, torch.Tensor):
            continue
        if weight.dtype != torch.uint8 or weight.ndim != 2:
            continue

        found = True
        marker_key = f"{layer}.comfy_quant"
        marker_value = state_dict.get(marker_key)
        replace_marker = marker_value is None
        if isinstance(marker_value, torch.Tensor):
            try:
                marker_data = json.loads(marker_value.detach().cpu().numpy().tobytes())
                replace_marker = marker_data.get("format") in {"fp8", "fp8_e4m3", "float8_e4m3fn", "float8_e5m2"}
            except (TypeError, ValueError, json.JSONDecodeError):
                replace_marker = False
        if replace_marker:
            state_dict[marker_key] = torch.tensor(list(marker), dtype=torch.uint8)
    return found


def _ensure_quantization_markers(state_dict: dict[str, torch.Tensor]) -> bool:
    """Recover markers from common native quantized tensor signatures."""
    found = _ensure_nvfp4_markers(state_dict)
    fp8_dtypes = {torch.float8_e4m3fn, torch.float8_e5m2}
    mxfp8_scale_dtype = getattr(torch, "float8_e8m0fnu", None)

    for weight_key in list(state_dict):
        if not weight_key.endswith(".weight"):
            continue

        weight = state_dict.get(weight_key)
        if not isinstance(weight, torch.Tensor):
            continue

        layer = weight_key[: -len("weight")]
        marker_key = f"{layer}comfy_quant"
        if marker_key in state_dict:
            continue

        scale = state_dict.get(f"{layer}weight_scale")
        scale_2 = state_dict.get(f"{layer}weight_scale_2")
        weight_zero = state_dict.get(f"{layer}weight_zero")
        if weight_zero is None:
            weight_zero = state_dict.get(f"{layer}weight_zeros")
        relative_scale = state_dict.get(f"{layer}weight_s_rel")
        channel_scale = state_dict.get(f"{layer}weight_s_channel")
        quant_format = None

        if weight.dtype == torch.uint8 and weight.ndim == 2 and scale_2 is not None and scale is not None:
            quant_format = "nvfp4"
        elif weight.dtype == torch.int8 and scale is not None and weight_zero is not None:
            quant_format = "awq_w4a16"
        elif weight.dtype == torch.int8 and relative_scale is not None and channel_scale is not None:
            quant_format = "asym_w4a8_int8"
        elif mxfp8_scale_dtype is not None and isinstance(scale, torch.Tensor) and scale.dtype == mxfp8_scale_dtype:
            quant_format = "mxfp8"
        elif weight.dtype == torch.float8_e4m3fn and isinstance(scale, torch.Tensor) and scale.dtype == torch.uint8 and scale.ndim == 2:
            quant_format = "mxfp8"
        elif weight.dtype in fp8_dtypes and scale is not None:
            quant_format = "float8_e5m2" if weight.dtype == torch.float8_e5m2 else "float8_e4m3fn"
        elif weight.dtype == torch.int8 and scale is not None:
            quant_format = "int8_tensorwise"
        elif weight.dtype == torch.uint8 and scale is not None:
            # Legacy FP8 exporters stored the raw bytes in uint8 tensors.
            quant_format = "float8_e4m3fn"

        if quant_format is None:
            continue

        marker = json.dumps({"format": quant_format}).encode("utf-8")
        state_dict[marker_key] = torch.tensor(list(marker), dtype=torch.uint8)
        found = True

    return found


def detect_quantization(state_dict: dict[str, torch.Tensor], *, is_unet: bool = False) -> dict | None:
    from backend.quant_ops import QUANT_ALGOS

    _ensure_quantization_markers(state_dict)
    counts: dict[str, int] = {}
    for key, value in state_dict.items():
        if not key.endswith(".comfy_quant"):
            continue
        try:
            quant_format = json.loads(value.detach().cpu().numpy().tobytes())["format"]
        except (AttributeError, TypeError, ValueError, KeyError, json.JSONDecodeError):
            continue
        if quant_format in QUANT_ALGOS:
            counts[quant_format] = counts.get(quant_format, 0) + 1

    if counts:
        layout = QUANT_ALGOS[max(counts, key=counts.get)]["comfy_tensor_layout"]
        return {"mixed_ops": True, "TE": not is_unet, "layout": layout}

    if any(k.endswith(".comfy_quant") for k in state_dict):
        return {"mixed_ops": True, "TE": not is_unet}
    return None


def _quantization_metadata(metadata: dict) -> dict:
    raw = (metadata or {}).get("_quantization_metadata")
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return {}
    return raw if isinstance(raw, dict) else {}


def _detect_prefix(sd: list[str], meta: str) -> str:
    name = ""

    for key in sd:
        if key.endswith(f"{meta}.weight"):
            name = key
            break

    return name.replace(f"{meta}.weight", "")


def convert_quantization(state_dict: dict[str, torch.Tensor], metadata: dict) -> tuple[dict[str, torch.Tensor], dict]:
    # https://github.com/Comfy-Org/ComfyUI/blob/v0.19.0/comfy/utils.py#L1358
    if metadata is None:
        metadata = {}

    if "_quantization_metadata" in metadata:
        quant_metadata = _quantization_metadata(metadata)
    else:
        model_prefix = None

        for key in state_dict.keys():
            if key.endswith("scaled_fp8"):
                model_prefix = key.replace("scaled_fp8", "")
                break

        if model_prefix is None:
            return state_dict, metadata

        scaled_fp8_key = "{}scaled_fp8".format(model_prefix)
        scaled_fp8_weight = state_dict[scaled_fp8_key]
        scaled_fp8_dtype = scaled_fp8_weight.dtype
        if scaled_fp8_dtype is torch.float32:
            scaled_fp8_dtype = torch.float8_e4m3fn

        if scaled_fp8_weight.nelement() == 2:
            full_precision_matrix_mult = True
        else:
            full_precision_matrix_mult = False

        out_sd = {}
        layers = {}
        for k in list(state_dict.keys()):
            if k == scaled_fp8_key:
                continue
            if not k.startswith(model_prefix):
                out_sd[k] = state_dict[k]
                continue
            k_out = k
            w = state_dict.pop(k)
            layer = None
            if k_out.endswith(".scale_weight"):
                layer = k_out[: -len(".scale_weight")]
                k_out = "{}.weight_scale".format(layer)

            if layer is not None:
                layer_conf = {"format": "float8_e4m3fn"}
                if full_precision_matrix_mult:
                    layer_conf["full_precision_matrix_mult"] = full_precision_matrix_mult
                layers[layer] = layer_conf

            if k_out.endswith(".scale_input"):
                layer = k_out[: -len(".scale_input")]
                k_out = "{}.input_scale".format(layer)
                if w.item() == 1.0:
                    continue

            out_sd[k_out] = w

        state_dict = out_sd
        quant_metadata = {"layers": layers}

    if layers := quant_metadata.get("layers", None):
        prefix = _detect_prefix(state_dict.keys(), next(iter(layers.keys())))
        for k, v in layers.items():
            state_dict[f"{prefix}{k}.comfy_quant"] = torch.tensor(list(json.dumps(v).encode("utf-8")), dtype=torch.uint8)

    return state_dict, metadata
