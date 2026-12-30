# https://github.com/city96/ComfyUI-GGUF/blob/main/loader.py
# (c) City96


import logging
import os
import warnings

import gguf
import torch

TORCH_COMPATIBLE_QTYPES = (None, gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16)


def is_quantized(tensor) -> bool:
    return tensor is not None and getattr(tensor, "tensor_type", None) not in TORCH_COMPATIBLE_QTYPES


def dequantize(p: torch.nn.Parameter, dtype: torch.dtype) -> torch.Tensor:
    from backend.operations_gguf import dequantize_tensor

    return dequantize_tensor(p).to(dtype=dtype)


def _remap_qwen35_rows(weight, order, bounded):
    if bounded and weight.device.type == "cpu":
        from backend.loading.gguf.gguf_remap_tiles import permute_rows
        from backend.operations_gguf import _checkpoint_packed_rows
        rows = _checkpoint_packed_rows(weight)
        if rows is not None:
            raw = weight.data
            weight.data = permute_rows(rows, order).reshape(raw.shape).view(raw.dtype)
            return
        if weight.data.shape[0] == order.numel():
            weight.data = permute_rows(weight.data, order)
            return
    weight.data = weight.data[order]


def _remap_qwen35_columns(weight, order, bounded):
    if bounded and weight.device.type == "cpu" and len(weight.shape) == 2:
        from backend.loading.gguf.gguf_remap_tiles import permute_decoded_columns
        from backend.operations_gguf import _checkpoint_packed_rows, _row_subset
        rows = _checkpoint_packed_rows(weight)
        if rows is not None:
            def decode(start, stop):
                # Baking a tile must never mutate its mmap-backed source.
                selected = _row_subset(weight, rows[start:stop].clone())
                return dequantize(selected, torch.float16)
            return permute_decoded_columns(*weight.shape, order, decode)
        if getattr(weight, "gguf_cls", None) is None and tuple(weight.data.shape) == tuple(weight.shape):
            return permute_decoded_columns(*weight.shape, order, lambda a, b: weight.data[a:b])
    return dequantize(weight, torch.float16)[:, order]


def _remap_text_embedding(weight, architecture):
    from backend.single_gpu_fastpaths import single_gpu_flag
    # Native GGUF Qwen/T5 embedding consumers understand packed rows.
    # Keep eager behavior for unknown architectures and disabled experiments.
    if (single_gpu_flag("remaining_experiments")
            and architecture in ("qwen3", "qwen3vl", "qwen35", "t5", "t5encoder")
            and weight.device.type == "cpu"):
        from backend.operations_gguf import _checkpoint_packed_rows, quants
        if (not weight.baked and weight.computation_dtype == torch.float16
                and weight.gguf_cls not in (quants.BF16, quants.NVFP4)
                and _checkpoint_packed_rows(weight) is not None):
            # Match the old remapper's CPU FP16 dequantization, not the
            # later encoder's potentially different computation dtype.
            weight._forge_preserved_embedding_fp16 = True
            return weight
    from backend.operations_gguf import try_bounded_checkpoint_decode
    dense = try_bounded_checkpoint_decode(weight)
    if dense is not None:
        return torch.nn.Parameter(dense, requires_grad=False)
    return weight.dequantize_as_pytorch_parameter()


def _reverse_qwen35(sd: dict[str, torch.Tensor], num_k_heads: int):
    from backend.single_gpu_fastpaths import single_gpu_flag
    bounded = single_gpu_flag("remaining_experiments")
    plain = lambda x: dequantize(x, torch.float32).as_subclass(torch.Tensor)

    for key in list(sd.keys()):
        if key.endswith("norm.weight") and not key.endswith("linear_attn.norm.weight"):
            sd[key] = plain(sd[key]) - 1.0
        elif key.endswith("linear_attn.A_log"):
            sd[key] = torch.log(-plain(sd[key]))
        elif key.endswith("linear_attn.conv1d.weight"):
            sd[key] = plain(sd[key]).unsqueeze(1)

    for key in [k for k in sd.keys() if k.endswith("linear_attn.A_log")]:
        prefix = key[: -len("A_log")]
        num_v_heads = sd[key].shape[0]
        head_v_dim = sd[f"{prefix}norm.weight"].shape[0]
        perm = lambda d: torch.arange(num_v_heads * d).reshape(num_v_heads // num_k_heads, num_k_heads, d).transpose(0, 1).flatten()
        v_perm = perm(head_v_dim)

        for name in ("in_proj_qkv.weight", "conv1d.weight", "in_proj_z.weight"):
            t = sd[f"{prefix}{name}"]
            offset = t.shape[0] - v_perm.shape[0]
            _remap_qwen35_rows(t, torch.cat([torch.arange(offset), offset + v_perm]), bounded)
        for name in ("in_proj_a.weight", "in_proj_b.weight", "A_log", "dt_bias"):
            t = sd[f"{prefix}{name}"]
            _remap_qwen35_rows(t, perm(1), bounded)

        sd[f"{prefix}out_proj.weight"] = _remap_qwen35_columns(sd[f"{prefix}out_proj.weight"], v_perm, bounded)

    return sd


def gguf_remapping(state_dict: dict[str, torch.Tensor], metadata: dict) -> dict[str, torch.Tensor]:
    architecture = (metadata.get("general.architecture") or "").lower()

    if metadata.get("general.architecture", None) == "qwen35":
        qwen_35_format = {
            "blk.": "model.language_model.layers.",
            "attn_norm": "input_layernorm",
            "post_attention_norm": "post_attention_layernorm",
            "attn_q_norm.": "self_attn.q_norm.",
            "attn_k_norm.": "self_attn.k_norm.",
            "attn_qkv": "linear_attn.in_proj_qkv",
            "attn_gate": "linear_attn.in_proj_z",
            "attn_q.": "self_attn.q_proj.",
            "attn_k.": "self_attn.k_proj.",
            "attn_v.": "self_attn.v_proj.",
            "attn_output": "self_attn.o_proj",
            "ssm_alpha": "linear_attn.in_proj_a",
            "ssm_beta": "linear_attn.in_proj_b",
            "ssm_out": "linear_attn.out_proj",
            "ssm_norm": "linear_attn.norm",
            "ssm_conv1d": "linear_attn.conv1d",
            "ssm_dt.bias": "linear_attn.dt_bias",
            "ssm_a": "linear_attn.A_log",
            "ffn_up": "mlp.up_proj",
            "ffn_down": "mlp.down_proj",
            "ffn_gate": "mlp.gate_proj",
            "token_embd": "model.language_model.embed_tokens",
            "output_norm": "model.language_model.norm",
            "output.weight": "lm_head.weight",
        }
        new_sd = {}
        for k, v in state_dict.items():
            for s, d in qwen_35_format.items():
                k = k.replace(s, d)
            new_sd[k] = v
        new_sd["model.language_model.embed_tokens.weight"] = _remap_text_embedding(new_sd["model.language_model.embed_tokens.weight"], architecture)
        state_dict.clear()
        state_dict = _reverse_qwen35(new_sd, int(metadata["qwen35.ssm.group_count"]))

    if "enc.blk.0.attn_k.weight" in state_dict:
        gguf_t5_format = {
            "enc.": "encoder.",
            ".blk.": ".block.",
            "token_embd": "shared",
            "output_norm": "final_layer_norm",
            "attn_q": "layer.0.SelfAttention.q",
            "attn_k": "layer.0.SelfAttention.k",
            "attn_v": "layer.0.SelfAttention.v",
            "attn_o": "layer.0.SelfAttention.o",
            "attn_norm": "layer.0.layer_norm",
            "attn_rel_b": "layer.0.SelfAttention.relative_attention_bias",
            "ffn_up": "layer.1.DenseReluDense.wi_1",
            "ffn_down": "layer.1.DenseReluDense.wo",
            "ffn_gate": "layer.1.DenseReluDense.wi_0",
            "ffn_norm": "layer.1.layer_norm",
        }
        new_sd = {}
        for k, v in state_dict.items():
            for s, d in gguf_t5_format.items():
                k = k.replace(s, d)
            new_sd[k] = v
        new_sd["shared.weight"] = _remap_text_embedding(new_sd["shared.weight"], architecture)
        state_dict.clear()
        state_dict = new_sd

    if "blk.0.attn_norm.weight" in state_dict:
        gguf_llm_format = {
            "blk.": "model.layers.",
            "attn_norm": "input_layernorm",
            "attn_q_norm.": "self_attn.q_norm.",
            "attn_k_norm.": "self_attn.k_norm.",
            "attn_v_norm.": "self_attn.v_norm.",
            "attn_q": "self_attn.q_proj",
            "attn_k": "self_attn.k_proj",
            "attn_v": "self_attn.v_proj",
            "attn_output": "self_attn.o_proj",
            "ffn_up": "mlp.up_proj",
            "ffn_down": "mlp.down_proj",
            "ffn_gate": "mlp.gate_proj",
            "ffn_norm": "post_attention_layernorm",
            "token_embd": "model.embed_tokens",
            "output_norm": "model.norm",
            "output.weight": "lm_head.weight",
        }
        if architecture == "gemma3":
            gguf_llm_format.update(
                {
                    "ffn_norm": "pre_feedforward_layernorm",
                    "post_ffw_norm": "post_feedforward_layernorm",
                    "post_attention_norm": "post_attention_layernorm",
                }
            )
        new_sd = {}
        for k, v in state_dict.items():
            for s, d in gguf_llm_format.items():
                k = k.replace(s, d)
            new_sd[k] = v
        new_sd["model.embed_tokens.weight"] = _remap_text_embedding(new_sd["model.embed_tokens.weight"], architecture)
        state_dict.clear()
        state_dict = new_sd

        if architecture == "gemma3":
            state_dict = _gemma3_norm_corrections(state_dict)

    if "v.patch_embd.weight.1" in state_dict:
        w1 = dequantize(state_dict.pop("v.patch_embd.weight"), torch.float32)
        w2 = dequantize(state_dict.pop("v.patch_embd.weight.1"), torch.float32)
        state_dict["v.patch_embd.weight"] = torch.stack([w1, w2], dim=2)

    if any(key.startswith(("mm.", "v.")) for key in state_dict):
        gguf_clip_vision_format = {
            "v.patch_embd": "visual.patch_embed.proj",
            "v.blk.": "visual.blocks.",
            "attn_out.": "attn.proj.",
            "ln1.": "norm1.",
            "ln2.": "norm2.",
        }
        if metadata.get("clip.projector_type") == "qwen3vl_merger":
            gguf_clip_vision_format.update(
                {
                    "mm.0.": "visual.merger.linear_fc1.",
                    "mm.2.": "visual.merger.linear_fc2.",
                    "v.post_ln.": "visual.merger.norm.",
                    "v.position_embd.": "visual.pos_embed.",
                    "attn_qkv.": "attn.qkv.",
                    "ffn_up.": "mlp.linear_fc1.",
                    "ffn_down.": "mlp.linear_fc2.",
                }
            )
        else:
            gguf_clip_vision_format.update(
                {
                    "mm.": "visual.merger.mlp.",
                    "v.post_ln.": "visual.merger.ln_q.",
                    "ffn_up": "mlp.up_proj",
                    "ffn_down": "mlp.down_proj",
                    "ffn_gate": "mlp.gate_proj",
                }
            )
        new_sd = {}
        for k, v in state_dict.items():
            for s, d in gguf_clip_vision_format.items():
                k = k.replace(s, d)
            new_sd[k] = v
        state_dict.clear()
        state_dict = new_sd

        if architecture == "qwen3vl":
            state_dict = {
                key if key.startswith("model.") else f"model.{key}": value
                for key, value in state_dict.items()
            }

    vision_prefix = "model." if "model.visual.blocks.0.attn_q.weight" in state_dict else ""
    if f"{vision_prefix}visual.blocks.0.attn_q.weight" in state_dict:
        attns = {}

        _keys = list(state_dict.keys())
        _sd = {}

        for k in _keys:
            if any(x in k for x in ["attn_q", "attn_k", "attn_v"]):
                k_attn, k_name = k.rsplit(".attn_", 1)
                k_attn += ".attn.qkv." + k_name.split(".")[-1]
                if k_attn not in attns:
                    attns[k_attn] = {}
                value = state_dict.pop(k)
                dtype = torch.bfloat16 if getattr(value, "gguf_cls", None) is not None else torch.float16
                attns[k_attn][k_name] = dequantize(value, dtype)
            else:
                _sd[k] = state_dict.pop(k)

        del state_dict
        state_dict = _sd

        for k, v in attns.items():
            suffix = k.split(".")[-1]
            state_dict[k] = torch.cat(
                [
                    v[f"q.{suffix}"],
                    v[f"k.{suffix}"],
                    v[f"v.{suffix}"],
                ],
                dim=0,
            )

        del attns

    return state_dict


def get_orig_shape(reader: gguf.GGUFReader, tensor_name: str) -> torch.Size | None:
    field_key = f"comfy.gguf.orig_shape.{tensor_name}"
    field = reader.get_field(field_key)
    if field is None:
        return None
    if len(field.types) == 2 and field.types[0] == gguf.GGUFValueType.ARRAY and field.types[1] == gguf.GGUFValueType.INT32:
        return torch.Size(tuple(int(field.parts[part_idx][0]) for part_idx in field.data))
    return None


# Upstream-compatible architecture metadata and standalone text-encoder helpers.
logger = logging.getLogger("loader_gguf")
IMAGE_ARCHITECTURES = frozenset({
    "flux", "sd1", "sdxl", "sd3", "aura", "hidream", "cosmos",
    "ltxv", "hyvid", "wan", "lumina2", "qwen_image",
})
TEXT_ARCHITECTURES = frozenset({
    "t5", "t5encoder", "llama", "qwen2vl", "qwen3", "qwen3vl", "gemma3",
})
VISION_TYPES = frozenset({"clip-vision", "mmproj"})


def _decode_field_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8")
    if hasattr(value, "tobytes"):
        return value.tobytes().decode("utf-8")
    return str(value)


def _field_value(field, index=None):
    if field is None or not field.data:
        return None
    value = field.parts[field.data[-1] if index is None else index]
    if field.types and field.types[-1] == gguf.GGUFValueType.STRING:
        return _decode_field_text(value)
    if hasattr(value, "item"):
        value = value.item()
    return value


def get_field(reader: gguf.GGUFReader, field_name: str, field_type):
    field = reader.get_field(field_name)
    if field is None:
        return None
    value = _field_value(field)
    if field_type is str:
        return str(value)
    if field_type in (int, float, bool):
        return field_type(value)
    raise TypeError(f"Unsupported GGUF field type: {field_type}")


def get_list_field(reader: gguf.GGUFReader, field_name: str, field_type):
    field = reader.get_field(field_name)
    if field is None:
        return None
    values = [_field_value(field, part_index) for part_index in field.data]
    if field_type is str:
        return tuple(str(value) for value in values)
    if field_type in (int, float, bool):
        return tuple(field_type(value) for value in values)
    raise TypeError(f"Unsupported GGUF list field type: {field_type}")


def get_gguf_metadata(reader: gguf.GGUFReader) -> dict:
    metadata = {}
    for field_name in reader.fields:
        field = reader.get_field(field_name)
        if field is None or len(field.types) != 1:
            continue
        try:
            value_type = field.types[0]
            if value_type == gguf.GGUFValueType.STRING:
                metadata[field_name] = get_field(reader, field_name, str)
            elif value_type == gguf.GGUFValueType.INT32:
                metadata[field_name] = get_field(reader, field_name, int)
            elif value_type == gguf.GGUFValueType.FLOAT32:
                metadata[field_name] = get_field(reader, field_name, float)
            elif value_type == gguf.GGUFValueType.BOOL:
                metadata[field_name] = get_field(reader, field_name, bool)
        except (TypeError, ValueError, UnicodeDecodeError):
            logger.debug("Unable to decode GGUF metadata field %s", field_name, exc_info=True)
    return metadata


def _validate_architecture(architecture: str | None, model_type: str | None, *, is_text_model: bool) -> None:
    if architecture in (None, "pig", "cow"):
        if is_text_model:
            raise ValueError("GGUF text encoder has no compatible architecture metadata")
        return
    supported = TEXT_ARCHITECTURES if is_text_model else IMAGE_ARCHITECTURES
    if architecture not in supported and not (is_text_model and model_type in VISION_TYPES):
        kind = "text encoder" if is_text_model else "diffusion model"
        raise ValueError(f"Unsupported GGUF {kind} architecture: {architecture}")


def gguf_sd_loader(path: os.PathLike, handle_prefix: str | None = None, *, is_text_model=False, strict_architecture=False):
    """Read a GGUF file as Forge-compatible quantized parameters."""
    reader = gguf.GGUFReader(path)
    architecture = get_field(reader, "general.architecture", str)
    model_type = get_field(reader, "general.type", str)
    if strict_architecture:
        _validate_architecture(architecture, model_type, is_text_model=is_text_model)

    tensor_names = {str(tensor.name) for tensor in reader.tensors}
    has_prefix = bool(handle_prefix and any(name.startswith(handle_prefix) for name in tensor_names))
    prefix_length = len(handle_prefix or "")
    state_dict = {}
    qtype_counts = {}

    from backend.operations_gguf import ParameterGGUF
    for tensor in reader.tensors:
        tensor_name = str(tensor.name)
        if has_prefix:
            if not tensor_name.startswith(handle_prefix):
                continue
            state_key = tensor_name[prefix_length:]
        else:
            state_key = tensor_name

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            torch_tensor = torch.from_numpy(tensor.data)

        shape = get_orig_shape(reader, tensor_name)
        if shape is None:
            shape = torch.Size(tuple(int(value) for value in reversed(tensor.shape)))
        if tensor.tensor_type in {gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16}:
            torch_tensor = torch_tensor.view(*shape)

        parameter = ParameterGGUF(torch_tensor, tensor_type=tensor.tensor_type, tensor_shape=shape)
        if len(shape) <= 1 and tensor.tensor_type == gguf.GGMLQuantizationType.BF16:
            parameter = dequantize(parameter, dtype=torch.float32)
        state_dict[state_key] = parameter

        type_name = getattr(tensor.tensor_type, "name", repr(tensor.tensor_type))
        qtype_counts[type_name] = qtype_counts.get(type_name, 0) + 1

    quantized = {key: value for key, value in state_dict.items() if getattr(value, "gguf_cls", None) is not None}
    if quantized:
        largest_key = max(quantized, key=lambda key: quantized[key].numel())
        quantized[largest_key].is_largest_weight = True
    logger.info("GGUF architecture=%s type=%s qtypes=%s", architecture, model_type, qtype_counts)
    return state_dict, {"arch_str": architecture, "type_str": model_type, "metadata": get_gguf_metadata(reader)}


def _gemma3_norm_corrections(state_dict):
    patterns = (
        "input_layernorm.weight", "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight",
        "self_attn.q_norm.weight", "self_attn.k_norm.weight", "model.norm.weight",
    )
    for key in list(state_dict):
        if any(pattern in key for pattern in patterns):
            value = state_dict[key]
            if getattr(value, "gguf_cls", None) is not None:
                value = dequantize(value, dtype=torch.float32)
            state_dict[key] = value.float() - 1.0
    return state_dict


def gguf_clip_loader(path: os.PathLike) -> dict[str, torch.Tensor]:
    """Load and remap a standalone GGUF text encoder for Forge."""
    state_dict, extra = gguf_sd_loader(path, is_text_model=True, strict_architecture=True)
    return gguf_remapping(state_dict, extra.get("metadata", {}))
