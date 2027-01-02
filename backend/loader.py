import importlib
import json
import logging
import os.path
import re
from functools import partial
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from backend.diffusion_engine.base import ForgeDiffusionEngine

import torch
import yaml
try:
    from transformers.initialization import no_init_weights
except ImportError:
    from transformers.modeling_utils import no_init_weights

import backend.args
from backend import memory_management, utils
from backend.diffusion_engine.anima import Anima
from backend.diffusion_engine.chroma import Chroma
from backend.diffusion_engine.flux import Flux
from backend.diffusion_engine.flux2 import Flux2
from backend.diffusion_engine.krea import Krea2
from backend.diffusion_engine.lumina import Lumina2
from backend.diffusion_engine.moss_image import MOSSImage
from backend.diffusion_engine.mugen import Mugen
from backend.diffusion_engine.pid import PiD
from backend.diffusion_engine.qwen import QwenImage
from backend.diffusion_engine.qwen21 import QwenImage21
from backend.diffusion_engine.sd15 import StableDiffusion
from backend.diffusion_engine.sdxl import StableDiffusionXL, StableDiffusionXLRefiner
from backend.diffusion_engine.wan import Wan
from backend.diffusion_engine.zimage import ZImage
from backend.logging import setup_logger
from backend.performance.preparation_timing import phase, timed
from backend.operations import using_forge_operations
from backend.state_dict import (
    convert_quantization,
    detect_quantization,
    load_state_dict,
    state_dict_prefix_replace,
    try_filter_state_dict,
)
from backend.utils import (
    beautiful_print_gguf_state_dict_statics,
    load_torch_file,
    read_arbitrary_config,
)
from modules_forge.packages.comfy.utils import convert_diffusers_mmdit

possible_models: tuple["ForgeDiffusionEngine"] = (StableDiffusion, StableDiffusionXLRefiner, StableDiffusionXL, Mugen, Chroma, Flux, Flux2, Wan, QwenImage, QwenImage21, Krea2, Lumina2, ZImage, Anima, PiD, MOSSImage)

logger = logging.getLogger("loader")
setup_logger(logger)

HF = os.path.join(os.path.dirname(__file__), "huggingface")


def _normalize_vae_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize standalone VAE keys before architecture detection."""
    if not state_dict:
        return state_dict

    state_dict = dict(state_dict)
    for prefix in ("vae.", "first_stage_model."):
        if any(key.startswith(prefix) for key in state_dict):
            state_dict = state_dict_prefix_replace(state_dict, {prefix: ""}, filter_keys=True)
            break

    # Match ComfyUI's standalone Diffusers VAE conversion.
    if "decoder.up_blocks.0.resnets.0.norm1.weight" in state_dict:
        from modules_forge.packages.huggingface_guess.diffusers_convert import convert_vae_state_dict

        state_dict = convert_vae_state_dict(state_dict)

    # Flatten Flux.2's nested Diffusers prefixes.
    if "decoder.post_quant_conv.weight" in state_dict:
        state_dict = state_dict_prefix_replace(
            state_dict,
            {"decoder.post_quant_conv.": "post_quant_conv.", "encoder.quant_conv.": "quant_conv."},
        )

    return state_dict


def _detect_vae_format(state_dict: dict[str, torch.Tensor]) -> str | None:
    """Return the local VAE architecture represented by a state dict."""
    keys = state_dict.keys()

    # Wan 2.1/Qwen Image causal VAE signature, also used by Anima.
    if "decoder.middle.0.residual.0.gamma" in keys and "encoder.conv1.weight" in keys:
        return "wan21"

    # Qwen's 2D derivative uses Conv2d plus the quant/post-quant pair.
    if "post_quant_conv.weight" in keys and (
        "encoder.down_blocks.0.resnets.0.norm1.gamma" in keys
        or "decoder.mid_block.resnets.0.norm1.gamma" in keys
    ):
        return "qwen2d"

    # Flux.2 uses a distinct quant/post-quant VAE signature.
    if "post_quant_conv.weight" in keys:
        return "flux2"

    # Flux.1 uses the classic mid.attn_1 layout without post_quant_conv.
    if "decoder.mid.attn_1.k.weight" in keys:
        return "flux"

    if "decoder.conv_in.weight" in keys:
        return "standard"

    return None


def _detected_vae_config(vae_format: str) -> dict:
    config_paths = {
        "wan21": os.path.join(HF, "Wan-AI", "Wan2.1-T2V-14B", "vae", "config.json"),
        "qwen2d": os.path.join(HF, "Qwen", "Qwen-Image", "vae", "config.json"),
    }
    path = config_paths.get(vae_format)
    if path is None:
        return {}
    try:
        with open(path, encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, ValueError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def _infer_flat_vae_layout(state_dict: dict[str, torch.Tensor], prefix: str, base_dim: int, residual_marker: str, output_suffix: str, temporal: bool = False) -> dict:
    modules = {}
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)\.")
    for key in state_dict:
        match = pattern.match(key)
        if match:
            modules.setdefault(int(match.group(1)), []).append(key)

    stage_dims = []
    stage_blocks = []
    attention_scales = []
    temporal_downsample = []
    current_dim = None
    block_count = 0
    scale = 1.0
    for index in sorted(modules):
        keys = modules[index]
        if any(f"{prefix}{index}.resample." in key for key in keys):
            if current_dim is not None:
                stage_dims.append(current_dim)
                stage_blocks.append(block_count)
                current_dim = None
                block_count = 0
            if temporal:
                temporal_downsample.append(any(f"{prefix}{index}.time_conv." in key for key in keys))
            scale /= 2.0
            continue

        if any(key.endswith(residual_marker) for key in keys):
            output_key = next((key for key in keys if key.endswith(output_suffix)), None)
            if output_key is not None:
                current_dim = int(state_dict[output_key].shape[0])
                block_count += 1
        if any("to_qkv.weight" in key for key in keys):
            attention_scales.append(scale)

    if current_dim is not None:
        stage_dims.append(current_dim)
        stage_blocks.append(block_count)

    if not stage_dims or not all(dim % base_dim == 0 for dim in stage_dims):
        return {}

    dim_mult = [dim // base_dim for dim in stage_dims]
    if any(value <= 0 for value in dim_mult) or len(stage_blocks) != len(dim_mult):
        return {}

    result = {
        "dim_mult": dim_mult,
        "num_res_blocks": stage_blocks[0] if stage_blocks and len(set(stage_blocks)) == 1 and stage_blocks[0] > 0 else None,
        "attn_scales": sorted(set(attention_scales)),
    }
    if temporal and len(temporal_downsample) == len(dim_mult) - 1:
        result["temporal_downsample"] = temporal_downsample
    return {key: value for key, value in result.items() if value is not None}


def _load_detected_vae(state_dict: dict[str, torch.Tensor], vae_format: str):
    """Build a VAE from its own keys, independent of the selected pipeline."""
    if vae_format == "wan21":
        from backend.nn.wan_vae import WanVAE

        # Infer the Wan config from tensor shapes, as ComfyUI does.
        defaults = _detected_vae_config(vae_format)
        base_dim = int(state_dict["encoder.conv1.weight"].shape[0])
        z_dim = int(state_dict["conv1.weight"].shape[0] // 2)
        defaults.update(
            _infer_flat_vae_layout(
                state_dict,
                "encoder.downsamples.",
                base_dim,
                ".residual.0.gamma",
                ".residual.2.weight",
                temporal = True,
            )
        )
        config = {
            "base_dim": base_dim or defaults.get("base_dim", 128),
            "z_dim": z_dim or defaults.get("z_dim", 4),
            "dim_mult": defaults.get("dim_mult", [1, 2, 4, 4]),
            "num_res_blocks": defaults.get("num_res_blocks", 2),
            "attn_scales": defaults.get("attn_scales", []),
            "temporal_downsample": defaults.get("temporal_downsample", [False, True, True]),
            "image_channels": int(state_dict["encoder.conv1.weight"].shape[1]),
            "conv_out_channels": int(state_dict["decoder.head.2.weight"].shape[0]),
            "dropout": 0.0,
        }

        with no_init_weights():
            with using_forge_operations(device=memory_management.cpu, dtype=memory_management.vae_dtype(), extra_dtype="vae"):
                model = WanVAE(**config)

        load_state_dict(model, state_dict, log_name="Wan/Qwen VAE", consume=True)
        model._forge_vae_is_wan = True
        model._forge_vae_is_flux2 = False
        return model

    if vae_format == "qwen2d":
        from backend.nn.wan_vae_2d import Qwen2DVAE

        defaults = _detected_vae_config(vae_format)
        defaults.update(
            _infer_flat_vae_layout(
                state_dict,
                "encoder.down_blocks.",
                int(state_dict["encoder.conv_in.weight"].shape[0]),
                ".norm1.gamma",
                ".conv1.weight",
            )
        )
        config = {
            "base_dim": int(state_dict["encoder.conv_in.weight"].shape[0]) or defaults.get("base_dim", 96),
            "z_dim": int(state_dict["post_quant_conv.weight"].shape[0]) or defaults.get("z_dim", 16),
            "image_channels": int(state_dict["encoder.conv_in.weight"].shape[1]),
            "dim_mult": defaults.get("dim_mult", [1, 2, 4, 4]),
            "num_res_blocks": defaults.get("num_res_blocks", 2),
            "attn_scales": defaults.get("attn_scales", []),
            "dropout": defaults.get("dropout", 0.0),
        }

        with no_init_weights():
            with using_forge_operations(device=memory_management.cpu, dtype=memory_management.vae_dtype(), extra_dtype="vae"):
                model = Qwen2DVAE(**config)

        load_state_dict(model, state_dict, log_name="Qwen 2D VAE", consume=True)
        model._forge_vae_is_wan = False
        model._forge_vae_is_flux2 = False
        return model

    return None


def _is_detectable_standalone_vae(state_dict: dict[str, torch.Tensor]) -> bool:
    normalized = _normalize_vae_state_dict(state_dict)
    return _detect_vae_format(normalized) in {"wan21", "qwen2d"}


def load_huggingface_component(guess, component_name, lib_name, cls_name, repo_path, state_dict):
    config_path = os.path.join(repo_path, component_name)

    if component_name in ["feature_extractor", "safety_checker"]:
        return None

    if lib_name in ["transformers", "diffusers"]:
        if component_name == "scheduler":
            cls = getattr(importlib.import_module(lib_name), cls_name)
            return cls.from_pretrained(os.path.join(repo_path, component_name))
        if component_name.startswith("tokenizer"):
            cls = getattr(importlib.import_module(lib_name), cls_name)
            comp = cls.from_pretrained(os.path.join(repo_path, component_name))
            comp._eventual_warn_about_too_long_sequence = lambda *args, **kwargs: None
            return comp

        # region dtype

        state_dict_dtype = utils.weight_dtype(state_dict) if isinstance(state_dict, dict) else None

        def _detect_dtype(key: str, storage_dtype: torch.dtype, quant_config: dict = None) -> torch.dtype:
            if quant_config is not None:
                logger.info(f"Using {quant_config.pop('layout')} for {key}")
                return state_dict_dtype
            elif state_dict_dtype in (torch.float8_e4m3fn, torch.float8_e5m2, "gguf"):
                _log = f"{state_dict_dtype}" + (" (pre-quant)" if state_dict_dtype == "gguf" else "")
                logger.info(f"Using Detected {key} Data Type: {_log}")
                if state_dict_dtype == "gguf":
                    beautiful_print_gguf_state_dict_statics(state_dict)
                return state_dict_dtype
            else:
                logger.info(f"Using Default {key} Data Type: {storage_dtype}")
                return storage_dtype

        # region VAE

        if component_name == "vae" and isinstance(state_dict, dict):
            state_dict = _normalize_vae_state_dict(state_dict)
            vae_format = _detect_vae_format(state_dict)
            use_detected_vae = bool(getattr(guess, "_forge_external_vae", False))
            detected_vae = _load_detected_vae(state_dict, vae_format) if use_detected_vae and vae_format in {"wan21", "qwen2d"} else None
            if detected_vae is not None:
                return detected_vae

            # Standalone Flux VAEs use their own config, independent of pipeline.
            if vae_format == "flux":
                cls_name = "AutoencoderKL"
                config_path = os.path.join(HF, "black-forest-labs", "FLUX.1-dev", "vae")
            elif vae_format == "flux2":
                cls_name = "AutoencoderKLFlux2"
                config_path = os.path.join(HF, "black-forest-labs", "FLUX.2-klein-9B", "vae")

        if cls_name == "PiDAutoVAE":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have VAE state dict!"
            _dim: int = state_dict.pop("_dim")

            if _dim == 4:
                cls_name = "AutoencoderKL"
                config_path = os.path.join(HF, "stabilityai", "stable-diffusion-xl-base-1.0", "vae_1_0")
            elif _dim == 128:
                cls_name = "AutoencoderKLFlux2"
                config_path = os.path.join(HF, "black-forest-labs", "FLUX.2-klein-9B", "vae")
            elif _dim == 16:
                if "decoder.middle.0.residual.0.gamma" in state_dict:
                    cls_name = "AutoencoderKLQwenImage"
                    config_path = os.path.join(HF, "Qwen", "Qwen-Image", "vae")
                else:
                    cls_name = "AutoencoderKL"
                    config_path = os.path.join(HF, "black-forest-labs", "FLUX.1-dev", "vae")
            else:
                raise NotImplementedError

        if cls_name == "AutoencoderKL":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have VAE state dict!"
            from backend.nn.vae import IntegratedAutoencoderKL

            config = IntegratedAutoencoderKL.load_config(config_path)

            with no_init_weights():
                with using_forge_operations(device=memory_management.cpu, dtype=memory_management.vae_dtype(), extra_dtype="vae"):
                    model = IntegratedAutoencoderKL.from_config(config)

            load_state_dict(model, state_dict, ignore_start="loss.", consume=True)
            model._forge_vae_is_wan = False
            model._forge_vae_is_flux2 = False
            return model
        if cls_name == "AutoencoderKLFlux2":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have VAE state dict!"
            from backend.nn.vae import AutoencoderKLFlux2

            config = AutoencoderKLFlux2.load_config(config_path)

            if int(state_dict["decoder.conv_in.weight"].shape[0]) == 384:  # Small Decoder
                config["dch"] = 96

            with no_init_weights():
                with using_forge_operations(device=memory_management.cpu, dtype=memory_management.vae_dtype(), extra_dtype="vae"):
                    model = AutoencoderKLFlux2.from_config(config)

            load_state_dict(model, state_dict, ignore_start="loss.", consume=True)
            model._forge_vae_is_wan = False
            model._forge_vae_is_flux2 = True
            return model
        if cls_name == "AutoencoderKLQwenImage21":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have VAE state dict!"
            from backend.nn.qwen21_vae import Wan22VAE

            config = Wan22VAE.load_config(config_path)

            config.update({"dim": int(state_dict["encoder.conv1.weight"].shape[0]), "dec_dim": int(state_dict["decoder.head.0.gamma"].shape[0]), "z_dim": 64, "dim_mult": [1, 2, 4, 8, 8], "num_res_blocks": 2, "attn_scales": [], "temporal_downsample": [False, True, True, True], "dropout": 0.0, "image_channels": int(state_dict["decoder.head.2.weight"].shape[0]), "patch_size": 1, "temporal_kernel": 1})

            dtype = memory_management.vae_dtype(allowed_dtypes=[torch.bfloat16, torch.float16, torch.float32])

            with no_init_weights():
                with using_forge_operations(device=memory_management.cpu, dtype=dtype, extra_dtype="vae"):
                    model = Wan22VAE.from_config(config)

            load_state_dict(model, state_dict, ignore_start="loss.", consume=True)
            return model
        if cls_name in ["AutoencoderKLWan", "AutoencoderKLQwenImage"]:
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have VAE state dict!"

            if "post_quant_conv.weight" in state_dict:  # 2D
                from backend.nn.wan_vae_2d import Qwen2DVAE as WanVAE

                config = {}
                dtype = memory_management.vae_dtype()

            else:
                from backend.nn.wan_vae import WanVAE

                config = WanVAE.load_config(config_path)
                config["image_channels"] = int(state_dict["encoder.conv1.weight"].shape[1])
                config["conv_out_channels"] = int(state_dict["decoder.head.2.weight"].shape[0])
                dtype = memory_management.vae_dtype(allowed_dtypes=[torch.bfloat16, torch.float16, torch.float32])

            is_2d_vae = "post_quant_conv.weight" in state_dict

            with no_init_weights():
                with using_forge_operations(device=memory_management.cpu, dtype=dtype, extra_dtype="vae"):
                    model = WanVAE.from_config(config)

            load_state_dict(model, state_dict, consume=True)
            # AutoencoderKLQwenImage is a 2D VAE.  It shares some naming with
            # the Wan family, but its post-quant path must not be interpreted
            # as a temporal VAE by the Krea/Qwen image engine.
            model._forge_vae_is_wan = not is_2d_vae
            model._forge_vae_is_flux2 = False
            return model

        # region Text Encoder

        load_text_encoder = partial(load_state_dict, preserve_embedding_dtype=not backend.args.args.fp32_text_enc)

        if component_name.startswith("text_encoder") and cls_name in ["CLIPTextModel", "CLIPTextModelWithProjection"]:
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have CLIP state dict!"

            from transformers import CLIPTextConfig, CLIPTextModel

            from backend.nn.clip import IntegratedCLIP

            config = CLIPTextConfig.from_pretrained(config_path)

            with no_init_weights():
                with using_forge_operations(device=memory_management.cpu, dtype=memory_management.text_encoder_dtype(weight_dtype=state_dict_dtype), manual_cast_enabled=True, sd_dtype=state_dict_dtype):
                    model = IntegratedCLIP(CLIPTextModel, config, add_text_projection=True)

            load_text_encoder(model, state_dict, ignore_errors=["transformer.text_projection.weight", "transformer.text_model.embeddings.position_ids", "logit_scale"], log_name=cls_name, consume=True)
            return model
        if cls_name == "Qwen2_5_VLForConditionalGeneration":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have Qwen 2.5 state dict!"

            from backend.nn.llm.llama import Qwen25_7BVLI

            config = read_arbitrary_config(config_path)

            quant_config = detect_quantization(state_dict)
            storage_dtype = _detect_dtype("Qwen2.5", memory_management.text_encoder_dtype(weight_dtype=state_dict_dtype), quant_config)

            if storage_dtype == "gguf":
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=memory_management.text_encoder_dtype(), manual_cast_enabled=True, extra_dtype=storage_dtype):
                        model = Qwen25_7BVLI(config)
            else:
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=storage_dtype, manual_cast_enabled=True, sd_dtype=state_dict_dtype, extra_dtype=quant_config):
                        model = Qwen25_7BVLI(config)

            load_text_encoder(model, state_dict, log_name=cls_name, ignore_start="lm_head.", consume=True)
            return model
        if cls_name == "Gemma2Model":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have Gemma2 state dict!"

            from backend.nn.llm.llama import Gemma2_2B

            config = read_arbitrary_config(config_path)

            quant_config = detect_quantization(state_dict)
            storage_dtype = _detect_dtype("Gemma2", memory_management.text_encoder_dtype(weight_dtype=state_dict_dtype), quant_config)

            if storage_dtype == "gguf":
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=memory_management.text_encoder_dtype(), manual_cast_enabled=False, extra_dtype=storage_dtype):
                        model = Gemma2_2B(config)
            else:
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=storage_dtype, manual_cast_enabled=True, sd_dtype=state_dict_dtype, extra_dtype=quant_config):
                        model = Gemma2_2B(config)

            load_text_encoder(model, state_dict, log_name=cls_name, ignore_start="lm_head.", consume=True)
            return model
        if cls_name in ["Qwen3Model", "Qwen3ForCausalLM", "Qwen3VLModel", "Qwen3VLForConditionalGeneration"]:
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have Qwen3 state dict!"

            config = read_arbitrary_config(config_path)

            if cls_name == "Qwen3VLModel":
                from backend.nn.llm.llama import Qwen3VL

                QTE = partial(Qwen3VL, model_type="qwen3vl_4b")
            elif cls_name == "Qwen3VLForConditionalGeneration":
                from backend.nn.llm.llama import Qwen3VL

                QTE = partial(Qwen3VL, model_type="qwen3vl_8b")
            elif config["hidden_size"] == 4096:
                from backend.nn.llm.llama import Qwen3_8B as QTE
            elif config["hidden_size"] == 2560:
                from backend.nn.llm.llama import Qwen3_4B as QTE
            else:
                from backend.nn.llm.llama import Qwen3_06B as QTE

            quant_config = detect_quantization(state_dict)
            storage_dtype = _detect_dtype("Qwen3", memory_management.text_encoder_dtype(weight_dtype=state_dict_dtype), quant_config)

            if storage_dtype == "gguf":
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=memory_management.text_encoder_dtype(), manual_cast_enabled=False, extra_dtype=storage_dtype):
                        model = QTE(config)
            else:
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=storage_dtype, manual_cast_enabled=True, sd_dtype=state_dict_dtype, extra_dtype=quant_config):
                        model = QTE(config)

            if cls_name.startswith("Qwen3VL"):
                state_dict = state_dict_prefix_replace(
                    state_dict,
                    {
                        "model.language_model.": "model.",
                        "model.visual.": "visual.",
                        "lm_head.": "model.lm_head.",
                    },
                )

            load_text_encoder(model, state_dict, log_name=cls_name, ignore_start="lm_head.", consume=True)
            return model
        if cls_name == "Qwen3_5Model":
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have Qwen3.5 state dict!"

            config = read_arbitrary_config(config_path)

            from backend.nn.llm.llama import Qwen35_9B

            quant_config = detect_quantization(state_dict)
            storage_dtype = _detect_dtype("Qwen3.5", memory_management.text_encoder_dtype(weight_dtype=state_dict_dtype), quant_config)

            if storage_dtype == "gguf":
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=memory_management.text_encoder_dtype(), manual_cast_enabled=True, extra_dtype=storage_dtype):
                        model = Qwen35_9B(config)
            else:
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=storage_dtype, manual_cast_enabled=True, sd_dtype=state_dict_dtype, extra_dtype=quant_config):
                        model = Qwen35_9B(config)

            state_dict = state_dict_prefix_replace(
                state_dict,
                {
                    "model.language_model.": "model.",
                    "model.visual.": "visual.",
                    "lm_head.": "model.lm_head.",
                },
            )

            load_text_encoder(model, state_dict, log_name=cls_name, ignore_start=["mtp", "model.lm_head"], consume=True)
            return model
        if cls_name in ["T5EncoderModel", "UMT5EncoderModel"]:
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have T5 state dict!"

            if filename := state_dict.get("transformer.filename", None):
                if memory_management.is_device_cpu(memory_management.text_encoder_device()):
                    raise SystemError("Nunchaku T5XXL does not support CPU!")

                from backend.nn.svdq import SVDQT5

                logger.info("Using Nunchaku T5XXL")
                model = SVDQT5(filename)
                return model

            from backend.nn.t5 import IntegratedT5

            config = read_arbitrary_config(config_path)

            quant_config = detect_quantization(state_dict)
            storage_dtype = _detect_dtype("T5XXL", memory_management.text_encoder_dtype(weight_dtype=state_dict_dtype), quant_config)

            if storage_dtype == "gguf":
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=memory_management.text_encoder_dtype(), manual_cast_enabled=False, extra_dtype=storage_dtype):
                        model = IntegratedT5(config)
            else:
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=storage_dtype, manual_cast_enabled=True, sd_dtype=state_dict_dtype, extra_dtype=quant_config):
                        model = IntegratedT5(config)

            load_text_encoder(model, state_dict, log_name=cls_name, ignore_errors=["transformer.encoder.embed_tokens.weight", "logit_scale"], consume=True)
            return model

        # region UNet / DiT

        if cls_name in ["UNet2DConditionModel", "FluxTransformer2DModel", "Flux2Transformer2DModel", "ChromaTransformer2DModel", "WanTransformer3DModel", "QwenImageTransformer2DModel", "QwenImage21Transformer2DModel", "Lumina2Transformer2DModel", "ZImageTransformer2DModel", "CosmosTransformer3DModel", "PiDTransformer2DModel", "Krea2Transformer2DModel", "MOSSImageTransformer"]:
            assert isinstance(state_dict, dict) and len(state_dict) > 16, "You do not have model state dict!"
            pre_func: Callable[[torch.nn.Module], torch.nn.Module] = lambda mdl: mdl
            model_loader = None
            # post_func: Callable[[torch.nn.Module], torch.nn.Module] = lambda mdl: mdl

            if cls_name == "UNet2DConditionModel":
                from backend.nn.unet import IntegratedUNet2DConditionModel

                model_loader = lambda c: IntegratedUNet2DConditionModel(**c)
            elif cls_name in ["FluxTransformer2DModel", "Flux2Transformer2DModel"]:
                if guess.nunchaku:
                    from backend.nn.svdq import SVDQFluxTransformer2DModel

                    model_loader = lambda c: SVDQFluxTransformer2DModel(c)
                else:
                    from backend.nn.flux import IntegratedFluxTransformer2DModel

                    model_loader = lambda c: IntegratedFluxTransformer2DModel(**c)
            elif cls_name == "ChromaTransformer2DModel":
                from backend.nn.chroma import IntegratedChromaTransformer2DModel

                model_loader = lambda c: IntegratedChromaTransformer2DModel(**c)
            elif cls_name == "WanTransformer3DModel":
                from backend.nn.wan import WanModel

                model_loader = lambda c: WanModel(**c)
            elif cls_name == "QwenImageTransformer2DModel":
                if guess.nunchaku:
                    guess.unet_config.pop("filename")
                    from backend.nn.svdq import NunchakuQwenImageTransformer2DModel

                    model_loader = lambda c: NunchakuQwenImageTransformer2DModel(**c)
                else:
                    from backend.nn.qwen import QwenImageTransformer2DModel

                    model_loader = lambda c: QwenImageTransformer2DModel(**c)
            elif cls_name == "QwenImage21Transformer2DModel":
                from backend.nn.qwen21 import QwenImage21Transformer2DModel

                model_loader = lambda c: QwenImage21Transformer2DModel(**c)
            elif cls_name in ("Lumina2Transformer2DModel", "ZImageTransformer2DModel"):
                if guess.nunchaku:
                    guess.unet_config.pop("filename")
                    precision = guess.unet_config.pop("precision")
                    rank = guess.unet_config.pop("rank")

                    from backend.nn.svdq import patch_nunchaku_zimage

                    pre_func = partial(patch_nunchaku_zimage, precision=precision, rank=rank)

                from backend.nn.lumina import NextDiT

                model_loader = lambda c: NextDiT(**c)
            elif cls_name == "CosmosTransformer3DModel":
                from backend.nn.anima import Anima

                model_loader = lambda c: Anima(**c)
            elif cls_name == "PiDTransformer2DModel":
                from backend.nn.pixeldit.pid import PidNet

                model_loader = lambda c: PidNet(**c)
            elif cls_name == "Krea2Transformer2DModel":
                from backend.nn.krea import SingleStreamDiT

                model_loader = lambda c: SingleStreamDiT(**c)
            elif cls_name == "MOSSImageTransformer":
                from backend.nn.moss_image import MOSSImage as MOSSImageDiT

                model_loader = lambda c: MOSSImageDiT(**c)

            load_device = memory_management.get_torch_device()
            offload_device = memory_management.unet_offload_device()

            unet_config = guess.unet_config.copy()
            state_dict_parameters = utils.calculate_parameters(state_dict)
            quant_config = "nunchaku" if guess.nunchaku else detect_quantization(state_dict, is_unet=True)
            auto_multi_gpu = backend.args.args.multi_gpu_auto and backend.args.args.multi_gpu_devices is not None
            if guess.nunchaku and backend.args.args.multi_gpu_devices is not None and not auto_multi_gpu:
                raise ValueError("Multi-GPU does not support Nunchaku models")
            sharded_model = cls_name in ("CosmosTransformer3DModel", "Krea2Transformer2DModel", "FluxTransformer2DModel", "Flux2Transformer2DModel", "UNet2DConditionModel", "MOSSImageTransformer", "QwenImageTransformer2DModel", "QwenImage21Transformer2DModel", "WanTransformer3DModel", "Lumina2Transformer2DModel", "ZImageTransformer2DModel", "ErnieImageTransformer2DModel", "ChromaTransformer2DModel", "PiDTransformer2DModel") and backend.args.args.multi_gpu_devices is not None
            override_dtype = backend.args.dynamic_args.forge_unet_storage_dtype
            batch_classes = ("CosmosTransformer3DModel", "Krea2Transformer2DModel", "FluxTransformer2DModel",
                             "Flux2Transformer2DModel", "ChromaTransformer2DModel", "UNet2DConditionModel",
                             "MOSSImageTransformer", "QwenImageTransformer2DModel", "QwenImage21Transformer2DModel")
            batch_device = backend.args.args.parallel_batch if cls_name in batch_classes else None
            cfg_device = backend.args.args.parallel_cfg if backend.args.args.parallel_cfg is not None else batch_device
            from backend.multi_gpu.devices import selected_cuda_devices
            from backend.multi_gpu.precision import (common_compute_dtype, compatible_devices,
                                                     replica_memory_requirement)
            from backend.multi_gpu.selection import checkpoint_subset

            shard_devices = selected_cuda_devices(load_device, backend.args.args.multi_gpu_devices)
            replica_candidates = selected_cuda_devices(load_device, cfg_device)
            options = backend.args.args
            supported = guess.supported_inference_dtypes
            explicit_compute = (torch.float32 if options.force_fp32 or options.fp32_unet or override_dtype == torch.float32 else
                                torch.float16 if options.force_fp16 or options.fp16_unet or override_dtype == torch.float16 else
                                torch.bfloat16 if options.bf16_unet or override_dtype == torch.bfloat16 else None)
            if explicit_compute is not None:
                replica_candidates = compatible_devices(replica_candidates, explicit_compute)
                if auto_multi_gpu:
                    shard_devices = compatible_devices(shard_devices, explicit_compute)
            parallel_model = not guess.nunchaku and len(replica_candidates) >= 2
            sharded_model = sharded_model and len(shard_devices) >= 2 and not guess.nunchaku
            replica_devices = ()
            auto_mode = None
            if parallel_model and (not auto_multi_gpu or cls_name in batch_classes):
                try:
                    replica_devices = checkpoint_subset(
                        replica_candidates, [memory_management.get_free_memory(d) for d in replica_candidates],
                        replica_memory_requirement(state_dict, 0),
                        memory_management.get_free_memory(torch.device("cpu")),
                        memory_management.minimum_inference_memory())
                except Exception as error:
                    from backend.memory.recovery.memory_errors import fatal_cuda_error
                    if fatal_cuda_error(error):
                        raise
                    logger.exception("Automatic replica memory check failed")
                parallel_model = bool(replica_devices)
            else:
                parallel_model = False
            # Forced sharding wins over explicitly supplied replica flags.
            if options.multi_gpu_sharding:
                parallel_model = False
            if auto_multi_gpu:
                auto_mode = "replicas" if parallel_model else "sharding" if sharded_model else "single"
                sharded_model = auto_mode == "sharding"
            negotiated_dtype = None
            if sharded_model or parallel_model:
                # Negotiate only for actual multi-device plans. Leave the
                # ordinary loader's dtype and hardware probing unchanged.
                preferred = explicit_compute
                if preferred is None:
                    if quant_config is not None:
                        preferred = torch.bfloat16
                    else:
                        preferred_storage = (override_dtype if override_dtype is not None else
                            memory_management.unet_dtype(device=load_device, model_params=state_dict_parameters,
                                supported_dtypes=supported, weight_dtype=state_dict_dtype))
                        preferred = memory_management.inference_cast(preferred_storage, load_device, supported)
                participants = shard_devices if sharded_model else replica_devices
                negotiated_dtype = common_compute_dtype(preferred, supported, participants,
                                                        strict=explicit_compute is not None)
                if negotiated_dtype is None:
                    if options.multi_gpu_sharding:
                        raise ValueError("Selected GPUs and model do not support the requested compute precision")
                    sharded_model = parallel_model = False
                    if auto_multi_gpu:
                        auto_mode = "single"
            if auto_mode is not None:
                logger.info("Automatic multi-GPU selected %s for %s (candidate replicas: %s)",
                            auto_mode, cls_name, replica_devices)
            multi_device_model = sharded_model or parallel_model
            # Account for all precision-compatible candidates, not merely the
            # initially feasible subset; runtime selection may change with VRAM.
            quant_participants = (shard_devices if sharded_model else
                                  compatible_devices(replica_candidates, negotiated_dtype)
                                  if parallel_model else ())
            if parallel_model and auto_multi_gpu:
                extra_shards = compatible_devices(shard_devices, negotiated_dtype)
                quant_participants = tuple(dict.fromkeys((*quant_participants, *extra_shards)))

            if guess.nunchaku:
                storage_dtype = torch.bfloat16
                logger.info(f"Using Nunchaku Model Data Type: {storage_dtype}")
            elif quant_config is not None:
                if multi_device_model:
                    storage_dtype = negotiated_dtype
                else:
                    storage_dtype = torch.bfloat16
                logger.info(f"Using {quant_config.pop('layout')} for Model")
            elif state_dict_dtype in (torch.float8_e4m3fn, torch.float8_e5m2, "gguf"):
                storage_dtype = state_dict_dtype
                _log = f"{state_dict_dtype}" + (" (pre-quant)" if state_dict_dtype == "gguf" else "")
                logger.info(f"Using Detected Model Data Type: {_log}")
                if state_dict_dtype == "gguf":
                    beautiful_print_gguf_state_dict_statics(state_dict)
            else:
                if override_dtype is not None:
                    storage_dtype = override_dtype
                else:
                    storage_dtype = memory_management.unet_dtype(device=load_device, model_params=state_dict_parameters, supported_dtypes=guess.supported_inference_dtypes, weight_dtype=state_dict_dtype)
                if storage_dtype == state_dict_dtype:
                    logger.info(f"Using Default Model Data Type: {storage_dtype}")
                else:
                    logger.info(f"Using Override Model Data Type: {storage_dtype}")

            if guess.nunchaku:
                computation_dtype = storage_dtype
            else:
                computation_dtype = memory_management.inference_cast(weight_dtype=storage_dtype, inference_device=load_device, supported_dtypes=guess.supported_inference_dtypes)
            if multi_device_model:
                computation_dtype = negotiated_dtype
                logger.info("Multi-GPU compute dtype selected: %s", computation_dtype)

            backend.args.dynamic_args.ops = None

            if storage_dtype == "gguf":
                initial_device = memory_management.unet_initial_load_device(parameters=state_dict_parameters, dtype=computation_dtype)
                need_manual_cast = False
                to_args = dict(device=initial_device, dtype=computation_dtype)

                with no_init_weights():
                    with using_forge_operations(**to_args, manual_cast_enabled=need_manual_cast, extra_dtype=storage_dtype):
                        model = model_loader(unet_config)
            else:
                initial_device = memory_management.unet_initial_load_device(parameters=state_dict_parameters, dtype=storage_dtype)
                need_manual_cast = storage_dtype != computation_dtype
                to_args = dict(device=initial_device, dtype=storage_dtype)

                with no_init_weights():
                    quant_devices = tuple(d for d in quant_participants if d != load_device)
                    with using_forge_operations(
                        **to_args, manual_cast_enabled=need_manual_cast, sd_dtype=state_dict_dtype,
                        extra_dtype = quant_config, quant_compute_dtype=computation_dtype if multi_device_model else None,
                        quant_devices = quant_devices, sharded_quant_dispatch=sharded_model,
                    ):
                        model = model_loader(unet_config)

            model = pre_func(model)
            if auto_mode is not None:
                model._forge_auto_multi_gpu_mode = auto_mode
                # A compatible automatic model keeps an ordinary ownership
                # patcher even if its first memory snapshot favored sharding.
                # The sampler may re-evaluate the placement on each request.
                model._forge_auto_runtime_replicas = (
                    cls_name in batch_classes and not guess.nunchaku
                    and not options.multi_gpu_sharding and len(replica_candidates) >= 2
                    and (explicit_compute is None or explicit_compute == torch.float32
                         or explicit_compute in supported))
            if multi_device_model:
                model._forge_replica_candidate_indices = tuple(d.index for d in quant_participants)
            model.storage_dtype = storage_dtype
            load_state_dict(model, state_dict, consume=True)
            # model = post_func(model)

            model.config = unet_config
            model.storage_dtype = storage_dtype
            model.computation_dtype = computation_dtype
            model.load_device = load_device
            model.initial_device = initial_device
            model.offload_device = offload_device

            return model

    logger.warning(f'Skipping "{component_name}" ({lib_name}.{cls_name})')
    return None


def replace_state_dict(sd: dict[str, torch.Tensor], asd: dict[str, torch.Tensor], guess, path: os.PathLike, metadata: dict | None = None):
    vae_key_prefix = guess.vae_key_prefix[0]
    text_encoder_key_prefix = guess.text_encoder_key_prefix[0]

    if str(path).lower().endswith(".gguf"):
        from backend.loader_gguf import gguf_remapping

        asd = gguf_remapping(asd, metadata or {})

    #   flux 2
    if "decoder.post_quant_conv.weight" in asd:
        asd = state_dict_prefix_replace(asd, {"decoder.post_quant_conv.": "post_quant_conv.", "encoder.quant_conv.": "quant_conv."})

    #   diffusers format
    if "decoder.up_blocks.0.resnets.0.norm1.weight" in asd:
        from modules_forge.packages.huggingface_guess.diffusers_convert import (
            convert_vae_state_dict,
        )

        asd = convert_vae_state_dict(asd)

    #   sd / sdxl / wan                  # wan
    if "decoder.conv_in.weight" in asd or "decoder.conv1.weight" in asd or "decoder.middle.0.residual.0.gamma" in asd:
        keys_to_delete = [k for k in sd if k.startswith(vae_key_prefix)]
        for k in keys_to_delete:
            del sd[k]
        for k, v in asd.items():
            sd[vae_key_prefix + k] = v

    ##  identify model type
    flux_test_key = "model.diffusion_model.double_blocks.0.img_attn.norm.key_norm.scale"
    flux_test_key_weight = "model.diffusion_model.double_blocks.0.img_attn.norm.key_norm.weight"
    svdq_test_key = "model.diffusion_model.single_transformer_blocks.0.mlp_fc1.qweight"
    legacy_test_key = "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight"

    model_type = "-"
    if legacy_test_key in sd:
        match sd[legacy_test_key].shape[1]:
            case 768:
                model_type = "sd1"
            case 1280:
                model_type = "xlrf"  # sdxl refiner model
            case 2048:
                model_type = "sdxl"
    elif flux_test_key in sd or flux_test_key_weight in sd or svdq_test_key in sd:
        model_type = "flux"

    ##  prefixes used by various model types for CLIP-L
    prefix_L = {
        "-": None,
        "sd1": "cond_stage_model.transformer.",
        "xlrf": None,
        "sdxl": "conditioner.embedders.0.transformer.",
        "flux": "text_encoders.clip_l.transformer.",
    }
    ##  prefixes used by various model types for CLIP-G
    prefix_G = {
        "-": None,
        "sd1": None,
        "xlrf": "conditioner.embedders.0.model.transformer.",
        "sdxl": "conditioner.embedders.1.model.transformer.",
        "flux": None,
    }

    ##  VAE format 0 (extracted from model, could be sd1/sdxl)
    if "first_stage_model.decoder.conv_in.weight" in asd:
        if model_type in ("sd1", "xlrf", "sdxl"):
            assert asd["first_stage_model.decoder.conv_in.weight"].shape[1] == 4
            for k, v in asd.items():
                sd[k] = v

    ##  CLIP-G
    CLIP_G = {"conditioner.embedders.1.model.transformer.resblocks.0.ln_1.bias": "conditioner.embedders.1.model.transformer.", "text_encoders.clip_g.transformer.text_model.encoder.layers.0.layer_norm1.bias": "text_encoders.clip_g.transformer.", "text_model.encoder.layers.0.layer_norm1.bias": "", "transformer.resblocks.0.ln_1.bias": "transformer."}  #   key to identify source model                                                old_prefix
    for CLIP_key in CLIP_G.keys():
        if CLIP_key in asd and asd[CLIP_key].shape[0] == 1280:
            new_prefix = prefix_G[model_type]
            old_prefix = CLIP_G[CLIP_key]

            if new_prefix is not None:
                if "resblocks" not in CLIP_key:  # need to convert

                    def convert_transformers(statedict, prefix_from, prefix_to, number):
                        keys_to_replace = {
                            "{}text_model.embeddings.position_embedding.weight": "{}positional_embedding",
                            "{}text_model.embeddings.token_embedding.weight": "{}token_embedding.weight",
                            "{}text_model.final_layer_norm.weight": "{}ln_final.weight",
                            "{}text_model.final_layer_norm.bias": "{}ln_final.bias",
                            "text_projection.weight": "{}text_projection",
                        }
                        resblock_to_replace = {
                            "layer_norm1": "ln_1",
                            "layer_norm2": "ln_2",
                            "mlp.fc1": "mlp.c_fc",
                            "mlp.fc2": "mlp.c_proj",
                            "self_attn.out_proj": "attn.out_proj",
                        }

                        for x in keys_to_replace:  #   remove trailing 'transformer.' from new prefix
                            k = x.format(prefix_from)
                            statedict[keys_to_replace[x].format(prefix_to[:-12])] = statedict.pop(k)

                        for resblock in range(number):
                            for y in ["weight", "bias"]:
                                for x in resblock_to_replace:
                                    k = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_from, resblock, x, y)
                                    k_to = "{}resblocks.{}.{}.{}".format(prefix_to, resblock, resblock_to_replace[x], y)
                                    statedict[k_to] = statedict.pop(k)

                                k_from = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_from, resblock, "self_attn.q_proj", y)
                                weightsQ = statedict.pop(k_from)
                                k_from = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_from, resblock, "self_attn.k_proj", y)
                                weightsK = statedict.pop(k_from)
                                k_from = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_from, resblock, "self_attn.v_proj", y)
                                weightsV = statedict.pop(k_from)

                                k_to = "{}resblocks.{}.attn.in_proj_{}".format(prefix_to, resblock, y)

                                statedict[k_to] = torch.cat((weightsQ, weightsK, weightsV))
                        return statedict

                    asd = convert_transformers(asd, old_prefix, new_prefix, 32)
                    for k, v in asd.items():
                        sd[k] = v

                elif old_prefix == "":
                    for k, v in asd.items():
                        new_k = new_prefix + k
                        sd[new_k] = v
                else:
                    for k, v in asd.items():
                        new_k = k.replace(old_prefix, new_prefix)
                        sd[new_k] = v

    ##  CLIP-L
    CLIP_L = {"cond_stage_model.transformer.text_model.encoder.layers.0.layer_norm1.bias": "cond_stage_model.transformer.", "conditioner.embedders.0.transformer.text_model.encoder.layers.0.layer_norm1.bias": "conditioner.embedders.0.transformer.", "text_encoders.clip_l.transformer.text_model.encoder.layers.0.layer_norm1.bias": "text_encoders.clip_l.transformer.", "text_model.encoder.layers.0.layer_norm1.bias": "", "transformer.resblocks.0.ln_1.bias": "transformer."}  #   key to identify source model                                                    old_prefix

    for CLIP_key in CLIP_L.keys():
        if CLIP_key in asd and asd[CLIP_key].shape[0] == 768:
            new_prefix = prefix_L[model_type]
            old_prefix = CLIP_L[CLIP_key]

            if new_prefix is not None:
                if "resblocks" in CLIP_key:  # need to convert

                    def transformers_convert(statedict, prefix_from, prefix_to, number):
                        keys_to_replace = {
                            "positional_embedding": "{}text_model.embeddings.position_embedding.weight",
                            "token_embedding.weight": "{}text_model.embeddings.token_embedding.weight",
                            "ln_final.weight": "{}text_model.final_layer_norm.weight",
                            "ln_final.bias": "{}text_model.final_layer_norm.bias",
                            "text_projection": "text_projection.weight",
                        }
                        resblock_to_replace = {
                            "ln_1": "layer_norm1",
                            "ln_2": "layer_norm2",
                            "mlp.c_fc": "mlp.fc1",
                            "mlp.c_proj": "mlp.fc2",
                            "attn.out_proj": "self_attn.out_proj",
                        }

                        for k in keys_to_replace:
                            statedict[keys_to_replace[k].format(prefix_to)] = statedict.pop(k)

                        for resblock in range(number):
                            for y in ["weight", "bias"]:
                                for x in resblock_to_replace:
                                    k = "{}resblocks.{}.{}.{}".format(prefix_from, resblock, x, y)
                                    k_to = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_to, resblock, resblock_to_replace[x], y)
                                    statedict[k_to] = statedict.pop(k)

                                k_from = "{}resblocks.{}.attn.in_proj_{}".format(prefix_from, resblock, y)
                                weights = statedict.pop(k_from)
                                shape_from = weights.shape[0] // 3
                                for x in range(3):
                                    p = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
                                    k_to = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_to, resblock, p[x], y)
                                    statedict[k_to] = weights[shape_from * x : shape_from * (x + 1)]
                        return statedict

                    asd = transformers_convert(asd, old_prefix, new_prefix, 12)
                    for k, v in asd.items():
                        sd[k] = v

                elif old_prefix == "":
                    for k, v in asd.items():
                        new_k = new_prefix + k
                        sd[new_k] = v
                else:
                    for k, v in asd.items():
                        new_k = k.replace(old_prefix, new_prefix)
                        sd[new_k] = v

    if "encoder.block.0.layer.0.SelfAttention.k.weight" in asd:
        _key = "umt5xxl" if asd["shared.weight"].shape[0] == 256384 else "t5xxl"
        keys_to_delete = [k for k in sd if k.startswith(f"{text_encoder_key_prefix}{_key}.")]
        for k in keys_to_delete:
            del sd[k]
        for k, v in asd.items():
            if k == "spiece_model":
                continue
            sd[f"{text_encoder_key_prefix}{_key}.transformer.{k}"] = v

    elif "encoder.block.0.layer.0.SelfAttention.k.qweight" in asd:
        keys_to_delete = [k for k in sd if k.startswith(f"{text_encoder_key_prefix}t5xxl.")]
        for k in keys_to_delete:
            del sd[k]
        for k, v in asd.items():
            sd[f"{text_encoder_key_prefix}t5xxl.transformer.{k}"] = True
        sd[f"{text_encoder_key_prefix}t5xxl.transformer.filename"] = str(path)

    if "model.language_model.layers.0.linear_attn.A_log" in asd and "model.language_model.layers.0.input_layernorm.weight" in asd:
        weight = asd["model.language_model.layers.0.input_layernorm.weight"]
        assert weight.shape[0] == 4096
        for k, v in asd.items():
            sd[f"{text_encoder_key_prefix}qwen35_9b.transformer.{k}"] = v

    elif "model.layers.0.post_feedforward_layernorm.weight" in asd:
        assert "model.layers.0.self_attn.q_norm.weight" not in asd
        for k, v in asd.items():
            if k == "spiece_model":
                continue
            sd[f"{text_encoder_key_prefix}gemma2_2b.{k}"] = v

    elif "model.visual.deepstack_merger_list.0.norm.weight" in asd:
        size: int = 4 if asd["model.visual.merger.linear_fc2.weight"].shape[0] == 2560 else 8
        for k, v in asd.items():
            sd[f"{text_encoder_key_prefix}qwen3vl_{size}b.transformer.{k}"] = v

    elif "model.layers.0.self_attn.k_proj.bias" in asd:
        weight = asd["model.layers.0.self_attn.k_proj.bias"]
        assert weight.shape[0] == 512
        for k, v in asd.items():
            sd[f"{text_encoder_key_prefix}qwen25_7b.{k}"] = v

    elif "model.layers.0.post_attention_layernorm.weight" in asd and "model.layers.0.self_attn.q_norm.weight" in asd:
        weight: torch.Tensor = asd["model.layers.0.post_attention_layernorm.weight"]
        size: str = "06b" if weight.shape[0] == 1024 else ("4b" if weight.shape[0] == 2560 else "8b")
        for k, v in asd.items():
            sd[f"{text_encoder_key_prefix}qwen3_{size}.transformer.{k}"] = v

    if "visual.merger.linear_fc2.weight" in asd:
        for k, v in asd.items():
            if k.startswith("visual."):
                sd[f"{text_encoder_key_prefix}qwen35_9b.transformer.model.{k}"] = v
    elif "visual.blocks.0.attn.proj.weight" in asd:
        for k, v in asd.items():
            sd[f"{text_encoder_key_prefix}qwen25_7b.{k}"] = v

    return sd


def preprocess_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not any(k.startswith(("model.diffusion_model.", "net.")) for k in sd.keys()):
        sd = {f"model.diffusion_model.{k}": v for k, v in sd.items()}

    return sd


def process_anima(dit: dict[str, torch.Tensor], enc: dict[str, torch.Tensor]):
    # move LLMAdapter from transformer to text_encoder

    keys = list(dit.keys())
    for k in keys:
        if k.startswith("llm_adapter"):
            enc[k] = dit.pop(k)


def process_pid(state_dict: dict[str, torch.Tensor]):
    pixel_dim = next(v for k, v in state_dict.items() if k.endswith("pixel_embedder.proj.weight")).shape[0]
    marker = ".adaLN_modulation.0."

    out = {}
    for k, v in state_dict.items():
        if k.startswith("_repa_projector") or k.startswith("net_ema."):
            continue
        if k.startswith("core."):
            k = k[len("core.") :]
        elif k.startswith("net."):
            k = k[len("net.") :]
        if "pixel_blocks." in k and marker in k:
            p2 = v.shape[0] // (6 * pixel_dim)
            trail = v.shape[1:]
            vv = v.view(p2, 6, pixel_dim, *trail)
            base, suffix = k.split(marker)
            out[f"{base}.adaLN_modulation_msa.{suffix}"] = vv[:, 0:3].reshape(3 * p2 * pixel_dim, *trail).contiguous()
            out[f"{base}.adaLN_modulation_mlp.{suffix}"] = vv[:, 3:6].reshape(3 * p2 * pixel_dim, *trail).contiguous()
        else:
            out[k] = v

    state_dict.clear()
    state_dict.update(out)


def _load_unet(path: os.PathLike, load_file=load_torch_file):
    import huggingface_guess

    sd, metadata = load_file(path, return_metadata=True)
    sd, metadata = convert_quantization(sd, metadata)
    sd = preprocess_state_dict(sd)
    guess = huggingface_guess.guess(sd)

    return sd, metadata, guess


def _load_diffuser(path: os.PathLike, load_file=load_torch_file):
    import huggingface_guess

    sd, metadata = load_file(path, return_metadata=True)
    sd, metadata = convert_quantization(sd, metadata)
    if (sd := convert_diffusers_mmdit(sd, "")) is None:
        raise ModuleNotFoundError("Failed to recognize model...")
    sd = preprocess_state_dict(sd)
    guess = huggingface_guess.guess(sd)

    return sd, metadata, guess


def split_state_dict(path: os.PathLike, additional_state_dicts: list[os.PathLike] = None, *, load_file=None,
                     native_safetensors_reader = False):
    load_file = load_torch_file if load_file is None else load_file
    try:
        if ((load_file is load_torch_file or native_safetensors_reader)
                and str(path).lower().endswith((".safetensors", ".sft"))):
            # Both native eager loading and the audited metadata reader can
            # reuse the original descriptor/tensor map during format fallback.
            import huggingface_guess
            from backend.loading.storage.checkpoint_detection import detect_checkpoint_once
            sd, metadata, guess = detect_checkpoint_once(path, load_file, convert_quantization,
                                                         preprocess_state_dict, huggingface_guess.guess,
                                                         convert_diffusers_mmdit, phase)
        else:
            # Arbitrary custom readers and GGUF retain their original fallback.
            try:
                with phase("checkpoint/architecture"):
                    sd, metadata, guess = _load_unet(path, load_file)
            except ModuleNotFoundError:
                with phase("checkpoint/diffusers conversion"):
                    sd, metadata, guess = _load_diffuser(path, load_file)
    finally:
        memory_management.soft_empty_cache(force=True)

    if getattr(guess, "nunchaku", False) and ("Z-Image" in guess.huggingface_repo or "Qwen" in guess.huggingface_repo):
        import json

        from nunchaku.utils import get_precision_from_quantization_config

        quantization_config = json.loads(metadata["quantization_config"])
        guess.unet_config.update(
            {
                "precision": get_precision_from_quantization_config(quantization_config),
                "rank": quantization_config.get("rank", 32),
            }
        )

    has_external_vae = False
    if isinstance(additional_state_dicts, list):
        for asd in additional_state_dicts:
            with phase("checkpoint/additional module"):
                _asd, _meta = load_file(asd, return_metadata=True)
                _asd, _meta = convert_quantization(_asd, _meta)
                has_external_vae |= _is_detectable_standalone_vae(_asd)
                sd = replace_state_dict(sd, _asd, guess, asd, metadata=_meta)
            del _asd

    guess._forge_external_vae = has_external_vae

    guess.clip_target = guess.clip_target(sd)
    guess.model_type = guess.model_type(sd)
    guess.ztsnr = "ztsnr" in sd

    sd = guess.process_vae_state_dict(sd)

    state_dict = {guess.unet_target: try_filter_state_dict(sd, guess.unet_key_prefix), guess.vae_target: try_filter_state_dict(sd, guess.vae_key_prefix)}

    sd = guess.process_clip_state_dict(sd)

    for k, v in guess.clip_target.items():
        state_dict[v] = try_filter_state_dict(sd, [k + "."])

    state_dict["ignore"] = sd

    if "Anima" in guess.huggingface_repo:
        process_anima(state_dict["transformer"], state_dict["text_encoder"])
    if "PiD" in guess.huggingface_repo:
        process_pid(state_dict["transformer"])
        state_dict["vae"]["_dim"] = guess.unet_config["lq_latent_channels"]

    print_dict = {k: len(v) for k, v in state_dict.items()}
    logger.debug(f"StateDict Keys: {print_dict}")

    del state_dict["ignore"]

    return state_dict, guess


@torch.inference_mode()
def _forge_loader_from_components(state_dicts, estimated_config, sd: os.PathLike, *, metadata_plan=False) -> "ForgeDiffusionEngine":
    repo_name: str = estimated_config.huggingface_repo
    engine_type = next((engine for engine in possible_models
                        if any(type(estimated_config) is guess for guess in engine.matched_guesses)), None)
    if engine_type is None:
        raise ModuleNotFoundError("Failed to recognize model...")

    backend.args.dynamic_args.reset()
    backend.args.dynamic_args.kontext = "kontext" in str(sd).lower()
    backend.args.dynamic_args.edit = "qwen" in str(sd).lower() and "edit" in str(sd).lower()
    backend.args.dynamic_args.qwen21 = "Qwen-Image-2.1" in repo_name
    backend.args.dynamic_args.nunchaku = getattr(estimated_config, "nunchaku", False)
    backend.args.dynamic_args.klein = "klein" in repo_name
    legacy_flags = engine_type.legacy_model_flags
    backend.args.dynamic_args.wan = "wan" in legacy_flags
    backend.args.dynamic_args.pid = "pid" in legacy_flags
    backend.args.dynamic_args.anima = "Anima" in repo_name
    backend.args.dynamic_args.krea2 = "Krea-2" in repo_name
    backend.args.dynamic_args.moss = "MOSS-Image" in repo_name

    if "xl" in repo_name and "rectified" in str(sd).lower():
        estimated_config.sampling_settings["RF"] = True

    if getattr(estimated_config, "nunchaku", False):
        estimated_config.unet_config["filename"] = str(sd)

    from diffusers import DiffusionPipeline

    local_path = os.path.join(HF, repo_name)
    config: dict = DiffusionPipeline.load_config(local_path)

    huggingface_components = {}
    for component_name, v in config.items():
        if isinstance(v, list) and len(v) == 2:
            lib_name, cls_name = v
            component_sd = state_dicts.pop(component_name, None)
            if metadata_plan:
                from backend.loading.checkpoint.metadata_checkpoint import (dense_component_streaming_supported,
                                                         dense_t5_streaming_supported,
                                                         marked_component_streaming_supported, materialize_component)
                from backend.single_gpu_fastpaths import single_gpu_flag
                # These native paths inspect key names, counts and dtypes
                # before their consuming loader. VAE and unrecognized
                # exporter-specific transformations remain eager.
                dense_classes = ("Qwen3Model", "Qwen3ForCausalLM", "Qwen3VLModel",
                                 "Qwen3VLForConditionalGeneration", "Qwen3_5Model",
                                 "FluxTransformer2DModel", "Flux2Transformer2DModel",
                                 "ZImageTransformer2DModel", "Lumina2Transformer2DModel",
                                 "CosmosTransformer3DModel", "Krea2Transformer2DModel",
                                 "WanTransformer3DModel")
                streaming = cls_name in dense_classes and (
                    dense_component_streaming_supported(component_sd)
                    or single_gpu_flag("remaining_experiments")
                    and marked_component_streaming_supported(component_sd))
                if not streaming and single_gpu_flag("experimental_memory_optimizations"):
                    streaming = dense_t5_streaming_supported(component_name, lib_name, cls_name, component_sd)
                if not streaming:
                    with phase("checkpoint/materialize/" + component_name):
                        materialize_component(component_sd)
            with phase("checkpoint/component/" + component_name):
                component = load_huggingface_component(estimated_config, component_name, lib_name, cls_name, local_path, component_sd)
            if component_sd is not None:
                del component_sd
            if component is not None:
                huggingface_components[component_name] = component

    del state_dicts

    config_filename = os.path.splitext(sd)[0] + ".yaml"
    yaml_pred_type = None

    if os.path.isfile(config_filename):
        with open(config_filename, "r") as stream:
            yaml_config: dict[str, dict] = yaml.safe_load(stream)

        _params: dict[str, dict] = yaml_config.get("model", {}).get("params", {})
        _pred_type: str = _params.get("parameterization", "") or _params.get("denoiser_config", {}).get("params", {}).get("scaling_config", {}).get("target", "")

        if _pred_type == "v" or _pred_type.endswith(".VScaling"):
            yaml_pred_type = "v_prediction"
        else:
            yaml_pred_type = None

    PRED_TYPES = {
        "EPS": "epsilon",
        "V_PREDICTION": "v_prediction",
        "FLUX": "const",
        "FLOW": "const",
    }

    if "prediction_type" in getattr(huggingface_components.get("scheduler", None), "config", {}):
        if yaml_pred_type:
            huggingface_components["scheduler"].config.prediction_type = yaml_pred_type
        elif estimated_config.model_type.name in PRED_TYPES:
            huggingface_components["scheduler"].config.prediction_type = PRED_TYPES[estimated_config.model_type.name]

    return engine_type(estimated_config=estimated_config, huggingface_components=huggingface_components)


@torch.inference_mode()
@timed("checkpoint/loader")
def forge_loader(sd: os.PathLike, additional_state_dicts: list[os.PathLike] = None) -> "ForgeDiffusionEngine":
    """Load a checkpoint through Forge's normal component loader."""
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.metadata_checkpoint import (MetadataCheckpoint, MetadataPlanUnsupported,
                                              component_metadata_supported, dense_component_streaming_supported,
                                              mapped_gguf_component_supported)
    files = [sd, *(additional_state_dicts if isinstance(additional_state_dicts, list) else [])]
    suffixes = [os.path.splitext(str(path).lower())[1] for path in files]
    safe_suffixes = (".safetensors", ".sft")
    if (single_gpu_flag("memory_safeguards") and any(s in safe_suffixes for s in suffixes)
            and all(s in (*safe_suffixes, ".gguf") for s in suffixes)):
        # Admit only the audited native shape/key detection paths. Data
        # transformations and unrecognized models retain the eager loader.
        from huggingface_guess import model_list
        supported = (model_list.Flux, model_list.FluxSchnell, model_list.Flux2K4B,
                     model_list.Flux2K9B, model_list.ZImage, model_list.Anima, model_list.Krea2,
                     model_list.WAN21_T2V, model_list.WAN21_I2V)
        with MetadataCheckpoint(disable_mmap=utils.DISABLE_MMAP) as plan:
            try:
                def mixed_source(path, **kwargs):
                    # GGUF remapping may require actual values. Keep the
                    # existing GGUF reader; defer only safetensors sources.
                    if str(path).lower().endswith(".gguf"):
                        return load_torch_file(path, **kwargs)
                    return plan.load_file(path, **kwargs)
                state_dicts, estimated_config = split_state_dict(sd, additional_state_dicts=additional_state_dicts,
                                                                 load_file = mixed_source,
                                                                 native_safetensors_reader = True)
                if (type(estimated_config) not in supported or getattr(estimated_config, "nunchaku", False)
                        or not component_metadata_supported(state_dicts)):
                    raise MetadataPlanUnsupported("Unaudited component routing")
                # Wan GGUF experts retain their ordinary packed leaf loader;
                # eligible dense auxiliary safetensors remain deferred until
                # their own component load. Do not retry a partial engine.
                if type(estimated_config) in (model_list.WAN21_T2V, model_list.WAN21_I2V):
                    transformer = state_dicts.get("transformer")
                    if not (dense_component_streaming_supported(transformer)
                            or mapped_gguf_component_supported(transformer)):
                        raise MetadataPlanUnsupported("Unaudited Wan checkpoint storage")
            except (MetadataPlanUnsupported, AttributeError, TypeError, NotImplementedError, ModuleNotFoundError, KeyError, AssertionError):
                # No model has been constructed yet. Drop descriptors/small
                # tensors before the standard load; never retry a partial model.
                state_dicts = estimated_config = None
                logger.debug("Metadata-first checkpoint planning declined; using native eager loading")
            else:
                return _forge_loader_from_components(state_dicts, estimated_config, sd, metadata_plan=True)
    state_dicts, estimated_config = split_state_dict(sd, additional_state_dicts=additional_state_dicts)
    return _forge_loader_from_components(state_dicts, estimated_config, sd)
