import json
import logging
import os
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Optional

from backend.logging import setup_logger
from modules.paths_internal import presets_dir

logger = logging.getLogger("presets")
setup_logger(logger)

_PRESET_SET = False
_registered_presets: dict[str, dict] = {}




class PresetArch(Enum):
    sd = 1  # SD1
    xl = 2  # SDXL
    flux = 3  # Flux.1
    klein = 4  # Flux.2
    qwen = 5  # Qwen-Image
    lumina = 6  # Lumina-Image-2.0
    zit = 7  # Z-Image-Turbo
    wan = 8  # Wan2.2
    anima = 9  # Anima
    pid = 11  # PiD
    krea = 12  # Krea2
    qwen21 = 15  # Qwen-Image-2.1
    ltx2 = 13  # LTX-2.3 video
    ideogram = 14  # Ideogram 4
    moss = 16  # MOSS-Image

    @staticmethod
    def choices() -> list[str]:
        return [preset.name for preset in PresetArch] + list(_registered_presets)

    @staticmethod
    def builtin_choices() -> list[str]:
        return [preset.name for preset in PresetArch]


SAMPLERS = {
    PresetArch.sd: "Euler a",
    PresetArch.xl: "Euler a",
    PresetArch.flux: "Euler",
    PresetArch.klein: "Euler",
    PresetArch.qwen: "LCM",
    PresetArch.lumina: "Res Multistep",
    PresetArch.zit: "Euler",
    PresetArch.wan: "Euler",
    PresetArch.anima: "ER SDE",
    PresetArch.pid: "LCM",
    PresetArch.krea: "Euler",
    PresetArch.qwen21: "Euler",
    PresetArch.ltx2: "Euler",
    PresetArch.ideogram: "Euler",
    PresetArch.moss: "Euler",
}

SCHEDULERS = {
    PresetArch.sd: "Automatic",
    PresetArch.xl: "Automatic",
    PresetArch.flux: "Beta",
    PresetArch.klein: "Beta",
    PresetArch.qwen: "Normal",
    PresetArch.lumina: "Simple",
    PresetArch.zit: "Beta",
    PresetArch.wan: "Simple",
    PresetArch.anima: "Beta",
    PresetArch.pid: "Simple",
    PresetArch.krea: "Simple",
    PresetArch.qwen21: "Simple",
    PresetArch.ltx2: "Simple",
    PresetArch.ideogram: "Simple",
    PresetArch.moss: "Simple",
}

STEPS = {
    PresetArch.sd: 32,
    PresetArch.xl: 24,
    PresetArch.flux: 20,
    PresetArch.klein: 4,
    PresetArch.qwen: 8,
    PresetArch.lumina: 32,
    PresetArch.zit: 9,
    PresetArch.wan: 4,
    PresetArch.anima: 32,
    PresetArch.pid: 4,
    PresetArch.krea: 8,
    PresetArch.qwen21: 32,
    PresetArch.ltx2: 30,
    PresetArch.ideogram: 48,
    PresetArch.moss: 50,
}

CFG = {
    PresetArch.sd: 6.0,
    PresetArch.xl: 4.5,
    PresetArch.flux: 1.0,
    PresetArch.klein: 1.0,
    PresetArch.qwen: 1.0,
    PresetArch.lumina: 4.0,
    PresetArch.zit: 1.0,
    PresetArch.wan: 1.0,
    PresetArch.anima: 4.0,
    PresetArch.pid: 1.0,
    PresetArch.krea: 1.0,
    PresetArch.qwen21: 2.5,
    PresetArch.ltx2: 3.0,
    PresetArch.ideogram: 7.0,
    PresetArch.moss: 3.0,
}

DISTILL = {
    PresetArch.flux: 3.0,
}

SHIFT = {
    PresetArch.xl: -9.0,
    PresetArch.lumina: 6.0,
    PresetArch.zit: 9.0,
    PresetArch.wan: 5.0,
    PresetArch.anima: 3.0,
    PresetArch.pid: -1.5,
    PresetArch.krea: -1.15,
    PresetArch.moss: 5.0,
}

FRAMES = {
    PresetArch.wan.name: 16,
    PresetArch.ltx2.name: 8,
}

@dataclass(frozen=True)
class NativePipelineProfile:
    marker: str
    module: str
    tab: str
    model_id: str
    pipeline_classes: tuple[str, ...]
    extra_components: tuple[str, ...]
    decoder_option: str | None = None
    media_kind: str = "image"
    default_width: int = 1024
    default_height: int = 1024
    decoder_choices: str = "_prunavaed_choices"
    decoder_value: str = "_prunavaed_value"


NATIVE_PIPELINES = {
    PresetArch.ltx2.name: NativePipelineProfile(
        "LTX2", "modules.interface.ui_ltx2_video", "ltx_video", "diffusers/LTX-2.3-Diffusers",
        ("LTX2Pipeline", "LTX2ImageToVideoPipeline", "LTX2ConditionPipeline"),
        ("audio_vae", "vocoder", "connectors"), decoder_option="ltx2_prunavaed_path", media_kind="video",
        default_width=768, default_height=512),
    PresetArch.ideogram.name: NativePipelineProfile(
        "Ideogram4", "modules.interface.ui_ideogram", "ideogram", "ideogram-ai/ideogram-v4",
        ("Ideogram4Pipeline",), ("unconditional_transformer",)),
}


def native_pipeline_profile(architecture):
    return NATIVE_PIPELINES.get(architecture)


def native_pipeline_by_marker(marker):
    return next((profile for profile in NATIVE_PIPELINES.values() if profile.marker == marker), None)


_DEFAULT_CAPABILITIES = {
    "txt2img": True,
    "img2img": True,
    "hires": True,
    "cfg": True,
    "negative_prompt": True,
    "txt2img_batch_count": True,
    "img2img_batch_count": True,
    "txt2img_batch_size": True,
    "img2img_batch_size": True,
    "img2img_denoising": True,
    "standard_sampling": True,
    "img2img_batch_tab": True,
    "inpaint": True,
    "distilled_guidance": False,
}

_CAPABILITIES = {
    PresetArch.flux.name: {"cfg": False, "negative_prompt": False, "distilled_guidance": True},
    PresetArch.klein.name: {"cfg": False, "negative_prompt": False},
    PresetArch.qwen.name: {"cfg": False, "negative_prompt": False},
    PresetArch.zit.name: {"cfg": False, "negative_prompt": False},
    PresetArch.wan.name: {"cfg": False, "negative_prompt": False, "hires": False},
    "ernie": {"cfg": False, "negative_prompt": False},
    PresetArch.pid.name: {
        "txt2img": False,
        "cfg": False,
        "negative_prompt": False,
        "hires": False,
        "img2img_batch_size": False,
    },
    PresetArch.krea.name: {"cfg": False, "negative_prompt": False},
    PresetArch.ltx2.name: {
        "standard_sampling": False,
        "inpaint": False,
        "hires": False,
        "txt2img_batch_count": False,
        "img2img_batch_count": False,
        "img2img_denoising": False,
        "img2img_batch_tab": False,
    },
    PresetArch.ideogram.name: {
        "standard_sampling": False,
        "inpaint": False,
        "hires": False,
        "negative_prompt": False,
        "img2img": False,
        "img2img_batch_count": False,
        "img2img_batch_size": False,
        "img2img_denoising": False,
        "img2img_batch_tab": False,
        # Ideogram's shared txt2img wrapper uses Batch Size as num_images.
        "txt2img_batch_count": False,
    },
}


_MODEL_CAPABILITIES = {
    # These are derived from the model implementations, not from their saved
    # UI defaults.  The preset table below is only needed before a checkpoint
    # has been loaded and its detected config is available.
    "flux": {"cfg": False, "negative_prompt": False},
    "flux2": {"cfg": False, "negative_prompt": False},
    "chroma": {"cfg": False, "negative_prompt": False},
    "qwen_image": {"cfg": False, "negative_prompt": False},
    "lumina2": {"cfg": True, "negative_prompt": True},
    "anima": {"cfg": True, "negative_prompt": True},
    "wan2.1": {"cfg": False, "negative_prompt": False, "hires": False},
    "krea2": {"cfg": False, "negative_prompt": False},
    "ernie": {"cfg": False, "negative_prompt": False},
    "pid": {
        "txt2img": False,
        "cfg": False,
        "negative_prompt": False,
        "hires": False,
        "img2img_batch_size": False,
    },
}


def _get_loaded_model_capabilities(model) -> dict[str, bool]:
    """Read restrictions from the detected Forge model config when available."""
    config = getattr(model, "model_config", None)
    unet_config = getattr(config, "unet_config", {}) or {}
    image_model = unet_config.get("image_model")
    capabilities = _MODEL_CAPABILITIES.get(image_model, {}).copy()

    # Wan T2V accepts a single image as img2img input, but its 36-channel
    # video conditioning path is only valid for I2V/first-frame inputs.
    if image_model == "wan2.1" and unet_config.get("model_type") == "t2v":
        capabilities["img2img_batch_size"] = False

    # Lumina2 and Z-Image share a detector; only the 3840-dim Z-Image config
    # is the fixed-CFG turbo variant.
    if image_model == "lumina2" and unet_config.get("dim") == 3840:
        capabilities.update({"cfg": False, "negative_prompt": False})

    return capabilities


def get_capabilities(arch: str, checkpoint: str = "", model=None) -> dict[str, bool]:
    """Return UI and processing constraints, preferring detected model metadata."""
    capabilities = _DEFAULT_CAPABILITIES.copy()
    capabilities.update(_CAPABILITIES.get(arch, {}))

    # Once Forge has loaded the checkpoint, its detected architecture is the
    # source of truth.  This keeps changing preset defaults from changing the
    # actual model restrictions.
    capabilities.update(_get_loaded_model_capabilities(model))
    if model is not None:
        if not getattr(model, "supports_txt2img", True):
            capabilities["txt2img"] = False
        if getattr(model, "samples_in_pixel_space", False):
            capabilities["inpaint"] = False

    # Flux Schnell has no guidance embedding or distilled-CFG input.
    if model is None and arch == PresetArch.flux.name and "schnell" in str(checkpoint).lower():
        capabilities.update({"cfg": False, "negative_prompt": False, "distilled_guidance": False})
    elif model is not None and hasattr(model, "use_distilled_cfg_scale"):
        capabilities["distilled_guidance"] = bool(model.use_distilled_cfg_scale)

    return capabilities


def use_distill(arch: str) -> bool:
    return arch in [preset.name for preset in DISTILL.keys()]


def use_shift(arch: str) -> bool:
    return arch in [preset.name for preset in SHIFT.keys()]


def is_video(arch: str) -> int:
    return FRAMES.get(arch, 1)


def register(options_templates: dict):
    from gradio import Dropdown, Slider

    from modules.options import OptionInfo, OptionRow, options_section
    from modules.shared_items import list_samplers, list_schedulers
    from modules_forge.native.native_pipeline_speed import ATTENTION_BACKEND_CHOICES, OFFLOAD_CHOICES
    from modules.shared import cmd_opts

    for arch in PresetArch:
        name = arch.name

        native = native_pipeline_profile(name)
        checkpoint_default = native.model_id if native is not None else None
        if name in cmd_opts.disable_preset:
            continue

        options_templates.update(
            options_section(
                (None, "Forge Hidden Options"),
                {
                    f"forge_checkpoint_{name}": OptionInfo(checkpoint_default),
                    f"forge_additional_modules_{name}": OptionInfo([]),
                    f"forge_unet_storage_dtype_{name}": OptionInfo("Automatic"),
                },
            )
        )

        sampler, scheduler = SAMPLERS[arch], SCHEDULERS[arch]

        options_templates.update(
            options_section(
                (f"ui_{name}", name.upper(), "presets"),
                {
                    f"{name}_t2i_ss1": OptionRow(),
                    f"{name}_t2i_sampler": OptionInfo(sampler, "txt2img Sampler", Dropdown, lambda: {"choices": [x.name for x in list_samplers()], "allow_custom_value": True}),
                    f"{name}_t2i_scheduler": OptionInfo(scheduler, "txt2img Scheduler", Dropdown, lambda: {"choices": list_schedulers(), "allow_custom_value": True}),
                    f"{name}_t2i_ss0": OptionRow(),
                    f"{name}_i2i_ss1": OptionRow(),
                    f"{name}_i2i_sampler": OptionInfo(sampler, "img2img Sampler", Dropdown, lambda: {"choices": [x.name for x in list_samplers()], "allow_custom_value": True}),
                    f"{name}_i2i_scheduler": OptionInfo(scheduler, "img2img Scheduler", Dropdown, lambda: {"choices": list_schedulers(), "allow_custom_value": True}),
                    f"{name}_i2i_ss0": OptionRow(),
                },
            )
        )

        step = STEPS[arch]

        options_templates.update(
            options_section(
                (f"ui_{name}", name.upper(), "presets"),
                {
                    f"{name}_steps1": OptionRow(),
                    f"{name}_t2i_step": OptionInfo(step, "txt2img Steps", Slider, {"minimum": 0, "maximum": 150, "step": 1}),
                    f"{name}_t2i_hr_step": OptionInfo(step, "txt2img Hires. Steps", Slider, {"minimum": 0, "maximum": 150, "step": 1}),
                    f"{name}_i2i_step": OptionInfo(step, "img2img Steps", Slider, {"minimum": 0, "maximum": 150, "step": 1}),
                    f"{name}_steps0": OptionRow(),
                },
            )
        )

        cfg = CFG[arch]

        options_templates.update(
            options_section(
                (f"ui_{name}", name.upper(), "presets"),
                {
                    f"{name}_cfg1": OptionRow(),
                    f"{name}_t2i_cfg": OptionInfo(cfg, "txt2img CFG", Slider, {"minimum": 0, "maximum": 24, "step": 0.5}),
                    f"{name}_t2i_hr_cfg": OptionInfo(cfg, "txt2img Hires. CFG", Slider, {"minimum": 0, "maximum": 24, "step": 0.5}),
                    f"{name}_i2i_cfg": OptionInfo(cfg, "img2img CFG", Slider, {"minimum": 0, "maximum": 24, "step": 0.5}),
                    f"{name}_cfg0": OptionRow(),
                },
            )
        )

        if (distill := DISTILL.get(arch, None)) is not None:
            options_templates.update(
                options_section(
                    (f"ui_{name}", name.upper(), "presets"),
                    {
                        f"{name}_dcfg1": OptionRow(),
                        f"{name}_t2i_dcfg": OptionInfo(distill, "txt2img Distilled CFG", Slider, {"minimum": 1, "maximum": 24, "step": 0.5}),
                        f"{name}_t2i_hr_dcfg": OptionInfo(distill, "txt2img Hires. Distilled CFG", Slider, {"minimum": 1, "maximum": 24, "step": 0.5}),
                        f"{name}_i2i_dcfg": OptionInfo(distill, "img2img Distilled CFG", Slider, {"minimum": 1, "maximum": 24, "step": 0.5}),
                        f"{name}_dcfg0": OptionRow(),
                    },
                )
            )

        if (shift := SHIFT.get(arch, None)) is not None:
            options_templates.update(
                options_section(
                    (f"ui_{name}", name.upper(), "presets"),
                    {
                        f"{name}_show_shift": OptionInfo((shift > 0.0), "Display Shift Slider"),
                        f"{name}_dcfg1": OptionRow(),
                        f"{name}_t2i_dcfg": OptionInfo(abs(shift), "txt2img Shift", Slider, {"minimum": 1, "maximum": 24, "step": 0.5}),
                        f"{name}_t2i_hr_dcfg": OptionInfo(abs(shift), "txt2img Hires. Shift", Slider, {"minimum": 1, "maximum": 24, "step": 0.5}),
                        f"{name}_i2i_dcfg": OptionInfo(abs(shift), "img2img Shift", Slider, {"minimum": 1, "maximum": 24, "step": 0.5}),
                        f"{name}_dcfg0": OptionRow(),
                    },
                )
            )

        if (fps := FRAMES.get(arch.name, 1)) > 1:
            from modules.generation.video_workflow import frame_range, video_profile
            minimum, maximum, stride = frame_range(name, fps)
            profile = video_profile(name)
            default_frames = profile.default_frames if profile is not None and not profile.native_image_tabs else 1
            options_templates.update(
                options_section(
                    (f"ui_{name}", name.upper(), "presets"),
                    {
                        f"{name}_batch1": OptionRow(),
                        f"{name}_t2i_batch_size": OptionInfo(default_frames, "txt2img Frames", Slider, {"minimum": minimum, "maximum": maximum, "step": stride}),
                        f"{name}_i2i_batch_size": OptionInfo(default_frames, "img2img Frames", Slider, {"minimum": minimum, "maximum": maximum, "step": stride}),
                        f"{name}_batch0": OptionRow(),
                    },
                )
            )
        else:
            options_templates.update(
                options_section(
                    (f"ui_{name}", name.upper(), "presets"),
                    {
                        f"{name}_batch1": OptionRow(),
                        f"{name}_t2i_batch_size": OptionInfo(1, "txt2img Batch Size", Slider, {"minimum": 1, "maximum": 8, "step": 1}),
                        f"{name}_i2i_batch_size": OptionInfo(1, "img2img Batch Size", Slider, {"minimum": 1, "maximum": 8, "step": 1}),
                        f"{name}_batch0": OptionRow(),
                    },
                )
            )

        options_templates.update(
            options_section(
                (f"ui_{name}", name.upper(), "presets"),
                {
                    f"{name}_t2i_dim1": OptionRow(),
                    f"{name}_t2i_width": OptionInfo(native.default_width if native is not None else 0, "txt2img Width", Slider, {"minimum": 0, "maximum": 2048, "step": 64}),
                    f"{name}_i2i_width": OptionInfo(native.default_width if native is not None else 0, "img2img Width", Slider, {"minimum": 0, "maximum": 2048, "step": 64}),
                    f"{name}_t2i_dim0": OptionRow(),
                    f"{name}_i2i_dim1": OptionRow(),
                    f"{name}_t2i_height": OptionInfo(native.default_height if native is not None else 0, "txt2img Height", Slider, {"minimum": 0, "maximum": 2048, "step": 64}),
                    f"{name}_i2i_height": OptionInfo(native.default_height if native is not None else 0, "img2img Height", Slider, {"minimum": 0, "maximum": 2048, "step": 64}),
                    f"{name}_i2i_dim0": OptionRow(),
                },
            )
        )

        if arch is PresetArch.ltx2:
            from gradio import Checkbox, Number, Radio, Textbox

            options_templates.update(
                options_section(
                    ("ui_ltx2", "LTX2", "presets"),
                    {
                        "ltx2_model_path": OptionInfo("diffusers/LTX-2.3-Diffusers", "Model path or Hugging Face ID", Textbox),
                        "ltx2_prunavaed_path": OptionInfo("", "VAE / Decoder", Textbox),
                        "ltx2_offload": OptionInfo("model", "CPU offload", Radio, {"choices": OFFLOAD_CHOICES}),
                        "ltx2_attention_backend": OptionInfo("automatic", "Attention backend", Dropdown, {"choices": ATTENTION_BACKEND_CHOICES}).info("Automatic prefers Sage, then Flash, then native SDPA"),
                        "ltx2_precision": OptionInfo("automatic", "Precision", Radio, {"choices": ["automatic", "bfloat16", "float16"]}),
                        "ltx2_auto_vae_tiling": OptionInfo(True, "Automatic VAE tiling", Checkbox).info("enable tiling only when the estimated decode may not fit in VRAM"),
                        "ltx2_tile_vae": OptionInfo(True, "Force VAE tiling", Checkbox).info("used when automatic VAE tiling is disabled"),
                        "ltx2_prompt_cache": OptionInfo(True, "Cache prompt embeddings", Checkbox).info("cache the last four encoded prompts"),
                        "ltx2_compile": OptionInfo(False, "Compile denoiser", Checkbox).info("experimental; requires CUDA and CPU offload set to none"),
                        "ltx2_fps": OptionInfo(24, "FPS", Number, {"minimum": 1, "maximum": 60, "step": 1}),
                        "ltx2_stg": OptionInfo(1.0, "Video STG", Number, {"minimum": 0, "maximum": 10, "step": 0.1}),
                        "ltx2_modality": OptionInfo(3.0, "Video modality", Number, {"minimum": 0, "maximum": 10, "step": 0.1}),
                        "ltx2_audio_guidance": OptionInfo(7.0, "Audio CFG", Number, {"minimum": 0, "maximum": 20, "step": 0.1}),
                        "ltx2_audio_stg": OptionInfo(1.0, "Audio STG", Number, {"minimum": 0, "maximum": 10, "step": 0.1}),
                        "ltx2_audio_modality": OptionInfo(3.0, "Audio modality", Number, {"minimum": 0, "maximum": 10, "step": 0.1}),
                        "ltx2_guidance_rescale": OptionInfo(0.7, "Guidance rescale", Number, {"minimum": 0, "maximum": 1, "step": 0.05}),
                        "ltx2_guidance_blocks": OptionInfo("28", "Spatio-temporal guidance blocks", Textbox),
                        "ltx2_seed": OptionInfo(-1, "Seed", Number, {"minimum": -1, "maximum": 2**31 - 1, "step": 1}),
                        "ltx2_include_audio": OptionInfo(True, "Include generated audio", Checkbox),
                        "ltx2_cross_timestep_mode": OptionInfo("Automatic", "Cross timestep mode", Dropdown, {"choices": ["Automatic", "LTX-2.3", "LTX-2.0"]}),
                        "ltx2_workflow": OptionInfo("Full", "LTX workflow", Dropdown, {"choices": ["Full", "Distilled 8", "Full + refine 2x", "Distilled + refine 2x"]}),
                        "ltx2_quantization": OptionInfo("Checkpoint", "LTX native quantization (experimental)", Dropdown, {"choices": ["Checkpoint", "NF4 denoisers", "NF4 denoisers + text encoder"]}),
                        "ltx2_upsampler_path": OptionInfo("", "Local latent upsampler directory", Textbox),
                        "ltx2_refine_lora": OptionInfo("", "Local distilled refinement LoRA", Textbox),
                    },
                )
            )

        if arch is PresetArch.ideogram:
            options_templates.update(
                options_section(
                    ("ui_ideogram", "IDEOGRAM", "presets"),
                    {
                        "ideogram_model_path": OptionInfo("ideogram-ai/ideogram-v4", "Model path or Hugging Face ID", Textbox),
                        "ideogram_offload": OptionInfo("model", "CPU offload", Radio, {"choices": OFFLOAD_CHOICES}),
                        "ideogram_attention_backend": OptionInfo("automatic", "Attention backend", Dropdown, {"choices": ATTENTION_BACKEND_CHOICES}).info("Automatic prefers Sage, then Flash, then native SDPA"),
                        "ideogram_precision": OptionInfo("automatic", "Precision", Radio, {"choices": ["automatic", "bfloat16", "float16"]}),
                        "ideogram_auto_vae_tiling": OptionInfo(True, "Automatic VAE tiling", Checkbox).info("enable tiling only when the estimated decode may not fit in VRAM"),
                        "ideogram_tile_vae": OptionInfo(True, "Force VAE tiling", Checkbox).info("used when automatic VAE tiling is disabled"),
                        "ideogram_prompt_cache": OptionInfo(True, "Cache prompt embeddings", Checkbox).info("cache the last four encoded prompts"),
                        "ideogram_compile": OptionInfo(False, "Compile denoiser", Checkbox).info("experimental; requires CUDA and CPU offload set to none"),
                        "ideogram_polish_guidance": OptionInfo(True, "Final CFG polishing", Checkbox),
                        "ideogram_recipe": OptionInfo("Custom", "Sampler recipe", Dropdown, {"choices": ["Custom", "Quality 48", "Default 20", "Turbo 12"]}),
                        "ideogram_custom_schedule": OptionInfo("", "Custom CFG schedule", Textbox),
                        "ideogram_quantization": OptionInfo("Checkpoint", "Native quantization", Dropdown, {"choices": ["Checkpoint", "NF4 denoisers", "NF4 denoisers + text encoder"]}),
                        "ideogram_enhancer_path": OptionInfo("", "Local prompt enhancer head directory", Textbox),
                        "ideogram_mu": OptionInfo(0.0, "Flow schedule mu", Number, {"minimum": -10, "maximum": 10, "step": 0.1}),
                        "ideogram_std": OptionInfo(1.5, "Flow schedule std", Number, {"minimum": 0.01, "maximum": 10, "step": 0.1}),
                        "ideogram_prompt_upsampling": OptionInfo(False, "Prompt upsampling", Checkbox),
                        "ideogram_prompt_temperature": OptionInfo(1.0, "Prompt upsampling temperature", Number, {"minimum": 0.1, "maximum": 2, "step": 0.1}),
                        "ideogram_seed": OptionInfo(-1, "Seed", Number, {"minimum": -1, "maximum": 2**31 - 1, "step": 1}),
                    },
                )
            )


def register_arch(arch: str, preset: "dict | Preset"):
    """
    Register an additional architecture and its Preset from an extension

    Registered architectures are included in `PresetArch.choices()` and in `load_presets()`

    Call this function in `modules.script_callbacks.on_ui_settings`
    """
    if _PRESET_SET:
        raise RuntimeError("Cannot register architecture after forge_main_entry")

    assert (arch := arch.strip())
    if arch in PresetArch.builtin_choices() or arch in _registered_presets:
        raise ValueError(f'Architecture "{arch}" is already registered...')

    if isinstance(preset, dict):
        assert preset["arch"] == arch
    else:
        assert isinstance(preset, Preset) and preset.arch == arch
        preset = asdict(preset)

    _registered_presets[arch] = preset


@dataclass
class Sampling:
    sampler: str
    scheduler: str
    step: int
    cfg: float
    width: int
    height: int
    batch_size: Optional[int] = 1
    dcfg: Optional[float] = 1.0
    shift: Optional[float] = 1.0


@dataclass
class Preset:
    name: str
    arch: str
    t2i: Sampling
    hr: Sampling
    i2i: Sampling
    distill: Optional[bool] = False
    shift: Optional[bool] = False
    fps: Optional[int] = 0

    def __post_init__(self):
        for field in ("t2i", "hr", "i2i"):
            if isinstance(value := getattr(self, field), dict):
                setattr(self, field, Sampling(**value))


def load_presets(disabled: set[str], *, log: bool = True, main: bool = False, legacy_options=None) -> tuple[dict[str, "Preset"], dict[str, "Preset"]]:

    def load_json(filename: str, default: type) -> list | dict:
        if not os.path.isfile((path := os.path.join(presets_dir, filename))):
            return default()
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f'Failed to load "{path}":\n{e}')
            return default()

    # 1. Built-In Presets ; should not be modified except for upstream updates
    builtin_presets: list[dict] = load_json("builtin.json", list)

    if not all(
        (
            isinstance(builtin_presets, list),
            all(isinstance(preset, dict) for preset in builtin_presets),
            all(preset["arch"] in PresetArch.builtin_choices() for preset in builtin_presets),
        )
    ):
        raise ValueError("Invalid Built-In Presets...")

    # 2. Override Presets ; modified and/or renamed built-in presets, override default entries
    overrides: dict[str, dict] = load_json("overrides.json", dict)

    if not all(
        (
            isinstance(overrides, dict),
            all(isinstance(k, str) and isinstance(v, dict) for k, v in overrides.items()),
            all(arch in PresetArch.builtin_choices() for arch in overrides.keys()),
        )
    ):
        raise ValueError("Invalid Override Presets...")

    # 3. Registry
    all_presets: dict[str, "Preset"] = {}
    defaults: dict[str, "Preset"] = {}
    loaded: set[str] = set()

    def add_preset(preset: dict, *, is_override: bool = False):
        if not isinstance(preset, dict):
            logger.error(f"Skipping non-dict Preset:\n{preset!r}")
            return

        if not (name := str(preset.get("name", "")).strip()):
            logger.error(f"Skipping no-name Preset:\n{preset!r}")
            return

        if (arch := str(preset.get("arch", "")).strip()) not in PresetArch.choices():
            logger.error(f'Skipping Preset "{name}": unknown architecture "{arch}"...')
            return

        if name in loaded and not is_override:
            logger.error(f'Skipping Preset "{name}": duplicated name...')
            return

        if arch in disabled:
            return

        try:
            preset = Preset(**{**preset, "name": name, "arch": arch})
        except Exception as e:
            logger.error(f'Failed to load Preset "{name}":\n{e}')
            return

        all_presets[name] = preset
        loaded.add(name)

    for preset in builtin_presets:
        arch = preset["arch"]
        if (override := overrides.get(arch, None)) is not None:
            add_preset(override)
        else:
            if legacy_options:
                preset = {**preset}
                for field, prefix in (("t2i", "t2i"), ("hr", "t2i_hr"), ("i2i", "i2i")):
                    sampling = dict(preset[field])
                    for key in ("sampler", "scheduler", "step", "cfg", "width", "height", "batch_size", "dcfg", "shift"):
                        legacy_field = "dcfg" if key == "shift" else key
                        legacy_key = f"{arch}_{prefix}_{legacy_field}"
                        if legacy_key in legacy_options and (key not in ("dcfg", "shift") or (key == "dcfg") == (arch == "flux")):
                            sampling[key] = legacy_options[legacy_key]
                    preset[field] = sampling
                preset["shift"] = legacy_options.get(f"{arch}_show_shift", preset.get("shift", False))
            add_preset(preset)

    for preset in _registered_presets.values():
        add_preset(preset)

    defaults.update({p.arch: p for p in all_presets.values()})
    extension_names = {p["name"].strip() for p in _registered_presets.values()}

    # 4. User Presets ; newly added presets / modified Extension presets
    user_presets: list[dict] = load_json("user.json", list)

    if isinstance(user_presets, dict):
        user_presets = [user_presets]

    if not (isinstance(user_presets, list) and all(isinstance(preset, dict) for preset in user_presets)):
        logger.error('Invalid "user.json": expected a list of presets...')
        user_presets = []

    for preset in user_presets:
        name = str(preset.get("name", "")).strip()
        add_preset(preset, is_override=name in extension_names)

    if log:
        logger.info(f"Loaded {len(all_presets)} UI Presets")

    if main:
        global _PRESET_SET
        _PRESET_SET = True

    return defaults, all_presets


def reset_registration():
    global _PRESET_SET
    _PRESET_SET = False
    _registered_presets.clear()
