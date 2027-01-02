import html
import logging
import math
import os.path
import sys
from typing import Callable

import gradio as gr
import torch
from gradio.context import Context
from gradio.events import Dependency
from rich import print_json

from backend import memory_management
from backend.args import dynamic_args
from backend.logging import setup_logger
from modules import (
    infotext_utils,
    paths,
    processing,
    sd_models,
    shared,
    shared_items,
    ui_common,
)
from modules_forge.presets import (Preset, PresetArch, get_capabilities, load_presets, reset_registration,
                                  NATIVE_PIPELINES, native_pipeline_profile, use_distill)
from modules.generation.video_workflow import frame_range, video_geometry, legacy_video_controls, batch_slider_args, video_profile
from modules_forge.native.native_models import compatible_model_directories, is_compatible_model, select_model_path

logger = logging.getLogger("ui_models")
setup_logger(logger)

ui_forge_preset: gr.Radio
ui_checkpoint: gr.Dropdown
ui_vae: gr.Dropdown
ui_forge_unet_dtype: gr.Radio
ui_forge_vram_mode: gr.Dropdown
native_tabs: dict[str, gr.TabItem] = {}

forge_unet_storage_dtype_options: dict[str, tuple[torch.dtype, bool]] = {
    "Automatic": (None, False),
    "Automatic (fp16 LoRA)": (None, True),
    "float8-e4m3fn": (torch.float8_e4m3fn, False),
    "float8-e4m3fn (fp16 LoRA)": (torch.float8_e4m3fn, True),
    "float8-e5m2": (torch.float8_e5m2, False),
    "float8-e5m2 (fp16 LoRA)": (torch.float8_e5m2, True),
}


module_list: dict[str, os.PathLike] = {}
module_categories: dict[str, str] = {}
LTX2_MODEL_DEFAULT = "diffusers/LTX-2.3-Diffusers"
IDEOGRAM_MODEL_DEFAULT = "ideogram-ai/ideogram-v4"
NATIVE_PIPELINE_PRESETS = set(NATIVE_PIPELINES)
NATIVE_TAB_PRESETS = {profile.tab: name for name, profile in NATIVE_PIPELINES.items()}


def has_native_decoder(preset):
    profile = native_pipeline_profile(preset)
    return profile is not None and profile.decoder_option is not None


def native_decoder_controls(preset):
    from importlib import import_module
    profile = native_pipeline_profile(preset)
    module = import_module(profile.module)
    return (profile, module, getattr(module, profile.decoder_choices), getattr(module, profile.decoder_value))
MASK_TABS = {"img2img_inpaint", "img2img_inpaint_sketch", "img2img_inpaint_upload"}
PRESET_TAB_IDS = {*NATIVE_TAB_PRESETS, *MASK_TABS, "txt2img", "img2img", "img2img_batch"}


def register_native_tab(tab_id: str, tab: gr.TabItem):
    native_tabs[tab_id] = tab


def preset_tab_visible(tab_id: str, preset: str) -> bool:
    profile = video_profile(preset)
    if (tab_id in ("txt2img", "img2img") and profile is not None
            and not profile.native_image_tabs and not legacy_video_controls(preset, shared.opts)):
        return False
    if tab_id == "txt2img":
        return get_capabilities(preset)["txt2img"]
    if tab_id == "img2img":
        return get_capabilities(preset)["img2img"]
    if tab_id == "img2img_batch":
        return get_capabilities(preset)["img2img_batch_tab"]
    if tab_id in MASK_TABS:
        capabilities = get_capabilities(preset)
        return capabilities["inpaint"] and capabilities["img2img"]
    expected_preset = NATIVE_TAB_PRESETS.get(tab_id)
    return expected_preset is None or expected_preset == preset


def native_model_marker(preset: str) -> str:
    profile = native_pipeline_profile(preset)
    if profile is None:
        raise ValueError("No native pipeline registered for this preset")
    return profile.marker


def native_model_directories(preset: str) -> list[str]:
    return compatible_model_directories(native_model_marker(preset))


def native_model_is_compatible(value: str, preset: str) -> bool:
    return is_compatible_model(value, native_model_marker(preset))


def module_choices() -> list[tuple[str, str]]:
    """Return sorted display/value pairs for the module selector."""
    category_order = {"VAE": 0, "Text Encoder": 1}

    return [
        (f"{category} / {name}", name)
        for name, category in sorted(
            ((name, module_categories.get(name, "VAE")) for name in module_list),
            key = lambda item: (category_order.get(item[1], 99), shared.natural_sort_key(item[0])),
        )
    ]


def valid_module_values(values, choices: list[tuple[str, str]]) -> list[str]:
    """Keep saved module selections valid after a refresh or preset switch."""
    valid = {value for _, value in choices}
    return [os.path.basename(value) for value in values or [] if os.path.basename(value) in valid]


def vram_mode_update(*, apply_global=True):
    locked_mode = memory_management.commandline_vram_mode()
    mode = locked_mode or memory_management.normalize_vram_mode(getattr(shared.opts, "forge_vram_mode", "Automatic"))
    if locked_mode is None and apply_global:
        memory_management.set_vram_mode(mode)
    return gr.update(value=mode, choices=memory_management.vram_mode_choices(), interactive=locked_mode is None)


def unload_for_vram_mode_change():
    """Unload Forge and native pipelines before changing placement policy."""
    from modules import sd_models

    try:
        sd_models.unload_model_weights()
    except Exception:
        logger.debug("Forge model cleanup during VRAM mode change failed", exc_info=True)

    for module_name in (profile.module for profile in NATIVE_PIPELINES.values()):
        try:
            module = sys.modules.get(module_name)
            if module is not None:
                module.unload()
        except Exception:
            logger.debug("Native pipeline cleanup during VRAM mode change failed for %s", module_name, exc_info=True)

    memory_management.unload_all_models()
    memory_management.soft_empty_cache(force=True)
    processing.need_global_unload = True


def vram_mode_change(mode: str, save: bool = True) -> bool:
    locked_mode = memory_management.commandline_vram_mode()
    if locked_mode is not None:
        return False

    mode = memory_management.normalize_vram_mode(mode)
    if save and getattr(shared.opts, "forge_vram_mode", "Automatic") != mode:
        shared.opts.set("forge_vram_mode", mode)
        shared.opts.save(shared.config_filename)

    if memory_management.vram_mode_state(mode) is memory_management.vram_state:
        return True

    logger.info("Unloading models before applying VRAM mode: %s", mode)
    unload_for_vram_mode_change()
    memory_management.set_vram_mode(mode)
    return True


_presets: dict[str, Preset] = {}
_default_presets: dict[str, Preset] = {}


def preset_architecture(name: str) -> str:
    preset = _presets.get(name)
    return preset.arch if preset else name


def selected_preset_name() -> str:
    name = shared.opts.forge_preset_name
    if name in _presets and preset_architecture(name) == shared.opts.forge_preset:
        return name
    default = _default_presets.get(shared.opts.forge_preset)
    return default.name if default else next(iter(_presets))


def preset_model_setting(arch, key, legacy, default):
    name = selected_preset_name()
    models = shared.opts.forge_preset_models
    if key in models.get(name, {}):
        return models[name][key]
    if _default_presets.get(arch) is _presets.get(name):
        return getattr(shared.opts, f"{legacy}_{arch}", default)
    return default


def save_preset_model_setting(key, value):
    name = selected_preset_name()
    models = shared.opts.forge_preset_models
    return shared.opts.set("forge_preset_models", {**models, name: {**models.get(name, {}), key: value}})


def make_checkpoint_manager_ui():
    global ui_forge_preset, ui_checkpoint, ui_vae, ui_forge_unet_dtype, ui_forge_vram_mode, _event_refresh

    if shared.opts.sd_model_checkpoint in [None, "None", "none", ""]:
        if len(sd_models.checkpoints_list) == 0:
            sd_models.list_models()
        if len(sd_models.checkpoints_list) > 0:
            shared.opts.set("sd_model_checkpoint", next(iter(sd_models.checkpoints_list.values())).name)

    ckpt_list, vae_list = refresh_models()
    global _default_presets, _presets
    _default_presets, _presets = load_presets(set(shared.cmd_opts.disable_preset), main=True, legacy_options=shared.opts.data)
    allowed_presets = list(_presets)
    preset = preset_architecture(selected_preset_name()) if allowed_presets else None
    if not allowed_presets:
        raise ValueError("Forge requires at least one enabled UI preset")
    shared.opts.set("forge_preset", preset)
    ckpt_list = checkpoint_choices(preset, ckpt_list)
    checkpoint_value = checkpoint_value_for_preset(preset, ckpt_list)
    module_choices_value = module_choices()
    module_value = valid_module_values(shared.opts.forge_additional_modules, module_choices_value)
    module_label = "VAE / Text Encoder"
    module_multiselect = True
    module_visible = preset not in NATIVE_PIPELINE_PRESETS

    if has_native_decoder(preset):
        _, _, choices, value = native_decoder_controls(preset)
        module_label = "VAE / Decoder"
        module_choices_value = choices()
        module_value = value()
        module_multiselect = False

    ui_forge_preset = gr.Dropdown(
        label = "UI Preset",
        value = selected_preset_name(),
        choices = sorted(allowed_presets) if shared.cmd_opts.sort_preset else allowed_presets,
        elem_id = "forge_ui_preset",
    )

    ui_checkpoint = gr.Dropdown(
        label = checkpoint_label(preset),
        value = checkpoint_value,
        choices = ckpt_list,
        elem_id = "setting_sd_model_checkpoint",
        elem_classes = ["model_selection"],
        interactive = bool(ckpt_list),
    )

    ui_vae = gr.Dropdown(
        label = module_label,
        value = module_value,
        choices = module_choices_value,
        multiselect = module_multiselect,
        visible = module_visible,
        elem_id = "setting_sd_modules",
        elem_classes = ["model_selection"],
        interactive = bool(module_choices_value),
    )

    def refresh_model_list():
        ckpt_list, _ = refresh_models()
        current_preset = getattr(shared.opts, "forge_preset", "sd")
        choices = checkpoint_choices(current_preset, ckpt_list)
        return [
            gr.update(value=checkpoint_value_for_preset(current_preset, choices), choices=choices, label=checkpoint_label(current_preset), interactive=bool(choices)),
            module_dropdown_update(current_preset),
        ]

    refresh_button = ui_common.ToolButton(value=ui_common.refresh_symbol, elem_id="forge_refresh_checkpoint", tooltip="Refresh")
    _event_refresh = refresh_button.click(fn=refresh_model_list, outputs=[ui_checkpoint, ui_vae], queue=False)

    ui_forge_unet_dtype = gr.Dropdown(
        label = "Diffusion in Low Bits",
        value = None,
        choices = list(forge_unet_storage_dtype_options.keys()),
        visible = preset not in NATIVE_PIPELINE_PRESETS,
        elem_id = "forge_ui_dtype",
    )

    initial_vram_mode = memory_management.commandline_vram_mode() or memory_management.normalize_vram_mode(getattr(shared.opts, "forge_vram_mode", "Automatic"))
    ui_forge_vram_mode = gr.Dropdown(
        label = "VRAM Mode",
        value = initial_vram_mode,
        choices = memory_management.vram_mode_choices(),
        interactive = memory_management.commandline_vram_mode() is None,
        elem_id = "forge_vram_mode",
    )
    if memory_management.commandline_vram_mode() is None:
        memory_management.set_vram_mode(initial_vram_mode)

    from modules.call_queue import wrap_queued_call

    def current_preset_only(callback):
        def apply(value, preset):
            if preset == selected_preset_name():
                callback(value, preset_architecture(preset))
        return wrap_queued_call(apply)

    ui_checkpoint.input(current_preset_only(checkpoint_change), inputs=[ui_checkpoint, ui_forge_preset], queue=False, show_progress=False)
    ui_vae.input(current_preset_only(modules_change), inputs=[ui_vae, ui_forge_preset], queue=False, show_progress=False)
    ui_forge_unet_dtype.input(current_preset_only(dtype_change), inputs=[ui_forge_unet_dtype, ui_forge_preset], queue=False, show_progress=False)
    ui_forge_vram_mode.input(wrap_queued_call(vram_mode_change), inputs=[ui_forge_vram_mode], queue=False, show_progress=False)


def checkpoint_label(preset: str) -> str:
    return "Checkpoint"


def module_dropdown_update(preset: str):
    if has_native_decoder(preset):
        _, _, get_choices, get_value = native_decoder_controls(preset)
        choices = get_choices()
        return gr.update(
            value = get_value(),
            choices = choices,
            label = "VAE / Decoder",
            multiselect = False,
            visible = True,
            interactive = bool(choices),
        )

    choices = module_choices()
    value = [] if preset in NATIVE_PIPELINE_PRESETS else valid_module_values(
        preset_model_setting(preset, "modules", "forge_additional_modules", []), choices
    )
    return gr.update(
        value = value,
        choices = choices,
        label = "VAE / Text Encoder",
        multiselect = True,
        visible = preset not in NATIVE_PIPELINE_PRESETS,
        interactive = bool(choices) and preset not in NATIVE_PIPELINE_PRESETS,
    )


def ltx2_model_value() -> str:
    return native_model_value(PresetArch.ltx2.name)


def ideogram_model_value() -> str:
    return native_model_value(PresetArch.ideogram.name)


def native_model_value(preset: str) -> str:
    return select_model_path(
        native_model_marker(preset),
        getattr(shared.opts, f"forge_checkpoint_{preset}", ""),
        getattr(shared.opts, f"{preset}_model_path", ""),
    )


def checkpoint_choices(preset: str, choices: list[str]) -> list[str]:
    if preset not in NATIVE_PIPELINE_PRESETS:
        return choices

    model_value = native_model_value(preset)
    values = []
    for value in (model_value, *native_model_directories(preset)):
        if value and value not in values:
            values.append(value)
    return values


def checkpoint_value_for_preset(preset: str, choices: list[str]) -> str | None:
    choices = [str(choice) for choice in choices if choice not in (None, "")]
    if preset in NATIVE_PIPELINE_PRESETS:
        value = native_model_value(preset)
        return value if value in choices else None
    value = preset_model_setting(preset, "checkpoint", "forge_checkpoint", None) or shared.opts.sd_model_checkpoint
    value = str(value or "").strip()
    if value.lower() in {"none", "null"}:
        value = ""
    return value if value in choices else (choices[0] if choices else None)


def find_files_with_extensions(base_path: os.PathLike, extensions: list[str]) -> dict[str, os.PathLike]:
    found_files = {}
    for root, _, files in os.walk(base_path):
        for file in files:
            if any(file.endswith(ext) for ext in extensions):
                full_path = os.path.join(root, file)
                found_files[file] = full_path
    return found_files


def refresh_models() -> tuple[list[str], list[str]]:
    shared_items.refresh_checkpoints()
    shared_items.refresh_vae_list()

    file_extensions = ("ckpt", "pt", "pth", "bin", "safetensors", "sft", "gguf")

    refreshed_modules: dict[str, os.PathLike] = {}
    refreshed_categories: dict[str, str] = {}

    module_paths = [
        ("VAE", [os.path.join(paths.models_path, "VAE"), *shared.cmd_opts.vae_dirs]),
        ("Text Encoder", [os.path.join(paths.models_path, "text_encoder"), *shared.cmd_opts.text_encoder_dirs]),
    ]
    visited_paths = set()

    for category, roots in module_paths:
        for root in roots:
            root = os.path.abspath(os.fspath(root))
            if root in visited_paths:
                continue
            visited_paths.add(root)

            module_files = find_files_with_extensions(root, file_extensions)
            refreshed_modules.update(module_files)
            refreshed_categories.update({name: category for name in module_files})

    module_list.clear()
    module_categories.clear()
    module_list.update({name: refreshed_modules[name] for name in sorted(refreshed_modules, key=shared.natural_sort_key)})
    module_categories.update({name: refreshed_categories[name] for name in module_list})

    return shared_items.list_checkpoint_tiles(shared.opts.sd_checkpoint_dropdown_use_short), list(module_list)


def refresh_model_loading_parameters(*, refresh: bool = True, disable_log: bool = False):
    if not refresh:
        return

    from modules.sd_models import model_data, select_checkpoint

    checkpoint_info = select_checkpoint()
    if checkpoint_info is None:
        logger.critical('You do not have any model... Please download models to "models/Stable-diffusion"')
        return

    unet_storage_dtype, lora_fp16 = forge_unet_storage_dtype_options.get(shared.opts.forge_unet_storage_dtype, (None, False))

    loading_parameters = dict(checkpoint_info=checkpoint_info, additional_modules=shared.opts.forge_additional_modules, unet_storage_dtype=unet_storage_dtype)

    ckpt: str = checkpoint_info.filename
    modules: list[str] = [os.path.basename(x) for x in shared.opts.forge_additional_modules]
    dtype = str(unet_storage_dtype or [torch.float16, torch.bfloat16])

    if not disable_log:
        logger.info("Model Selected:")
        print_json(data=dict(checkpoint=os.path.basename(ckpt), modules=modules, dtype=dtype))

    if ckpt.endswith(("gguf", "GGUF")) and not lora_fp16:
        lora_fp16 = True
        if not disable_log:
            logger.warning("GGUF requires fp16 LoRA ; overriding option")

    online_lora = lora_fp16
    parameters_changed = model_data.forge_loading_parameters != loading_parameters
    lora_mode_changed = dynamic_args.online_lora != online_lora
    model_data.forge_loading_parameters = loading_parameters
    dynamic_args.online_lora = online_lora
    if not parameters_changed and not lora_mode_changed:
        return

    if not disable_log:
        logger.info(f"Patch LoRAs on-the-fly: {online_lora} (fp16={lora_fp16})")
        if not ckpt.endswith(("gguf", "GGUF")) and lora_fp16:
            logger.warning("on-the-fly WILL be slower ; enable only if you know what you are doing")

    processing.need_global_unload = True


def checkpoint_change(ckpt_name: str, preset: str, save=True, refresh=True) -> bool:
    """Save a checkpoint selection and return whether it changed."""
    if preset in NATIVE_PIPELINE_PRESETS:
        ckpt_name = str(ckpt_name or "").strip()
        if not native_model_is_compatible(ckpt_name, preset):
            return False
        if (ckpt_name == getattr(shared.opts, f"forge_checkpoint_{preset}", "")
                and ckpt_name == getattr(shared.opts, f"{preset}_model_path", "")):
            return False

        shared.opts.set(f"forge_checkpoint_{preset}", ckpt_name)
        shared.opts.set(f"{preset}_model_path", ckpt_name)
        if save:
            shared.opts.save(shared.config_filename)
        return True

    ckpt_name = str(ckpt_name or "").strip()
    if ckpt_name.lower() in {"none", "null"}:
        ckpt_name = ""
    if not ckpt_name:
        shared_items.refresh_checkpoints()
        choices = shared_items.list_checkpoint_tiles(shared.opts.sd_checkpoint_dropdown_use_short)
        ckpt_name = checkpoint_value_for_preset(preset, choices) or ""
    if not ckpt_name:
        logger.error("No checkpoint is available for preset %s", preset)
        return False

    new_ckpt_info = sd_models.get_closet_checkpoint_match(ckpt_name)
    current_ckpt_info = sd_models.get_closet_checkpoint_match(getattr(shared.opts, "sd_model_checkpoint", ""))
    selection_changed = preset is not None and save_preset_model_setting("checkpoint", ckpt_name)
    if new_ckpt_info == current_ckpt_info:
        if save and selection_changed:
            shared.opts.save(shared.config_filename)
        return selection_changed

    shared.opts.set("sd_model_checkpoint", ckpt_name)

    if save:
        shared.opts.save(shared.config_filename)
    refresh_model_loading_parameters(refresh=refresh)
    return True


def modules_change(module_values: list, preset: str, save=True, refresh=True) -> bool:
    """Save module selections and return whether they changed."""
    if has_native_decoder(preset):
        profile, decoder, get_choices, _ = native_decoder_controls(preset)
        value = module_values[0] if isinstance(module_values, list) and module_values else module_values
        value = value if value in get_choices() else ""
        decoder._save_option(profile.decoder_option, value)
        return True

    if preset in NATIVE_PIPELINE_PRESETS:
        return False

    modules = []
    if isinstance(module_values, str):
        module_values = [module_values]
    for v in module_values or []:
        module_name = os.path.basename(v)  # If the input is a filepath, extract the filename
        if module_name in module_list:
            modules.append(module_list[module_name])
    modules.sort()

    # skip further processing if value unchanged
    selection_changed = preset is not None and save_preset_model_setting("modules", modules)
    if modules == getattr(shared.opts, "forge_additional_modules", []):
        if save and selection_changed:
            shared.opts.save(shared.config_filename)
        return selection_changed

    shared.opts.set("forge_additional_modules", modules)

    if save:
        shared.opts.save(shared.config_filename)
    refresh_model_loading_parameters(refresh=refresh)
    return True


def dtype_change(dtype: str, preset: str, save=True, refresh=True) -> bool:
    if preset in NATIVE_PIPELINE_PRESETS:
        return False

    shared.opts.set("forge_unet_storage_dtype", dtype)
    if preset is not None:
        save_preset_model_setting("dtype", dtype)

    if save:
        shared.opts.save(shared.config_filename)
    refresh_model_loading_parameters(refresh=refresh)
    return True


def restore_standard_preset(preset: str, *, save=True):
    """Restore saved normal-model state instead of stale native-page inputs."""
    shared_items.refresh_checkpoints()
    choices = checkpoint_choices(
        preset,
        shared_items.list_checkpoint_tiles(shared.opts.sd_checkpoint_dropdown_use_short),
    )
    checkpoint = str(preset_model_setting(preset, "checkpoint", "forge_checkpoint", "") or "").strip()
    if checkpoint not in choices:
        checkpoint = str(getattr(shared.opts, "sd_model_checkpoint", "") or "").strip()
    if checkpoint not in choices:
        checkpoint = choices[0] if choices else ""

    modules = preset_model_setting(preset, "modules", "forge_additional_modules", [])
    modules = list(modules) if isinstance(modules, (list, tuple)) else []
    modules = [module_list[os.path.basename(module)] for module in modules if os.path.basename(module) in module_list]
    dtype = preset_model_setting(preset, "dtype", "forge_unet_storage_dtype", "Automatic")

    shared.opts.set("forge_additional_modules", modules)
    save_preset_model_setting("modules", modules)
    shared.opts.set("forge_unet_storage_dtype", dtype)
    save_preset_model_setting("dtype", dtype)
    if checkpoint:
        shared.opts.set("sd_model_checkpoint", checkpoint)
        save_preset_model_setting("checkpoint", checkpoint)
    if save:
        shared.opts.save(shared.config_filename)
    refresh_model_loading_parameters(refresh=bool(checkpoint))


def get_a1111_ui_component(tab: str, label: str) -> gr.components.Component:
    fields = infotext_utils.paste_fields[tab]["fields"]
    for f in fields:
        if f.label == label or f.api == label:
            return f.component


def preset_value_delta(updates, current_values):
    """Suppress equal scalar value-only updates; keep schema changes explicit."""
    for index, current in current_values.items():
        update = updates[index]
        if (type(update) is dict and update.get("__type__") == "update"
                and set(update) == {"__type__", "value"} and update["value"] == current
                and type(current) is type(update["value"])
                and type(current) in (str, int, float, bool)):
            updates[index] = gr.skip()
    return updates


def forge_main_entry():
    ui_txt2img_steps = get_a1111_ui_component("txt2img", "Steps")
    ui_txt2img_hr_steps = get_a1111_ui_component("txt2img", "Hires steps")
    ui_img2img_steps = get_a1111_ui_component("img2img", "Steps")
    ui_txt2img_enable_hr = get_a1111_ui_component("txt2img", "enable_hr")
    ui_txt2img_negative_prompt = get_a1111_ui_component("txt2img", "negative_prompt")
    ui_txt2img_hr_negative_prompt = get_a1111_ui_component("txt2img", "Hires negative prompt")
    ui_img2img_negative_prompt = get_a1111_ui_component("img2img", "Negative prompt")
    ui_img2img_denoising_strength = get_a1111_ui_component("img2img", "Denoising strength")
    ui_img2img_image_cfg = get_a1111_ui_component("img2img", "Image CFG scale")

    ui_txt2img_sampler = get_a1111_ui_component("txt2img", "sampler_name")
    ui_img2img_sampler = get_a1111_ui_component("img2img", "sampler_name")
    ui_txt2img_scheduler = get_a1111_ui_component("txt2img", "scheduler")
    ui_img2img_scheduler = get_a1111_ui_component("img2img", "scheduler")

    ui_txt2img_width = get_a1111_ui_component("txt2img", "Size-1")
    ui_img2img_width = get_a1111_ui_component("img2img", "Size-1")
    ui_txt2img_height = get_a1111_ui_component("txt2img", "Size-2")
    ui_img2img_height = get_a1111_ui_component("img2img", "Size-2")

    ui_txt2img_cfg = get_a1111_ui_component("txt2img", "CFG scale")
    ui_txt2img_hr_cfg = get_a1111_ui_component("txt2img", "Hires CFG Scale")
    ui_img2img_cfg = get_a1111_ui_component("img2img", "CFG scale")

    ui_txt2img_distilled_cfg = get_a1111_ui_component("txt2img", "Distilled CFG Scale")
    ui_txt2img_hr_distilled_cfg = get_a1111_ui_component("txt2img", "Hires Distilled CFG Scale")
    ui_img2img_distilled_cfg = get_a1111_ui_component("img2img", "Distilled CFG Scale")

    ui_txt2img_batch_size = get_a1111_ui_component("txt2img", "Batch size")
    ui_img2img_batch_size = get_a1111_ui_component("img2img", "Batch size")
    ui_txt2img_batch_count = get_a1111_ui_component("txt2img", "Batch count")
    ui_img2img_batch_count = get_a1111_ui_component("img2img", "Batch count")

    for batch_count in (ui_txt2img_batch_count, ui_img2img_batch_count):
        if batch_count is not None:
            batch_count.minimum = 0
            batch_count.maximum = 128
            batch_count.step = 1
            batch_count.info = "0 = infinite"

    hires_preset_fields = {
        "sampler": get_a1111_ui_component("txt2img", "hr_sampler_name"),
        "scheduler": get_a1111_ui_component("txt2img", "hr_scheduler"),
        "width": get_a1111_ui_component("txt2img", "hr_resize_x"),
        "height": get_a1111_ui_component("txt2img", "hr_resize_y"),
    }
    preset_arch_marker = gr.HTML("", elem_id="forge_preset_architecture", elem_classes=["forge-workspace-hidden"])
    from modules.interface import ui_generation_workflow, ui_video
    output_targets = [
        ui_checkpoint,
        ui_vae,
        ui_forge_unet_dtype,
        ui_forge_vram_mode,
        ui_txt2img_steps,
        ui_txt2img_hr_steps,
        ui_img2img_steps,
        ui_txt2img_enable_hr,
        ui_txt2img_negative_prompt,
        ui_txt2img_hr_negative_prompt,
        ui_img2img_negative_prompt,
        ui_img2img_denoising_strength,
        ui_img2img_image_cfg,
        ui_txt2img_sampler,
        ui_img2img_sampler,
        ui_txt2img_scheduler,
        ui_img2img_scheduler,
        ui_txt2img_width,
        ui_img2img_width,
        ui_txt2img_height,
        ui_img2img_height,
        ui_txt2img_cfg,
        ui_txt2img_hr_cfg,
        ui_img2img_cfg,
        ui_txt2img_distilled_cfg,
        ui_txt2img_hr_distilled_cfg,
        ui_img2img_distilled_cfg,
        ui_txt2img_batch_size,
        ui_img2img_batch_size,
        ui_txt2img_batch_count,
        ui_img2img_batch_count,
        *[component for component in hires_preset_fields.values() if component is not None],
        *ui_generation_workflow.preset_components(),
        *ui_video.preset_components(),
        preset_arch_marker,
    ]

    from modules.call_queue import wrap_queued_call

    def preset_updates(preset, checkpoint=None, **kwargs):
        updates = on_preset_change(preset, checkpoint, **kwargs)
        hires = _presets[selected_preset_name()].hr
        for field, component in hires_preset_fields.items():
            if component is not None:
                value = getattr(hires, field)
                updates.append(gr.update(value=value) if checkpoint is None and value else gr.skip())
        defaults = _presets[selected_preset_name()]
        cadence = defaults.fps or _default_presets[preset].fps or 0
        selected = checkpoint or checkpoint_value_for_preset(
            preset, checkpoint_choices(preset, shared_items.list_checkpoint_tiles(shared.opts.sd_checkpoint_dropdown_use_short)))
        legacy_video = legacy_video_controls(preset, shared.opts)
        updates.extend(ui_generation_workflow.preset_updates(
            preset, cadence, get_capabilities(preset, selected), preset_name=selected_preset_name(),
            legacy_video=legacy_video))
        updates.extend(ui_video.preset_updates(
            preset, selected_preset_name(), selected, defaults, preserve_values=checkpoint is not None))
        updates.append(f'<span data-forge-architecture="{html.escape(preset, quote=True)}" '
                       f'data-forge-legacy-video="{int(legacy_video)}"></span>')
        return updates

    # Only compare scalar controls whose updates need no schema changes.
    # Values come from this browser, not from a shared server-side UI cache.
    delta_components = [ui_txt2img_steps, *hires_preset_fields.values()]
    delta_indices = [index for index, component in enumerate(output_targets)
                     if component is not None and any(component is field for field in delta_components)]

    # Commit preset and model state together, under the generation queue lock.
    def apply_preset(name, *current_values):
        if name not in _presets:
            return [gr.skip() for _ in output_targets]
        preset = preset_architecture(name)
        if name != selected_preset_name():
            shared.opts.set("forge_preset_name", name)
            shared.opts.set("forge_preset", preset)
            if _load_presets is _NATIVE_LOAD_PRESETS and restore_standard_preset is _NATIVE_RESTORE_PRESET:
                try:
                    _load_presets(None, None, None, preset, save=False)
                finally:
                    shared.opts.save(shared.config_filename)
            else:
                shared.opts.save(shared.config_filename)
                _load_presets(None, None, None, preset)
        return preset_value_delta(preset_updates(preset), dict(zip(delta_indices, current_values)))

    def checkpoint_update(preset, checkpoint, t2i_cfg, hr_cfg, i2i_cfg):
        if preset != selected_preset_name():
            return [gr.skip() for _ in output_targets]
        return preset_updates(preset_architecture(preset), checkpoint, current_cfg=(t2i_cfg, hr_cfg, i2i_cfg))

    # Only user input may commit a preset or reset generation fields.
    # A freshly connected browser must not enqueue a model change or wait
    # for an hours-long generation before its workspace can hydrate.
    ui_forge_preset.input(wrap_queued_call(apply_preset), inputs=[ui_forge_preset, *[output_targets[index] for index in delta_indices]], outputs=output_targets, queue=False, show_progress=False).then(js="clickLoraRefresh", fn=None, queue=False, show_progress=False)
    ui_checkpoint.input(wrap_queued_call(checkpoint_update),
                        inputs = [ui_forge_preset, ui_checkpoint, ui_txt2img_cfg, ui_txt2img_hr_cfg, ui_img2img_cfg],
                        outputs = output_targets, queue=False, show_progress=False)
    preset_hydrated = gr.HTML("", elem_id="forge_preset_hydrated", elem_classes=["forge-workspace-hidden"])
    preset_initialize = gr.Button("Initialize preset", elem_id="forge_preset_initialize",
                                  elem_classes = ["forge-workspace-hidden"])

    def hydrate_preset(browser_preset):
        # Use the existing model list and initialize only this browser's
        # component schema; explicit Refresh remains responsible for rescans.
        try:
            # Model choices were populated when the UI was constructed.
            # Avoid repeating a potentially slow disk scan for every browser
            # reconnect. The explicit model refresh control still rescans.
            preset = shared.opts.forge_preset
            if preset not in PresetArch.choices() or preset in shared.cmd_opts.disable_preset:
                raise ValueError("Saved UI preset is invalid or disabled")
            # A redundant Dropdown output can reset its open/filter state
            # during hydration. Only synchronize when the server's preset
            # actually differs from the browser's component value.
            name = selected_preset_name()
            preset_value = gr.skip() if browser_preset == name else name
            return [preset_value, *preset_updates(preset, apply_global=False), "<span data-forge-preset-ready='1'></span>"]
        except Exception:
            logger.exception("Forge preset initialization failed")
            # Keep the ready marker absent. The browser must not restore
            # generation drafts against an uninitialized component schema.
            return [gr.skip(), *[gr.skip() for _ in output_targets], "<span data-forge-preset-error='1'></span>"]

    # Let Gradio run first-session hydration after its client is mounted. Keep
    # the explicit event for an in-document remount after the initial load.
    preset_initialize.click(hydrate_preset, inputs=[ui_forge_preset], outputs=[ui_forge_preset, *output_targets, preset_hydrated],
                            queue = False, show_progress=False, api_name="forge_initialize_preset", trigger_mode="once")
    Context.root_block.load(hydrate_preset, inputs=[ui_forge_preset], outputs=[ui_forge_preset, *output_targets, preset_hydrated],
                            queue = False, show_progress=False, api_name=False)

    for tab_id in PRESET_TAB_IDS:
        tab = native_tabs.get(tab_id)
        if tab is None:
            continue
        ui_forge_preset.change(
            fn = lambda preset, tab_id=tab_id: gr.update(visible=preset_tab_visible(tab_id, preset_architecture(preset))),
            inputs = [ui_forge_preset],
            outputs = [tab],
            queue = False,
            show_progress = False,
        )

    from importlib import import_module
    for profile in NATIVE_PIPELINES.values():
        module = import_module(profile.module)
        components = (ui_forge_preset, ui_checkpoint, ui_vae) if profile.decoder_option else (ui_forge_preset, ui_checkpoint)
        module.bind_preset(*components)

    if getattr(shared.opts, "forge_preset", "sd") not in NATIVE_PIPELINE_PRESETS:
        refresh_model_loading_parameters()


def _load_presets(ui_checkpoint: str, ui_vae: list[str], ui_forge_unet_dtype: str, ui_forge_preset: str, *, save=True):
    from importlib import import_module
    for profile in NATIVE_PIPELINES.values():
        import_module(profile.module).unload()

    ui_forge_preset = preset_architecture(ui_forge_preset)
    if ui_forge_preset in NATIVE_PIPELINE_PRESETS:
        try:
            from modules import sd_models

            sd_models.unload_model_weights()
        except Exception:
            logger.debug("No Forge image model needed unloading before native pipeline", exc_info=True)
        native_checkpoint = native_model_value(ui_forge_preset)
        if native_checkpoint:
            checkpoint_change(native_checkpoint, ui_forge_preset, save=save, refresh=False)
        return

    if save:
        restore_standard_preset(ui_forge_preset)
    else:
        restore_standard_preset(ui_forge_preset, save=False)


_NATIVE_LOAD_PRESETS = _load_presets
_NATIVE_RESTORE_PRESET = restore_standard_preset


def on_preset_change(preset: str, checkpoint_override: str | None = None, *, apply_global=True, current_cfg=None):
    assert preset is not None
    if apply_global:
        preset_changed = shared.opts.set("forge_preset", preset)
        if preset_changed:
            shared.opts.save(shared.config_filename)

    checkpoint_list = checkpoint_choices(preset, shared_items.list_checkpoint_tiles(shared.opts.sd_checkpoint_dropdown_use_short))
    checkpoint = checkpoint_override or checkpoint_value_for_preset(preset, checkpoint_list)
    capabilities = get_capabilities(preset, checkpoint)
    defaults = _presets[selected_preset_name()]
    distilled = use_distill(preset)
    d_args = {
        "visible": defaults.distill and capabilities["distilled_guidance"] if distilled else defaults.shift,
        "label": "Distilled CFG Scale" if distilled else "Shift",
    }
    cfg2 = "dcfg" if distilled else "shift"

    legacy_video = legacy_video_controls(preset, shared.opts)
    dedicated_video = video_geometry(preset) is not None and not legacy_video
    geometry = frame_range(preset, defaults.fps or _default_presets[preset].fps or 0) if legacy_video else None
    batch_args_t2i = batch_slider_args(geometry, defaults.t2i.batch_size)
    batch_args_i2i = batch_slider_args(geometry, defaults.i2i.batch_size)
    if dedicated_video:
        for frame_args in (batch_args_t2i, batch_args_i2i):
            frame_args["value"] = 1
    elif (video := video_profile(preset)) is not None and not video.native_image_tabs and geometry:
        for frame_args in (batch_args_t2i, batch_args_i2i):
            # Bring legacy persisted frame values onto the supported UI lattice.
            value = int(frame_args["value"] or video.default_frames)
            aligned = video.minimum + video.step * ((value - video.minimum) // video.step)
            frame_args["value"] = min(frame_args["maximum"], max(video.minimum, aligned))

    native_pipeline = preset in NATIVE_PIPELINE_PRESETS
    t2i_cfg = defaults.t2i.cfg
    i2i_cfg = defaults.i2i.cfg
    hr_cfg = defaults.hr.cfg
    # A checkpoint switch within the same preset changes capability/visibility
    # rules, not the user's parameter values. A real preset change still
    # applies its configured defaults.
    preserve_values = checkpoint_override is not None
    if preserve_values and current_cfg is not None:
        def valid_cfg(value, default):
            try:
                value = float(value)
                return value if math.isfinite(value) else default
            except (TypeError, ValueError, OverflowError):
                return default
        t2i_cfg, hr_cfg, i2i_cfg = (
            valid_cfg(value, default) for value, default in zip(current_cfg, (t2i_cfg, hr_cfg, i2i_cfg))
        )

    def parameter_update(*, force_value=False, **kwargs):
        if preserve_values and not force_value:
            kwargs.pop("value", None)
        return gr.update(**kwargs) if kwargs else gr.skip()

    def cfg_enabled(value):
        try:
            return float(value) > 1.0
        except (TypeError, ValueError):
            return False

    t2i_cfg = float(t2i_cfg) if capabilities["cfg"] else 1.0
    i2i_cfg = float(i2i_cfg) if capabilities["cfg"] else 1.0
    hr_cfg = float(hr_cfg) if capabilities["cfg"] else 1.0
    t2i_batch_size_visible = capabilities["txt2img_batch_size"] and not dedicated_video
    i2i_batch_size_visible = capabilities["img2img_batch_size"] and not dedicated_video
    t2i_batch_size_args = {**batch_args_t2i, "visible": t2i_batch_size_visible, "interactive": t2i_batch_size_visible}
    i2i_batch_size_args = {**batch_args_i2i, "visible": i2i_batch_size_visible, "interactive": i2i_batch_size_visible}
    batch_count_args = {
        "minimum": 0,
        "maximum": 128,
        "step": 1,
        "label": "Batch Count",
        "info": "0 = infinite",
    }
    t2i_batch_count_args = {**batch_count_args, "visible": capabilities["txt2img_batch_count"], "interactive": capabilities["txt2img_batch_count"]}
    i2i_batch_count_args = {**batch_count_args, "visible": capabilities["img2img_batch_count"], "interactive": capabilities["img2img_batch_count"]}
    if not capabilities["txt2img_batch_size"]:
        t2i_batch_size_args["value"] = 1
    if not capabilities["img2img_batch_size"]:
        i2i_batch_size_args["value"] = 1
    if not capabilities["txt2img_batch_count"]:
        t2i_batch_count_args["value"] = 1
    if not capabilities["img2img_batch_count"]:
        i2i_batch_count_args["value"] = 1

    return [
        # ui_checkpoint, ui_vae, ui_forge_unet_dtype, ui_forge_vram_mode
        gr.skip() if checkpoint_override is not None else gr.update(
            value = checkpoint_value_for_preset(preset, checkpoint_list),
            choices = checkpoint_list,
            label = checkpoint_label(preset),
            interactive = bool(checkpoint_list),
        ),
        module_dropdown_update(preset),
        gr.update(value=preset_model_setting(preset, "dtype", "forge_unet_storage_dtype", "Automatic"), visible=not native_pipeline, interactive=not native_pipeline),
        vram_mode_update(apply_global=apply_global),
        # ui_txt2img_steps, ui_txt2img_hr_steps, ui_img2img_steps
        parameter_update(value=v) if (v := defaults.t2i.step) > 0 else gr.skip(),
        parameter_update(value=v, visible=not native_pipeline, interactive=not native_pipeline) if (v := defaults.hr.step) > 0 else gr.skip(),
        parameter_update(value=v, visible=capabilities["img2img"], interactive=capabilities["img2img"]) if (v := defaults.i2i.step) > 0 else gr.skip(),
        gr.update(visible=capabilities["hires"] and capabilities["txt2img"], interactive=capabilities["hires"] and capabilities["txt2img"]),
        gr.update(visible=capabilities["txt2img"], interactive=capabilities["negative_prompt"] and cfg_enabled(t2i_cfg)),
        gr.update(visible=capabilities["hires"] and capabilities["negative_prompt"], interactive=capabilities["negative_prompt"] and cfg_enabled(hr_cfg)),
        gr.update(visible=capabilities["img2img"], interactive=capabilities["negative_prompt"] and cfg_enabled(i2i_cfg)),
        gr.update(visible=capabilities["img2img"] and capabilities["img2img_denoising"], interactive=capabilities["img2img"] and capabilities["img2img_denoising"]),
        gr.update(visible=False),
        # ui_txt2img_sampler, ui_img2img_sampler, ui_txt2img_scheduler, ui_img2img_scheduler
        parameter_update(value=defaults.t2i.sampler, visible=capabilities["txt2img"] and capabilities["standard_sampling"], interactive=capabilities["txt2img"] and capabilities["standard_sampling"]),
        parameter_update(value=defaults.i2i.sampler, visible=capabilities["img2img"] and not native_pipeline, interactive=capabilities["img2img"] and not native_pipeline),
        parameter_update(value=defaults.t2i.scheduler, visible=capabilities["txt2img"] and capabilities["standard_sampling"], interactive=capabilities["txt2img"] and capabilities["standard_sampling"]),
        parameter_update(value=defaults.i2i.scheduler, visible=capabilities["img2img"] and not native_pipeline, interactive=capabilities["img2img"] and not native_pipeline),
        # ui_txt2img_width, ui_img2img_width, ui_txt2img_height, ui_img2img_height
        parameter_update(value=v, visible=capabilities["txt2img"], interactive=capabilities["txt2img"]) if (v := defaults.t2i.width) > 0 else gr.skip(),
        parameter_update(value=v, visible=capabilities["img2img"], interactive=capabilities["img2img"]) if (v := defaults.i2i.width) > 0 else gr.skip(),
        parameter_update(value=v, visible=capabilities["txt2img"], interactive=capabilities["txt2img"]) if (v := defaults.t2i.height) > 0 else gr.skip(),
        parameter_update(value=v, visible=capabilities["img2img"], interactive=capabilities["img2img"]) if (v := defaults.i2i.height) > 0 else gr.skip(),
        # ui_txt2img_cfg, ui_txt2img_hr_cfg, ui_img2img_cfg
        parameter_update(force_value=not capabilities["cfg"], value=t2i_cfg, visible=capabilities["txt2img"], interactive=capabilities["cfg"]),
        parameter_update(force_value=not capabilities["cfg"], value=hr_cfg, visible=capabilities["hires"] and capabilities["txt2img"], interactive=capabilities["cfg"]),
        parameter_update(force_value=not capabilities["cfg"], value=i2i_cfg, visible=capabilities["img2img"], interactive=capabilities["cfg"]),
        # ui_txt2img_distilled_cfg, ui_img2img_distilled_cfg, ui_txt2img_hr_distilled_cfg
        parameter_update(value=getattr(defaults.t2i, cfg2), **d_args),
        parameter_update(value=getattr(defaults.hr, cfg2), **d_args),
        parameter_update(value=getattr(defaults.i2i, cfg2), **d_args),
        # ui_txt2img_batch_size, ui_img2img_batch_size
        parameter_update(force_value=not t2i_batch_size_visible, **t2i_batch_size_args),
        parameter_update(force_value=not i2i_batch_size_visible, **i2i_batch_size_args),
        parameter_update(force_value=not capabilities["txt2img_batch_count"], **t2i_batch_count_args),
        parameter_update(force_value=not capabilities["img2img_batch_count"], **i2i_batch_count_args),
    ]


# region Callback


_CALLBACK_SET = False

_refresh_callbacks: list[tuple[Callable, list[gr.components.Component], list[gr.components.Component]]] = []


def capture_callbacks():
    global _CALLBACK_SET
    _CALLBACK_SET = False
    _refresh_callbacks.clear()
    reset_registration()


def on_refresh_checkpoint(callback: Callable, inputs: list[gr.components.Component] = None, outputs: list[gr.components.Component] = None):
    """register a function to be called after the refresh button for Checkpoint / VAE / Text Encoder is clicked"""
    if _CALLBACK_SET:
        raise RuntimeError("Cannot register callback after forge_main_entry")
    _refresh_callbacks.append((callback, inputs, outputs))


def _refreshed_callback():
    global _CALLBACK_SET

    event = _event_refresh

    for callback, inputs, outputs in _refresh_callbacks:
        event = event.then(fn=callback, inputs=inputs, outputs=outputs, queue=False, show_progress=False)

    _CALLBACK_SET = True
