"""Dedicated video requests use the existing native processing owners.

This is not a second sampler. Wan first-frame requests follow img2img,
last-frame-only requests follow txt2img, and the normal Wan engine creates
the reference latent. LTX continues to use its native Diffusers pipeline.
"""
from contextlib import closing
from dataclasses import dataclass
from weakref import ref

from modules.generation.video_workflow import (
    IMAGE_TO_VIDEO, select_video_inputs, validate_video_frames, video_fps,
)


@dataclass(frozen=True)
class WanVideoRequest:
    mode: str
    last: object
    fps: int
    save_frames: bool
    container: str
    crf: int
    preset: str
    profile: str
    frame_sink: object = None
    architecture: str = "wan"


def validate_video_model(p):
    request = p._forge_video_request
    model = p.sd_model
    architecture = getattr(request, "architecture", "wan")
    if getattr(model, "video_architecture", None) != architecture or not model.video_sampling:
        raise ValueError("The loaded checkpoint does not support this video request.")
    model.validate_video_request(request.mode)
    validate_video_frames(architecture, p.batch_size)
    return model


def prepare_video_conditioning(p):
    # Route the model-specific input adapter only after checking the engine.
    model = validate_video_model(p)
    prepare = _VIDEO_CONDITIONING.get(model.video_architecture)
    if prepare is None:
        raise ValueError("No native video conditioning adapter is registered.")
    return prepare(p)


def validate_wan_model(p):
    """Compatibility entry point for the native Wan request."""
    if getattr(p._forge_video_request, "architecture", "wan") != "wan":
        raise ValueError("Expected a Wan video request.")
    return validate_video_model(p)


def clear_video_conditioning(architecture, model=None):
    """Release request-local references even after an expert reload."""
    from modules import sd_models
    current = sd_models.model_data.sd_model
    for engine in (model, current):
        if getattr(engine, "video_architecture", None) == architecture:
            engine.clear_video_conditioning()


def clear_wan_conditioning(model=None):
    """Compatibility entry point for the Wan endpoint owner."""
    from backend.args import dynamic_args
    clear_video_conditioning("wan", model)
    dynamic_args.concat_latent = None


def prepare_wan_conditioning(p):
    """Called after model selection and resolution normalization, before init."""
    from modules import images, shared
    import numpy as np
    import torch

    model = validate_wan_model(p)
    # A strong reference to the high-noise engine would pin it across a
    # normal refiner reload. Retain only a weak reference for final cleanup.
    p._forge_video_engine = ref(model)
    from backend.args import dynamic_args
    had_reference = model.start_image is not None or model.end_image is not None or dynamic_args.concat_latent is not None
    clear_wan_conditioning(model)
    if had_reference or p._forge_video_request.mode == IMAGE_TO_VIDEO:
        p.clear_prompt_cache()
    request = p._forge_video_request
    p.extra_generation_params["Video mode"] = request.mode
    p.extra_generation_params["Video FPS"] = request.fps
    p.extra_generation_params["Video frames"] = p.batch_size
    if request.last is None:
        if request.mode == IMAGE_TO_VIDEO:
            p.extra_generation_params["Video endpoints"] = "First"
        return
    has_first = bool(getattr(p, "init_images", None))
    last = images.fix_image(request.last)
    if not has_first:
        # Exactly the legacy ImageStitch last-only sizing path.
        last = images.resize_image(1, last, p.width, p.height)
    last = images.flatten(last, shared.opts.img2img_background_color)
    tensor = torch.from_numpy(np.moveaxis(np.asarray(last, dtype=np.float32) / 255.0, 2, 0)).unsqueeze(0)
    # With a first image, img2img init will combine both endpoints. With
    # only the last image, build the latent immediately for txt2img.
    model.set_end_image(tensor, 1 if has_first else p.batch_size)
    p.extra_generation_params["Video endpoints"] = "First and last" if has_first else "Last"


_VIDEO_CONDITIONING = {"wan": prepare_wan_conditioning}


REFINER_NOT_APPLIED = "Requested Wan refiner did not run; check the switch unit and threshold."


class RefinerNotApplied(RuntimeError):
    pass


def _configure_refiner(p, refiner, switch_at, refiner_cfg, switch_unit=None):
    """Use the ordinary full-checkpoint refiner, not in-place state swapping."""
    from modules import sd_models, sd_samplers_common
    if sd_samplers_common.ORIGINAL_CHECKPOINT is not None:
        raise RuntimeError("An earlier in-place refiner swap is still active. Reload the model before generating.")
    if not refiner or refiner == "None":
        return
    if switch_at <= 0 or sd_models.get_closet_checkpoint_match(refiner) is None:
        raise ValueError("Choose an available refiner and a positive switch value.")
    if switch_unit not in (None, "steps", "sigma"):
        raise ValueError("Refiner switch unit must be steps or sigma.")
    p._forge_refiner_switch_unit = switch_unit
    p._forge_refiner_required = switch_unit is not None
    p._forge_refiner_evaluations = 0
    p.refiner_checkpoint = refiner
    p.refiner_switch_at = switch_at
    p.refiner_cfg = None if refiner_cfg < 1 else refiner_cfg


def generate_wan(*, mode, first, last, prompt, negative_prompt, width, height,
                 frames, fps, steps, cfg, shift, seed, sampler, scheduler,
                 denoising, refiner, switch_at, refiner_cfg, save_frames,
                 container, crf, preset, profile, _frame_sink=None, switch_unit=None):
    from modules import images, processing, shared, sd_samplers, sd_schedulers
    from modules_forge.native.native_validation import finite_number
    from modules_forge.native.native_requests import positive_integer

    if shared.opts.forge_preset != "wan":
        raise ValueError("Select the Wan preset before generating.")
    first, last = select_video_inputs("wan", mode, first, last)
    frames = validate_video_frames("wan", frames)
    fps = video_fps("wan", fps)
    width, height = positive_integer(width, "Width"), positive_integer(height, "Height")
    if min(width, height) < 64 or width % 16 or height % 16:
        raise ValueError("Wan dimensions must be at least 64 and divisible by 16.")
    steps = positive_integer(steps, "Steps")
    cfg = finite_number(cfg, "CFG", 0)
    shift = finite_number(shift, "Shift", 0)
    denoising = finite_number(denoising, "Denoising strength", 0, 1)
    switch_at = finite_number(switch_at, "Refiner switch", 0, 1)
    refiner_cfg = finite_number(refiner_cfg, "Refiner CFG", 0, 24)
    if sampler not in [item.name for item in sd_samplers.visible_samplers()]:
        raise ValueError("Choose an available sampler.")
    if scheduler not in [item.label for item in sd_schedulers.schedulers]:
        raise ValueError("Choose an available scheduler.")
    if container not in ("mp4", "mkv") or profile not in ("baseline", "main", "high"):
        raise ValueError("Invalid video format or profile.")
    if preset not in ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"):
        raise ValueError("Invalid encoding preset.")
    crf = int(finite_number(crf, "CRF", 0, 51))
    if first is not None:
        first = images.fix_image(first)
    opts = shared.opts
    settings = dict(
        prompt=prompt, negative_prompt=negative_prompt, seed=seed, n_iter=1,
        batch_size=frames, width=width, height=height, steps=steps,
        cfg_scale=cfg, distilled_cfg_scale=shift, sampler_name=sampler, scheduler=scheduler,
        outpath_samples=opts.outdir_samples or (opts.outdir_img2img_samples if first is not None else opts.outdir_txt2img_samples),
        outpath_grids=opts.outdir_grids or opts.outdir_txt2img_grids,
        do_not_save_grid=True, restore_faces=False, tiling=False,
    )
    p = (processing.StableDiffusionProcessingImg2Img(init_images=[first], resize_mode=1,
                                                    denoising_strength=denoising, **settings)
         if first is not None else processing.StableDiffusionProcessingTxt2Img(**settings))
    if _frame_sink is not None and save_frames:
        raise ValueError("Progressive capture cannot also save individual section frames")
    p._forge_video_request = WanVideoRequest(mode, last, fps, bool(save_frames), container, crf, preset, profile, _frame_sink)
    try:
        with closing(p):
            _configure_refiner(p, refiner, switch_at, refiner_cfg, switch_unit)
            try:
                result = processing.process_images(p)
            except RefinerNotApplied:
                return None, REFINER_NOT_APPLIED
            if not result.video_path:
                return None, "No completed video. Generation was interrupted or produced no clip."
            return result.video_path, result.info
    finally:
        # No reference survives failure, interruption, or a refiner switch.
        # The original engine's ownership is recorded by prepare_wan_conditioning.
        engine_ref = getattr(p, "_forge_video_engine", None)
        clear_wan_conditioning(engine_ref() if engine_ref is not None else None)
        shared.total_tqdm.clear()
