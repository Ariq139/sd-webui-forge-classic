from __future__ import annotations

import hashlib
import itertools
import json
import logging
import math
import os
import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from backend.diffusion_engine.base import ForgeDiffusionEngine

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from skimage.exposure import match_histograms

import modules.face_restoration
import modules.paths as paths
import modules.sd_models as sd_models
import modules.sd_vae as sd_vae
import modules.shared as shared
from backend import args, memory_management
from backend.logging import setup_logger
from backend.performance import record_region
from backend.performance.preparation_timing import phase, preparation_request
from backend.memory.recovery.cuda_oom_recovery import recover_failed_generation
from backend.vae.image_postprocessing import can_decode_direct_pixels, chw_to_uint8
from backend.modules.k_prediction import rescale_zero_terminal_snr_sigmas
from backend.utils import hash_tensor
from modules.generation.conditioning.latent_retention import retain_latents, scripts_require_latents
from modules import forge_prompt_metadata, lora_schedule
from modules.generation.batch.grid_policy import DEFAULT_THRESHOLD, requested_images, completed_images, skip_automatic_grid
from modules import infinite_generation as inf
from modules import batch_planning, grouped_inputs, conditioning_batch, devices, errors, extra_networks, images, infotext_utils, masking, profiling, prompt_parser, rng, scripts, script_callbacks, sd_samplers, sd_samplers_common, sd_unet, sd_vae_approx
from modules.sd_models import apply_token_merging, forge_model_reload
from modules.sd_samplers_common import approximation_indexes, decode_first_stage, images_tensor_to_samples
from modules.shared import cmd_opts, opts, state
from modules.sysinfo import set_config
from modules.ui import sRound
from modules_forge import main_entry
from modules_forge.presets import get_capabilities
from modules_forge.utils import apply_circular_forge

logger = logging.getLogger("processing")
setup_logger(logger)

opt_C = 4
opt_f = 8


def setup_color_correction(image: Image.Image) -> np.ndarray:
    correction_target = cv2.cvtColor(np.asarray(image.copy(), dtype=np.uint8), cv2.COLOR_RGB2LAB)
    return correction_target


def apply_color_correction(correction_target: np.ndarray, original_image: Image.Image):
    image = cv2.cvtColor(
        match_histograms(
            cv2.cvtColor(np.asarray(original_image, dtype=np.uint8), cv2.COLOR_RGB2LAB),
            correction_target,
            channel_axis=2,
        ),
        cv2.COLOR_Lab2RGB,
    )

    return Image.fromarray(image.astype("uint8")).convert("RGB")


def uncrop(image, dest_size, paste_loc):
    x, y, w, h = paste_loc
    base_image = Image.new("RGBA", dest_size)
    image = images.resize_image(1, image, w, h)
    base_image.paste(image, (x, y))
    image = base_image

    return image


def apply_overlay(image: Image.Image, paste_loc: tuple[int], overlay: Image.Image | tuple):
    if overlay is None:
        return image, image.copy()

    high_prec: bool = opts.img2img_inpaint_precise_mask and isinstance(overlay, tuple)  # Extensions may override Overlay

    if high_prec:
        mask: np.ndarray = overlay[1]
        overlay: Image.Image = overlay[0]

    if paste_loc is not None:
        image = uncrop(image, (overlay.width, overlay.height), paste_loc)

    original_denoised_image = image.copy()

    if high_prec:
        mask = np.expand_dims(mask, axis=-1)
        overlay_rgb = np.array(overlay, dtype=np.float32) / 255.0
        image_np = np.array(image, dtype=np.float32) / 255.0
        image_rgb = image_np[:, :, :3]

        try:
            final = image_rgb * mask + overlay_rgb * (1.0 - mask)
        except ValueError:
            # shape mismatch on Interrupt
            return image, original_denoised_image

        _image = np.clip((final * 255.0).round(), 0, 255).astype(np.uint8)
        image = Image.fromarray(_image)
        return image, original_denoised_image

    image = image.convert("RGBA")
    image.alpha_composite(overlay)
    image = image.convert("RGB")

    return image, original_denoised_image


def create_binary_mask(image, round=True):
    if image.mode == "RGBA" and image.getextrema()[-1] != (255, 255):
        if round:
            image = image.split()[-1].convert("L").point(lambda x: 255 if x > 128 else 0)
        else:
            image = image.split()[-1].convert("L")
    else:
        image = image.convert("L")
    return image


def txt2img_image_conditioning(sd_model, x, width, height):
    if sd_model.is_inpaint:  # Inpainting models

        # The "masked-image" in this case will just be all 0.5 since the entire image is masked.
        image_conditioning = torch.ones(x.shape[0], 3, height, width, device=x.device) * 0.5
        image_conditioning = images_tensor_to_samples(image_conditioning, approximation_indexes.get(opts.sd_vae_encode_method))

        # Add the fake full 1s mask to the first dimension.
        image_conditioning = torch.nn.functional.pad(image_conditioning, (0, 0, 0, 0, 1, 0), value=1.0)
        image_conditioning = image_conditioning.to(x.dtype)

        return image_conditioning
    else:
        # Dummy zero conditioning if we're not using inpainting or unclip models.
        # Still takes up a bit of memory, but no encoder call.
        # Pretty sure we can just make this a 1x1 image since its not going to be used besides its batch size.
        return x.new_zeros(x.shape[0], 5, 1, 1, dtype=x.dtype, device=x.device)


@dataclass(repr=False)
class StableDiffusionProcessing:
    sd_model: "ForgeDiffusionEngine" = None
    outpath_samples: str = None
    outpath_grids: str = None
    prompt: str = ""
    prompt_for_display: str = None
    negative_prompt: str = ""
    styles: list[str] = None
    seed: int = -1
    subseed: int = -1
    subseed_strength: float = 0
    seed_resize_from_h: int = -1
    seed_resize_from_w: int = -1
    seed_enable_extras: bool = True
    sampler_name: str = None
    scheduler: str = None
    batch_size: int = 1
    n_iter: int = 1
    infinite_generation: bool = False
    steps: int = 50
    cfg_scale: float = 7.0
    distilled_cfg_scale: float = 3.5
    width: int = 512
    height: int = 512
    restore_faces: bool = None
    tiling: bool = None
    do_not_save_samples: bool = False
    do_not_save_grid: bool = False
    extra_generation_params: dict[str, Any] = None
    overlay_images: list = None
    eta: float = None
    do_not_reload_embeddings: bool = False
    denoising_strength: float = None
    ddim_discretize: str = None
    s_min_uncond: float = None
    s_churn: float = None
    s_tmax: float = None
    s_tmin: float = None
    s_noise: float = None
    override_settings: dict[str, Any] = None
    override_settings_restore_afterwards: bool = True
    sampler_index: int = None
    refiner_checkpoint: str = None
    refiner_switch_at: float = None
    refiner_cfg: float = None
    token_merging_ratio = 0
    token_merging_ratio_hr = 0
    disable_extra_networks: bool = False
    firstpass_image: Image = None

    scripts_value: scripts.ScriptRunner = field(default=None, init=False)
    script_args_value: list = field(default=None, init=False)
    scripts_setup_complete: bool = field(default=False, init=False)

    _conditioning_batch = None
    cached_uc = [None, None, None]
    cached_c = [None, None, None]

    comments: dict = None
    sampler: sd_samplers_common.Sampler | None = field(default=None, init=False)
    is_using_inpainting_conditioning: bool = field(default=False, init=False)
    paste_to: tuple | None = field(default=None, init=False)

    is_hr_pass: bool = field(default=False, init=False)

    c: tuple = field(default=None, init=False)
    uc: tuple = field(default=None, init=False)

    rng: rng.ImageRNG | None = field(default=None, init=False)
    step_multiplier: int = field(default=1, init=False)
    color_corrections: list = field(default=None, init=False)

    all_prompts: list = field(default=None, init=False)
    all_negative_prompts: list = field(default=None, init=False)
    all_seeds: list = field(default=None, init=False)
    all_subseeds: list = field(default=None, init=False)
    iteration: int = field(default=0, init=False)
    main_prompt: str = field(default=None, init=False)
    main_negative_prompt: str = field(default=None, init=False)
    prompts: list = field(default=None, init=False)
    negative_prompts: list = field(default=None, init=False)
    seeds: list = field(default=None, init=False)
    subseeds: list = field(default=None, init=False)
    extra_network_data: dict = field(default=None, init=False)

    user: str = field(default=None, init=False)

    sd_model_name: str = field(default=None, init=False)
    sd_model_hash: str = field(default=None, init=False)
    sd_vae_name: str = field(default=None, init=False)
    sd_vae_hash: str = field(default=None, init=False)

    is_api: bool = field(default=False, init=False)

    latents_after_sampling = []
    pixels_after_sampling = []

    def clear_prompt_cache(self):
        from modules.model_management.switching.model_reload_lifecycle import clear_conditioning_lists
        clear_conditioning_lists(self, StableDiffusionProcessing, StableDiffusionProcessingTxt2Img)
        clear_raw = getattr(sd_models.model_data.sd_model, "clear_raw_conditioning_cache", None)
        if callable(clear_raw):
            clear_raw()

    def __post_init__(self):
        assert self.sampler_index is None

        self.comments = {}

        if self.styles is None:
            self.styles = []

        self.sampler_noise_scheduler_override = None

        self.extra_generation_params = self.extra_generation_params or {}
        self.override_settings = self.override_settings or {}
        self.script_args = self.script_args or {}

        self.refiner_checkpoint_info = None

        if not self.seed_enable_extras:
            self.subseed = -1
            self.subseed_strength = 0
            self.seed_resize_from_h = 0
            self.seed_resize_from_w = 0

        self.cached_uc = StableDiffusionProcessing.cached_uc
        self.cached_c = StableDiffusionProcessing.cached_c

        self.extra_result_images = []
        self.latents_after_sampling = []
        self.pixels_after_sampling = []
        self.modified_noise = None

    def fill_fields_from_opts(self):
        self.s_min_uncond = self.s_min_uncond if self.s_min_uncond is not None else opts.s_min_uncond
        self.s_churn = self.s_churn if self.s_churn is not None else opts.s_churn
        self.s_tmin = self.s_tmin if self.s_tmin is not None else opts.s_tmin
        self.s_tmax = (self.s_tmax if self.s_tmax is not None else opts.s_tmax) or float("inf")
        self.s_noise = self.s_noise if self.s_noise is not None else opts.s_noise

    @property
    def sd_model(self) -> "ForgeDiffusionEngine":
        return shared.sd_model

    @sd_model.setter
    def sd_model(self, _):
        pass

    @property
    def scripts(self):
        return self.scripts_value

    @scripts.setter
    def scripts(self, value):
        self.scripts_value = value

        if self.scripts_value and self.script_args_value and not self.scripts_setup_complete:
            self.setup_scripts()

    @property
    def script_args(self):
        return self.script_args_value

    @script_args.setter
    def script_args(self, value):
        self.script_args_value = value

        if self.scripts_value and self.script_args_value and not self.scripts_setup_complete:
            self.setup_scripts()

    def setup_scripts(self):
        self.scripts_setup_complete = True

        self.scripts.setup_scripts(self, is_ui=not self.is_api)

    def comment(self, text):
        self.comments[text] = 1

    def txt2img_image_conditioning(self, x, width=None, height=None):
        self.is_using_inpainting_conditioning = self.sd_model.is_inpaint
        return txt2img_image_conditioning(self.sd_model, x, width or self.width, height or self.height)

    def depth2img_image_conditioning(self, *args, **kwargs):
        raise NotImplementedError

    def edit_image_conditioning(self, *args, **kwargs):
        raise NotImplementedError

    def unclip_image_conditioning(self, *args, **kwargs):
        raise NotImplementedError

    def inpainting_image_conditioning(self, source_image, latent_image, image_mask=None, round_image_mask=True):
        self.is_using_inpainting_conditioning = True

        # Handle the different mask inputs
        if image_mask is not None:
            if torch.is_tensor(image_mask):
                conditioning_mask = image_mask
            else:
                conditioning_mask = np.array(image_mask.convert("L"))
                conditioning_mask = conditioning_mask.astype(np.float32) / 255.0
                conditioning_mask = torch.from_numpy(conditioning_mask[None, None])

                if round_image_mask:
                    # Caller is requesting a discretized mask as input, so we round to either 1.0 or 0.0
                    conditioning_mask = torch.round(conditioning_mask)

        else:
            conditioning_mask = source_image.new_ones(1, 1, *source_image.shape[-2:])

        # Create another latent image, this time with a masked version of the original input.
        # Smoothly interpolate between the masked and unmasked latent conditioning image using a parameter.
        conditioning_mask = conditioning_mask.to(device=source_image.device, dtype=source_image.dtype)
        conditioning_image = torch.lerp(source_image, source_image * (1.0 - conditioning_mask), getattr(self, "inpainting_mask_weight", shared.opts.inpainting_mask_weight))

        # Encode the new masked image using first stage of network.
        conditioning_image = self.sd_model.get_first_stage_encoding(self.sd_model.encode_first_stage(conditioning_image))

        # Create the concatenated conditioning tensor to be fed to `c_concat`
        conditioning_mask = torch.nn.functional.interpolate(conditioning_mask, size=latent_image.shape[-2:])
        conditioning_mask = conditioning_mask.expand(conditioning_image.shape[0], -1, -1, -1)
        image_conditioning = torch.cat([conditioning_mask, conditioning_image], dim=1)

        return image_conditioning

    def img2img_image_conditioning(self, source_image, latent_image, image_mask=None, round_image_mask=True):
        if self.sd_model.is_inpaint:
            return self.inpainting_image_conditioning(source_image, latent_image, image_mask=image_mask, round_image_mask=round_image_mask)
        return latent_image.new_zeros(latent_image.shape[0], 5, 1, 1)

    def init(self, all_prompts, all_seeds, all_subseeds):
        pass

    def sample(self, conditioning, unconditional_conditioning, seeds, subseeds, subseed_strength, prompts):
        raise NotImplementedError

    def close(self):
        self.sampler = None
        self.c = None
        self.uc = None
        if not opts.persistent_cond_cache:
            self.clear_prompt_cache()

    def get_token_merging_ratio(self, for_hr=False):
        if for_hr:
            return self.token_merging_ratio_hr or opts.token_merging_ratio_hr or self.token_merging_ratio or opts.token_merging_ratio

        return self.token_merging_ratio or opts.token_merging_ratio

    def setup_prompts(self):
        # Dedicated Wan requests represent one temporal clip, not one
        # independent image per output frame. Keep the requested frame
        # count in batch_size, but build just one prompt and RNG stream.
        if getattr(self, "_forge_video_request", None) is not None:
            if not isinstance(self.prompt, str) or not isinstance(self.negative_prompt, str):
                raise ValueError("Dedicated video requires a single prompt and negative prompt")
            self.all_prompts = [shared.prompt_styles.apply_styles_to_prompt(self.prompt, self.styles)]
            self.all_negative_prompts = [shared.prompt_styles.apply_negative_styles_to_prompt(self.negative_prompt, self.styles)]
            self.main_prompt = self.all_prompts[0]
            self.main_negative_prompt = self.all_negative_prompts[0]
            return
        if isinstance(self.prompt, list):
            self.all_prompts = self.prompt
        elif isinstance(self.negative_prompt, list):
            self.all_prompts = [self.prompt] * len(self.negative_prompt)
        else:
            self.all_prompts = self.batch_size * self.n_iter * [self.prompt]

        if isinstance(self.negative_prompt, list):
            self.all_negative_prompts = self.negative_prompt
        else:
            self.all_negative_prompts = [self.negative_prompt] * len(self.all_prompts)

        if len(self.all_prompts) != len(self.all_negative_prompts):
            raise RuntimeError(f"Received a different number of prompts ({len(self.all_prompts)}) and negative prompts ({len(self.all_negative_prompts)})")

        self.all_prompts = [shared.prompt_styles.apply_styles_to_prompt(x, self.styles) for x in self.all_prompts]
        self.all_negative_prompts = [shared.prompt_styles.apply_negative_styles_to_prompt(x, self.styles) for x in self.all_negative_prompts]

        self.main_prompt = self.all_prompts[0]
        self.main_negative_prompt = self.all_negative_prompts[0]

    def cached_params(self, required_prompts: list[str], steps: int, extra_network_data: dict, hires_steps: int | None):
        """Returns parameters that invalidate the cond cache if changed"""

        from modules.model_management.switching.model_reload_lifecycle import conditioning_revision

        return (
            forge_prompt_metadata.conditioning_signature(required_prompts),
            steps,
            hires_steps,
            extra_network_data,
            self.width,
            self.height,
            self.distilled_cfg_scale,
            getattr(self, "hr_distilled_cfg", None),
            conditioning_revision(sd_models.model_data),
            opts.CLIP_stop_at_last_layers,
            opts.sdxl_crop_left,
            opts.sdxl_crop_top,
            opts.emphasis,
            opts.moss_do_reference if args.dynamic_args.moss and self.sd_model.has_vision else None,
            hash_tensor(self.init_latent) if isinstance(self, StableDiffusionProcessingImg2Img) and not (self._conditioning_batch and self._conditioning_batch.preparing) else None,
        )

    def get_conds_with_caching(self, function: prompt_parser.get_learned_conditioning | prompt_parser.get_multicond_learned_conditioning, required_prompts, steps, caches, extra_network_data, hires_steps=None):
        """
        Returns the result of calling function(shared.sd_model, required_prompts, steps)
        using a cache to store the result if the same arguments have been used before.

        cache is an array containing two elements. The first element is a tuple
        representing the previously used arguments, or None if no arguments
        have been used before. The second element is where the previously
        computed result is stored.

        caches is a list with items described above.
        """

        cached_params = self.cached_params(required_prompts, steps, extra_network_data, hires_steps)
        from modules.generation.conditioning.bulk_conditioning import condition_key, recall_condition, remember_condition
        bulk_key = None if self._conditioning_batch is not None else condition_key(self, function, required_prompts, cached_params, extra_network_data)

        for cache in caches:
            if cache[0] is not None and cached_params == cache[0]:
                if len(cache) > 2:
                    shared.sd_model.extra_generation_params.update(cache[2])
                return cache[1]

        cache = caches[0]
        hit = recall_condition(bulk_key)
        if hit is not None:
            cache[0], cache[1] = cached_params, hit[0]
            shared.sd_model.extra_generation_params.update(hit[1])
            if len(cache) > 2:
                cache[2] = hit[1]
            return cache[1]

        shared.sd_model.set_clip_skip(int(opts.CLIP_stop_at_last_layers))

        with phase("conditioning/text encode and scheduling"):
            cache[1] = function(self._conditioning_batch or shared.sd_model, required_prompts, steps, hires_steps)

        last_extra_generation_params = args.dynamic_args.last_extra_generation_params

        shared.sd_model.extra_generation_params.update(last_extra_generation_params)

        if len(cache) > 2:
            cache[2] = last_extra_generation_params.copy()

        remember_condition(bulk_key, cache[1], last_extra_generation_params)
        args.dynamic_args.last_extra_generation_params.clear()

        cache[0] = cached_params
        return cache[1]

    def setup_conds(self):
        prompts = prompt_parser.SdConditioning(self.prompts, width=self.width, height=self.height, distilled_cfg_scale=self.distilled_cfg_scale)
        negative_prompts = prompt_parser.SdConditioning(self.negative_prompts, width=self.width, height=self.height, is_negative_prompt=True, distilled_cfg_scale=self.distilled_cfg_scale)

        sampler_config = sd_samplers.find_sampler_config(self.sampler_name)
        total_steps = sampler_config.total_steps(self.steps) if sampler_config else self.steps
        self.step_multiplier = total_steps // self.steps
        self.firstpass_steps = total_steps

        if self.cfg_scale == 1:
            self.uc = None
            if self._conditioning_batch is None or not self._conditioning_batch.preparing:
                logger.info("Negative Prompts are Ignored when CFG = 1.0")
        else:
            self.uc = self.get_conds_with_caching(prompt_parser.get_learned_conditioning, negative_prompts, total_steps, [self.cached_uc], self.extra_network_data)

        self.c = self.get_conds_with_caching(prompt_parser.get_multicond_learned_conditioning, prompts, total_steps, [self.cached_c], self.extra_network_data)

    def get_conds(self):
        return self.c, self.uc

    def parse_extra_network_prompts(self):
        self.prompts, self.extra_network_data = extra_networks.parse_prompts(self.prompts)

    def save_samples(self, *, is_video: bool = False) -> bool:
        """Returns whether generated images need to be written to disk"""
        video_request = getattr(self, "_forge_video_request", None)
        save_frames = video_request.save_frames if video_request is not None else opts.video_save_frames
        return opts.samples_save and (not self.do_not_save_samples) and (opts.save_incomplete_images or not state.interrupted and not state.skipped) and not (is_video and not save_frames)


class Processed:
    def __init__(self, p: StableDiffusionProcessing, images_list, seed=-1, info="", subseed=None, all_prompts=None, all_negative_prompts=None, all_seeds=None, all_subseeds=None, index_of_first_image=0, infotexts=None, comments="", extra_images_list=[]):
        self.images = images_list
        self.extra_images = extra_images_list
        self.prompt = p.prompt
        self.negative_prompt = p.negative_prompt
        self.seed = seed
        self.subseed = subseed
        self.subseed_strength = p.subseed_strength
        self.info = info
        self.comments = "".join(f"{comment}\n" for comment in p.comments)
        self.width = p.width
        self.height = p.height
        self.sampler_name = p.sampler_name
        self.cfg_scale = p.cfg_scale
        self.image_cfg_scale = getattr(p, "image_cfg_scale", None)
        self.steps = p.steps
        self.batch_size = p.batch_size
        self.restore_faces = p.restore_faces
        self.face_restoration_model = opts.face_restoration_model if p.restore_faces else None
        self.sd_model_name = p.sd_model_name
        self.sd_model_hash = p.sd_model_hash
        self.sd_vae_name = p.sd_vae_name
        self.sd_vae_hash = p.sd_vae_hash
        self.seed_resize_from_w = p.seed_resize_from_w
        self.seed_resize_from_h = p.seed_resize_from_h
        self.denoising_strength = getattr(p, "denoising_strength", None)
        self.extra_generation_params = p.extra_generation_params
        self.index_of_first_image = index_of_first_image
        self.styles = p.styles
        self.job_timestamp = state.job_timestamp
        self.clip_skip = int(opts.CLIP_stop_at_last_layers)
        self.token_merging_ratio = p.token_merging_ratio
        self.token_merging_ratio_hr = p.token_merging_ratio_hr

        self.eta = p.eta
        self.ddim_discretize = p.ddim_discretize
        self.s_churn = p.s_churn
        self.s_tmin = p.s_tmin
        self.s_tmax = p.s_tmax
        self.s_noise = p.s_noise
        self.s_min_uncond = p.s_min_uncond
        self.sampler_noise_scheduler_override = p.sampler_noise_scheduler_override
        self.prompt = self.prompt if not isinstance(self.prompt, list) else self.prompt[0]
        self.negative_prompt = self.negative_prompt if not isinstance(self.negative_prompt, list) else self.negative_prompt[0]
        self.seed = int(self.seed if not isinstance(self.seed, list) else self.seed[0]) if self.seed is not None else -1
        self.subseed = int(self.subseed if not isinstance(self.subseed, list) else self.subseed[0]) if self.subseed is not None else -1
        self.is_using_inpainting_conditioning = p.is_using_inpainting_conditioning

        self.all_prompts = all_prompts or p.all_prompts or [self.prompt]
        self.all_negative_prompts = all_negative_prompts or p.all_negative_prompts or [self.negative_prompt]
        self.all_seeds = all_seeds or p.all_seeds or [self.seed]
        self.all_subseeds = all_subseeds or p.all_subseeds or [self.subseed]
        self.infotexts = infotexts or [info] * len(images_list)
        self.version = program_version()

        self.video_path = None

    def js(self):
        obj = {
            "prompt": self.all_prompts[0] if self.all_prompts else self.prompt,
            "all_prompts": self.all_prompts,
            "negative_prompt": self.all_negative_prompts[0] if self.all_negative_prompts else self.negative_prompt,
            "all_negative_prompts": self.all_negative_prompts,
            "seed": self.seed,
            "all_seeds": self.all_seeds,
            "subseed": self.subseed,
            "all_subseeds": self.all_subseeds,
            "subseed_strength": self.subseed_strength,
            "width": self.width,
            "height": self.height,
            "sampler_name": self.sampler_name,
            "cfg_scale": self.cfg_scale,
            "steps": self.steps,
            "batch_size": self.batch_size,
            "restore_faces": self.restore_faces,
            "face_restoration_model": self.face_restoration_model,
            "sd_model_name": self.sd_model_name,
            "sd_model_hash": self.sd_model_hash,
            "sd_vae_name": self.sd_vae_name,
            "sd_vae_hash": self.sd_vae_hash,
            "seed_resize_from_w": self.seed_resize_from_w,
            "seed_resize_from_h": self.seed_resize_from_h,
            "denoising_strength": self.denoising_strength,
            "extra_generation_params": self.extra_generation_params,
            "index_of_first_image": self.index_of_first_image,
            "infotexts": self.infotexts,
            "styles": self.styles,
            "job_timestamp": self.job_timestamp,
            "clip_skip": self.clip_skip,
            "is_using_inpainting_conditioning": self.is_using_inpainting_conditioning,
            "version": self.version,
        }

        from modules.interface.ui_result_utils import serialized_gallery
        obj["gallery_kinds"], obj["infotexts"] = serialized_gallery(
            self.images, self.extra_images, self.index_of_first_image,
            self.infotexts, getattr(self, "gallery_kinds", None))
        return json.dumps(obj, default=lambda o: None)

    def infotext(self, p: StableDiffusionProcessing, index):
        return create_infotext(p, self.all_prompts, self.all_seeds, self.all_subseeds, comments=[], position_in_batch=index % self.batch_size, iteration=index // self.batch_size)

    def get_token_merging_ratio(self, for_hr=False):
        return self.token_merging_ratio_hr if for_hr else self.token_merging_ratio


def create_random_tensors(shape, seeds, subseeds=None, subseed_strength=0.0, seed_resize_from_h=0, seed_resize_from_w=0, p=None):
    g = rng.ImageRNG(shape, seeds, subseeds=subseeds, subseed_strength=subseed_strength, seed_resize_from_h=seed_resize_from_h, seed_resize_from_w=seed_resize_from_w)
    return g.next()


class DecodedSamples(list):
    already_decoded = True


def decode_latent_batch(model, batch, target_device=None, check_for_nans=False, as_tensor=False):
    with record_region("forge::vae_decode"):
        samples_pytorch = decode_first_stage(model, batch, output_device=target_device)
    if as_tensor:
        return samples_pytorch

    samples = DecodedSamples()
    for x in samples_pytorch:
        samples.append(x)

    return samples


def get_fixed_seed(seed):
    if seed == "" or seed is None:
        seed = -1
    elif isinstance(seed, str):
        try:
            seed = int(seed)
        except Exception:
            seed = -1

    if seed == -1:
        return int(random.randrange(4294967294))

    return seed


def fix_seed(p):
    p.seed = get_fixed_seed(p.seed)
    p.subseed = get_fixed_seed(p.subseed)


def program_version() -> str:
    from modules_forge.forge_version import release, version

    return f"{version}-{release}"


def create_infotext(p: "StableDiffusionProcessing", all_prompts, all_seeds, all_subseeds, comments=None, iteration=0, position_in_batch=0, use_main_prompt=False, index=None, all_negative_prompts=None):
    """
    this function is used to generate the infotext that is stored in the generated images, it's contains the parameters that are required to generate the imagee
    Args:
        p: StableDiffusionProcessing
        all_prompts: list[str]
        all_seeds: list[int]
        all_subseeds: list[int]
        comments: list[str]
        iteration: int
        position_in_batch: int
        use_main_prompt: bool
        index: int
        all_negative_prompts: list[str]

    Returns: str

    Extra generation params
    p.extra_generation_params dictionary allows for additional parameters to be added to the infotext
    this can be use by the base webui or extensions.
    To add a new entry, add a new key value pair, the dictionary key will be used as the key of the parameter in the infotext
    the value generation_params can be defined as:
        - str | None
        - List[str|None]
        - callable func(**kwargs) -> str | None

    When defined as a string, it will be used as without extra processing; this is this most common use case.

    Defining as a list allows for parameter that changes across images in the job, for example, the 'Seed' parameter.
    The list should have the same length as the total number of images in the entire job.

    Defining as a callable function allows parameter cannot be generated earlier or when extra logic is required.
    For example 'Hires prompt', due to reasons the hr_prompt might be changed by process in the pipeline or extensions
    and may vary across different images, defining as a static string or list would not work.

    The function takes locals() as **kwargs, as such will have access to variables like 'p' and 'index'.
    the base signature of the function should be:
        func(**kwargs) -> str | None
    optionally it can have additional arguments that will be used in the function:
        func(p, index, **kwargs) -> str | None
    note: for better future compatibility even though this function will have access to all variables in the locals(),
        it is recommended to only use the arguments present in the function signature of create_infotext.
    For actual implementation examples, see StableDiffusionProcessingTxt2Img.init > get_hr_prompt.
    """

    if use_main_prompt:
        index = 0
    elif index is None:
        index = position_in_batch + iteration * p.batch_size

    if all_negative_prompts is None:
        all_negative_prompts = p.all_negative_prompts

    clip_skip = int(getattr(p, "clip_skip", opts.CLIP_stop_at_last_layers))
    enable_hr = getattr(p, "enable_hr", False)
    token_merging_ratio = p.get_token_merging_ratio()
    token_merging_ratio_hr = p.get_token_merging_ratio(for_hr=True)

    prompt_text = p.main_prompt if use_main_prompt else all_prompts[index]
    negative_prompt = p.main_negative_prompt if use_main_prompt else all_negative_prompts[index]

    uses_ensd = opts.eta_noise_seed_delta != 0
    if uses_ensd:
        uses_ensd = sd_samplers_common.is_sampler_using_eta_noise_seed_delta(p)

    generation_params = {
        "Steps": p.steps,
        "Sampler": p.sampler_name,
        "Schedule type": p.scheduler,
        "CFG scale": p.cfg_scale,
    }

    if p.sd_model.use_distilled_cfg_scale:
        generation_params["Distilled CFG Scale"] = p.distilled_cfg_scale

    generation_params.update(
        {
            "Seed": p.all_seeds[0] if use_main_prompt else all_seeds[index],
            "Face restoration": opts.face_restoration_model if p.restore_faces else None,
            "Size": f"{p.width}x{p.height}",
            "Model": p.sd_model_name if opts.add_model_name_to_info else None,
            "Model hash": p.sd_model_hash if opts.add_model_hash_to_info else None,
        }
    )

    for i, m in enumerate(_overridden_modules or shared.opts.forge_additional_modules):
        generation_params[f"Module {i+1}"] = os.path.splitext(os.path.basename(m))[0]

    if shared.opts.forge_unet_storage_dtype != "Automatic":
        generation_params["Diffusion in Low Bits"] = shared.opts.forge_unet_storage_dtype

    generation_params.update(
        {
            "Variation seed": (None if p.subseed_strength == 0 else (p.all_subseeds[0] if use_main_prompt else all_subseeds[index])),
            "Variation seed strength": (None if p.subseed_strength == 0 else p.subseed_strength),
            "Seed resize from": (None if p.seed_resize_from_w <= 0 or p.seed_resize_from_h <= 0 else f"{p.seed_resize_from_w}x{p.seed_resize_from_h}"),
            "Denoising strength": p.extra_generation_params.get("Denoising strength", None),
            "Conditional mask weight": getattr(p, "inpainting_mask_weight", shared.opts.inpainting_mask_weight) if p.is_using_inpainting_conditioning else None,
            "Clip skip": clip_skip if p.sd_model.is_sd1 else None,
            "ENSD": opts.eta_noise_seed_delta if uses_ensd else None,
            "eps_scaling_factor": opts.scaling_factor if opts.scaling_factor > 1.0 and p.sd_model.model_config.model_type.name == "EPS" else None,
            "Token merging ratio": token_merging_ratio if token_merging_ratio > 0 else None,
            "Token merging ratio hr": token_merging_ratio_hr if (enable_hr and token_merging_ratio_hr > 0) else None,
            "Init image hash": getattr(p, "init_img_hash", None) if opts.save_init_img else None,
            "RNG": shared.opts.randn_source,
            "Tiling": p.sd_model.tiling_enabled if opts.tiling else None,
            **p.extra_generation_params,
            "Version": program_version() if opts.add_version_to_infotext else None,
            "User": p.user if opts.add_user_name_to_info else None,
        }
    )

    for key, value in generation_params.items():
        try:
            if isinstance(value, list):
                generation_params[key] = value[index]
            elif callable(value):
                generation_params[key] = value(**locals())
        except Exception:
            errors.report(f'Error creating infotext for key "{key}"', exc_info=True)
            generation_params[key] = None

    generation_params_text = ", ".join([k if k == v else f"{k}: {infotext_utils.quote(v)}" for k, v in generation_params.items() if v is not None])

    negative_prompt_text = f"\nNegative prompt: {negative_prompt}" if negative_prompt else ""

    return f"{prompt_text}{negative_prompt_text}\n{generation_params_text}".strip()


need_global_unload = False


def manage_model_and_prompt_cache(p: StableDiffusionProcessing):
    global need_global_unload

    p.sd_model, just_reloaded = forge_model_reload()

    if need_global_unload and not just_reloaded:
        from backend.memory.placement.pipeline_transition import clear_model_transition
        # Cache retirement can drop a clone's last strong reference. Keep
        # the tracked owners alive until their actual placement is retired.
        owners = [owner for record in memory_management.current_loaded_models
                  if (owner := record.model) is not None]
        clear_model_transition(p.sd_model)
        memory_management.unload_all_models()
        owners.clear()
        p.clear_prompt_cache()

    need_global_unload = False


def _extra_network_signature(prompt: str):
    """Identify exact shared-model adapter selections in prompt order."""
    _, extra_data = extra_networks.parse_prompt(prompt)
    return tuple(
        (name, tuple(tuple(params.items) for params in params_list))
        for name, params_list in extra_data.items()
    )


def _strict_adapter_batches(p):
    return not p.disable_extra_networks and (getattr(p, "_forge_prompt_randomizer_group_loras", False)
                                            or getattr(p, "_forge_lora_schedule_planned", False))


def _randomized_lora_batch_plan(p):
    if p.batch_size <= 1 or not _strict_adapter_batches(p):
        return None
    signatures = [_extra_network_signature(prompt) for prompt in p.all_prompts]
    if getattr(p, "enable_hr", False):
        if len(p.all_hr_prompts) != len(signatures):
            raise scripts.ScriptInputError("Prompt Randomizer: Hires.fix prompt count does not match the image count")
        signatures = list(zip(signatures, map(_extra_network_signature, p.all_hr_prompts)))
    plan = batch_planning.contiguous_extra_network_batches(signatures, p.batch_size)
    if plan is not None:
        if getattr(shared.sd_model, "is_wan", False) and args.dynamic_args.wan:
            raise scripts.ScriptInputError("LoRA: video frames cannot use different simultaneous adapter configurations")
        if p.scripts is not None and scripts_require_latents(p.scripts, p.script_args, "requires_original_batch"):
            raise scripts.ScriptInputError("LoRA: this script requires the original simultaneous batch; use Batch Size 1 or a single adapter configuration")
    return plan


def _check_randomized_adapter_batch(p, prompts):
    if (not p.disable_extra_networks and len(prompts) > 1
            and (_strict_adapter_batches(p) or any(lora_schedule.has_scheduled_prompt(prompt) for prompt in prompts))
            and len({_extra_network_signature(prompt) for prompt in prompts}) > 1):
        raise scripts.ScriptInputError("LoRA: a batch callback introduced incompatible adapter tags after batch planning")


def _split_batches_for_extra_networks(p: StableDiffusionProcessing):
    """Preserve logical slots; split incompatible randomized or scheduled adapters.

    Ordinary text variation and unscheduled legacy scripts retain their
    original batch behavior. Never reorder image slots.
    """
    p._extra_network_batch_plan = None
    p._current_output_index = None
    p._extra_network_original_batch_size = p.batch_size
    p._extra_network_original_n_iter = p.n_iter
    if p.infinite_generation:
        p._infinite_source_indices = None
        p._infinite_pending_groups = []
    if not p.all_prompts:
        return

    # LoRAs are currently installed on the shared model, not per image.
    # Preserve parallelism, but never silently imply that differing adapter
    # tags can be applied independently inside one native denoiser batch.
    p._forge_lora_schedule_planned = lora_schedule.plan(p, online=args.dynamic_args.online_lora,
                                                       nunchaku=args.dynamic_args.nunchaku)
    strict_adapters = _strict_adapter_batches(p)
    if not strict_adapters and not p.disable_extra_networks and p.batch_size > 1:
        for start in range(0, len(p.all_prompts), p.batch_size):
            batch = p.all_prompts[start : start + p.batch_size]
            if len({_extra_network_signature(prompt) for prompt in batch}) > 1:
                logger.warning(
                    "Batch Size %s is preserved despite different extra-network "
                    "tags in its prompts. Per-image LoRA weights are not "
                    "supported in one denoiser batch; the first prompt's "
                    "extra-network selection is used for that batch.",
                    p.batch_size,
                )
                break

    if not p.infinite_generation:
        # A script may expand more resolved prompts than the requested
        # Batch Size × Count. Keep every expansion in sequential full-width
        # batches rather than silently truncating the tail when grouping is
        # disabled.
        expected = p.batch_size * p.n_iter
        if len(p.all_prompts) > expected:
            count = len(p.all_prompts)
            p.n_iter = math.ceil(count / p.batch_size)
            p._extra_network_original_n_iter = p.n_iter
            p.all_negative_prompts = inf.fit_batch(p.all_negative_prompts, count, p.negative_prompt)
            p.all_seeds = inf.fit_batch(p.all_seeds, count, p.seed,
                                        step = 0 if p.subseed_strength else 1, cycle=isinstance(p.seed, list))
            p.all_subseeds = inf.fit_batch(p.all_subseeds, count, p.subseed,
                                           step = 1, cycle=isinstance(p.subseed, list))
            if getattr(p, "enable_hr", False):
                p.all_hr_prompts = inf.fit_batch(p.all_hr_prompts, count, p.hr_prompt or p.prompt)
                p.all_hr_negative_prompts = inf.fit_batch(
                    p.all_hr_negative_prompts, count, p.hr_negative_prompt or p.negative_prompt)
            logger.info("Dynamic script expanded %s prompts; keeping Batch Size %s across %s batches.",
                        count, p.batch_size, p.n_iter)
        plan = _randomized_lora_batch_plan(p) if strict_adapters else None
        if plan is not None:
            p._extra_network_batch_plan = plan
            p.n_iter = len(plan)
            if state.job_count == p._extra_network_original_n_iter and not state.processing_has_refined_job_count:
                state.job_count = p.n_iter
            logger.info("LoRA: %d physical batches for compatible adapters (requested Batch Size %d).",
                        p.n_iter, p.batch_size)
        return

    plan = _randomized_lora_batch_plan(p) if strict_adapters else None
    if len(p.all_prompts) <= p.batch_size and plan is None:
        return

    # A script can return more than one batch per infinite cycle. Queue
    # those extra slots in the original sequence, independent of text/LoRA.
    # A final partial batch occurs only if the script returns a count that
    # is not a multiple of the requested batch size.
    count = len(p.all_prompts)
    fields = ("all_prompts", "all_negative_prompts", "all_seeds", "all_subseeds",
              "all_hr_prompts", "all_hr_negative_prompts")
    p._infinite_pending_groups = []
    groups = plan or [list(range(start, min(start + p.batch_size, count)))
                      for start in range(0, count, p.batch_size)]
    for indices in groups:
        values = {"_infinite_source_indices": indices}
        for field in fields:
            items = getattr(p, field, None)
            if items is not None and len(items) >= count:
                values[field] = [items[i] for i in indices]
        p._infinite_pending_groups.append(values)
    _take_infinite_group(p)


def _take_infinite_group(p: StableDiffusionProcessing):
    values = p._infinite_pending_groups.pop(0)
    for field, items in values.items():
        setattr(p, field, items)
    p.batch_size = len(values["all_prompts"])
    if _strict_adapter_batches(p):
        p.main_prompt = p.all_prompts[0]
        p.main_negative_prompt = p.all_negative_prompts[0]


def _refresh_infinite_batch(p: StableDiffusionProcessing):
    """Refresh one prompt batch through the normal script-processing path."""
    base_prompt = getattr(p, "_infinite_prompt_template", None)
    if base_prompt is None:
        base_prompt = p.prompt[0] if isinstance(p.prompt, list) and p.prompt else p.prompt
    base_negative_prompt = getattr(p, "_infinite_negative_prompt_template", None)
    if base_negative_prompt is None:
        base_negative_prompt = p.negative_prompt[0] if isinstance(p.negative_prompt, list) and p.negative_prompt else p.negative_prompt
    base_seeds = getattr(p, "_infinite_base_seeds", None)
    base_subseeds = getattr(p, "_infinite_base_subseeds", None)
    if not base_seeds:
        base_seeds = list(p.seed) if isinstance(p.seed, list) else [int(p.seed)]
    if not base_subseeds:
        base_subseeds = list(p.subseed) if isinstance(p.subseed, list) else [int(p.subseed)]
    seed_is_sequence = getattr(p, "_infinite_seed_is_sequence", isinstance(p.seed, list))
    subseed_is_sequence = getattr(p, "_infinite_subseed_is_sequence", isinstance(p.subseed, list))

    batch_size = max(1, int(getattr(p, "_infinite_batch_size", p.batch_size)))
    p._infinite_cycle = getattr(p, "_infinite_cycle", 0) + 1
    offset = getattr(p, "_infinite_next_seed_offset", batch_size)
    seed_offset = 0 if seed_is_sequence or p.subseed_strength != 0 else offset
    subseed_offset = 0 if subseed_is_sequence else offset

    # Re-read selected styles so edits made during an infinite job take effect
    # on the next logical cycle, never on a partially completed LoRA group.
    # Keep the raw template to avoid accumulating duplicate style fragments.
    if p.styles:
        shared.prompt_styles.reload()
    styled_prompt = shared.prompt_styles.apply_styles_to_prompt(base_prompt, p.styles)
    styled_negative_prompt = shared.prompt_styles.apply_negative_styles_to_prompt(base_negative_prompt, p.styles)
    p.prompt = base_prompt
    p.negative_prompt = base_negative_prompt
    p.batch_size = batch_size
    p.all_prompts = [styled_prompt]
    p.all_negative_prompts = [styled_negative_prompt]
    p.main_prompt = styled_prompt
    p.main_negative_prompt = styled_negative_prompt
    p.n_iter = 1
    p.seed = int(base_seeds[0]) + seed_offset
    p.subseed = int(base_subseeds[0]) + subseed_offset
    p.all_seeds = [
        int(base_seeds[i % len(base_seeds)]) + seed_offset
        for i in range(batch_size)
    ]
    p.all_subseeds = [
        int(base_subseeds[i % len(base_subseeds)]) + subseed_offset
        for i in range(batch_size)
    ]

    inf.reset_hr_prompts(p, batch_size)
    if getattr(p, "enable_hr", False):
        p.all_hr_prompts = [shared.prompt_styles.apply_styles_to_prompt(x, p.styles) for x in p.all_hr_prompts]
        p.all_hr_negative_prompts = [shared.prompt_styles.apply_negative_styles_to_prompt(x, p.styles) for x in p.all_hr_negative_prompts]
    if p.scripts is not None:
        p.scripts.process(p)

    cycle_count = inf.normalize_cycle(p, batch_size, seed_is_sequence, subseed_is_sequence)
    p._infinite_next_seed_offset = offset + cycle_count
    _split_batches_for_extra_networks(p)


def apply_model_capabilities(p: StableDiffusionProcessing):
    """Normalize stale UI/API values against the loaded model's detected config."""
    capabilities = get_capabilities(getattr(opts, "forge_preset", "sd"), model=p.sd_model)

    if isinstance(p, StableDiffusionProcessingTxt2Img) and not capabilities["txt2img"]:
        raise RuntimeError("The loaded model does not support txt2img.")
    if isinstance(p, StableDiffusionProcessingImg2Img) and not capabilities["img2img"]:
        raise RuntimeError("The loaded model does not support img2img.")

    if not capabilities["cfg"]:
        p.cfg_scale = 1.0
        if hasattr(p, "hr_cfg"):
            p.hr_cfg = 1.0
        if hasattr(p, "image_cfg_scale"):
            p.image_cfg_scale = 1.0
    if not capabilities["negative_prompt"]:
        p.negative_prompt = ""
        if hasattr(p, "hr_negative_prompt"):
            p.hr_negative_prompt = ""
    if not capabilities["hires"] and hasattr(p, "enable_hr"):
        p.enable_hr = False
    if not capabilities["txt2img_batch_count"] and isinstance(p, StableDiffusionProcessingTxt2Img):
        p.n_iter = 1
        p.infinite_generation = False
    if not capabilities["img2img_batch_count"] and isinstance(p, StableDiffusionProcessingImg2Img):
        p.n_iter = 1
        p.infinite_generation = False
    if not capabilities["txt2img_batch_size"] and isinstance(p, StableDiffusionProcessingTxt2Img):
        p.batch_size = 1
    if not capabilities["img2img_batch_size"] and isinstance(p, StableDiffusionProcessingImg2Img):
        p.batch_size = 1
    if not capabilities["img2img_denoising"] and isinstance(p, StableDiffusionProcessingImg2Img):
        p.denoising_strength = 1.0


_overridden_modules: Optional[list[str]] = None


@recover_failed_generation
@preparation_request
def process_images(p: StableDiffusionProcessing, *, conditioning_group: Optional[conditioning_batch.ConditioningBatch] = None) -> Processed:
    """applies settings overrides (if any) before processing images, then restores settings as applicable."""
    if p.scripts is not None:
        p.scripts.before_process(p)

    stored_opts = {k: opts.data.get(k, opts.get_default(k)) for k in p.override_settings if k in opts.data_labels}
    _vae_override = None

    try:
        # if no checkpoint override or the override checkpoint can't be found, remove override entry and load opts checkpoint
        # and if after running refiner, the refiner model is not unloaded - webui swaps back to main model here, if model over is present it will be reloaded afterwards
        if sd_models.checkpoint_aliases.get(p.override_settings.get("sd_model_checkpoint")) is None:
            p.override_settings.pop("sd_model_checkpoint", None)

        _vae_override = p.override_settings.pop("sd_vae", None)

        # apply any options overrides
        set_config(p.override_settings, is_api=True, run_callbacks=False, save_config=False, disable_log=hasattr(p, "is_xyz_pass"))

        # load/reload model and manage prompt cache as needed
        if getattr(p, "txt2img_upscale", False) and not (getattr(p, "hr_checkpoint_name", None) is None or args.dynamic_args.pid):
            # avoid model load from hiresfix quickbutton, as it could be redundant
            pass
        else:
            manage_model_and_prompt_cache(p)
            apply_model_capabilities(p)
            if getattr(p, "_forge_video_request", None) is not None:
                from modules.generation.video_generation import validate_wan_model
                validate_wan_model(p)
            if _vae_override is not None:
                global _overridden_modules
                _overridden_modules = shared.opts.forge_additional_modules.copy()
                for module in shared.opts.forge_additional_modules:
                    if module in sd_vae.vae_dict.values():
                        _overridden_modules.remove(module)
                        break
                if sd_vae.reload_vae_weights(_vae_override):
                    _overridden_modules.append(_vae_override)

        # backwards compatibility, fix sampler and scheduler if invalid
        sd_samplers.fix_p_invalid_sampler_and_scheduler(p)

        with profiling.Profiler():
            res = process_images_inner(p, conditioning_group=conditioning_group) if conditioning_group is not None else process_images_inner(p)

    finally:
        # restore original options
        if p.override_settings_restore_afterwards:
            set_config(stored_opts, save_config=False, disable_log=hasattr(p, "is_xyz_pass"))
        if _vae_override is not None:
            sd_vae.restore_vae_weights()
            _overridden_modules = None

    return res


def process_images_inner(p: StableDiffusionProcessing, conditioning_group: Optional[conditioning_batch.ConditioningBatch] = None) -> Processed:
    retain_all = bool(getattr(opts, "forge_retain_all_latents", False) or getattr(p, "retain_all_latents", False))
    if p.scripts is not None:
        retain_all = retain_all or scripts_require_latents(p.scripts, p.script_args)
    p._retain_all_pixels = bool(getattr(p, "retain_all_pixels", False) or retain_all)
    if p.scripts is not None:
        p._retain_all_pixels |= scripts_require_latents(p.scripts, p.script_args, "requires_all_pixels")
    inf.require_bounded_retention(p.infinite_generation, retain_all, p._retain_all_pixels)
    from modules.generation.batch.batch_resources import bulk_scope
    from backend.single_gpu_fastpaths import single_gpu_flag
    selected = p.script_args.get(0, 0) if isinstance(p.script_args, dict) else (p.script_args[0] if p.script_args else 0)
    bulk = (not selected and single_gpu_flag("remaining_experiments") and type(p) is StableDiffusionProcessingTxt2Img
            and (p.n_iter > 1 or p.batch_size > 1 or p.infinite_generation)
            and not getattr(p, "enable_hr", False)
            and p.refiner_checkpoint in (None, "", "None", "none")
            and not p.refiner_checkpoint_info)
    with (inf.generation_state(state, p.infinite_generation), retain_latents(p, retain_all),
          batch_planning.restore_grouped_batch_settings(p), bulk_scope(bulk), lora_schedule.request_scope(p)):
        return _process_images_inner(p, conditioning_group=conditioning_group)


def _bulk_plain_txt2img(p, attribute, *, require_bulk=True, allow_krea_gallery=False):
    from modules.generation.batch.batch_resources import current_bulk
    wan = shared.sd_model.is_wan
    if wan and allow_krea_gallery and not args.dynamic_args.wan:
        from backend.diffusion_engine.krea import Krea2
        # Krea uses a Wan VAE but ordinary txt2img emits still images.
        # Admit only this exact engine for gallery storage, not other bulk paths.
        wan = type(shared.sd_model) is not Krea2
    selected = p.script_args.get(0, 0) if isinstance(p.script_args, dict) else (p.script_args[0] if p.script_args else 0)
    return ((not require_bulk or current_bulk() is not None) and type(p) is StableDiffusionProcessingTxt2Img
            and not p.infinite_generation and not p.refiner_checkpoint_info
            and not getattr(p, "enable_hr", False) and not getattr(p, "txt2img_upscale", False)
            and not wan and not args.dynamic_args.pid
            and not p._retain_all_latents and not p._retain_all_pixels and not selected
            and (p.scripts is None or not scripts_require_latents(p.scripts, p.script_args, attribute)))


def _bulk_microbatch(p):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from modules.generation.batch.batch_resources import current_bulk
    from modules.runtime.memory.memory_admission import script_callbacks_safe, sampling_callbacks_safe
    from modules.paths_internal import extensions_builtin_dir
    explicit = current_bulk() is not None and getattr(opts, "forge_bulk_microbatch", False)
    automatic = single_gpu_flag("memory_safeguards") and getattr(p, "_forge_native_ui_request", False) and not p.is_api
    if (not (explicit or automatic) or p.batch_size <= 1
            or not _bulk_plain_txt2img(p, "requires_original_batch", require_bulk=not automatic) or p.restore_faces
            or not sampling_callbacks_safe(script_callbacks.callback_map,
                   ("callbacks_cfg_denoiser", "callbacks_cfg_denoised", "callbacks_cfg_after_cfg", "callbacks_extra_noise"),
                   extensions_builtin_dir)):
        return
    from backend import memory_management
    from backend.modules.k_model import KModel
    from modules.generation.batch.batch_resources import choose_microbatch, split_microbatches
    unet = p.sd_model.forge_objects.unet
    if type(unet.model) is not KModel or unet.load_device.type != "cuda":
        return
    if not explicit:
        if memory_management.get_total_memory(unet.load_device) > 8.5 * 1024**3:
            return
        # Never silently split a batch observed by an extension.
        if not script_callbacks_safe(p.scripts, p.script_args,
                ("before_process_batch", "process_batch", "postprocess_batch", "postprocess_batch_list",
                 "post_sample", "process_before_every_sampling", "after_extra_networks_activate"),
                extensions_builtin_dir):
            return
    vae = p.sd_model.forge_objects.vae
    ratio = vae.downscale_ratio
    if not isinstance(ratio, int) or ratio <= 0:
        return
    cfg = 1 if p.cfg_scale == 1.0 else 2
    shape = (vae.latent_channels, p.height // ratio, p.width // ratio)
    free = memory_management.get_free_memory(unet.load_device)
    available = max(0, free - memory_management.minimum_inference_memory())
    maximum = choose_microbatch(p.batch_size, lambda count: unet.memory_required([count * cfg, *shape]), available)
    if maximum >= p.batch_size:
        return
    groups = p._extra_network_batch_plan or [list(range(start, min(start + p.batch_size, len(p.all_prompts))))
                                              for start in range(0, len(p.all_prompts), p.batch_size)]
    p._extra_network_batch_plan = split_microbatches(groups, maximum)
    p.n_iter = len(p._extra_network_batch_plan)
    if state.job_count != -1:
        state.job_count = p.n_iter
    logger.info("Bulk microbatch limit %d (requested %d); %d batches", maximum, p.batch_size, p.n_iter)


def _bulk_keep_models(p, shape):
    """Co-reside native denoiser and VAE only if both weights and scratch fit.

    Do not reorder per-batch sampling, callbacks or output decoding.
    """
    if (not getattr(opts, "forge_bulk_co_residency", False)
            or not _bulk_plain_txt2img(p, "requires_original_batch")
            or p.extra_network_data or p.refiner_checkpoint_info or p.restore_faces):
        return
    from backend.modules.k_model import KModel
    from backend.patcher.vae import VAE
    from backend.nn.vae import IntegratedAutoencoderKL, AutoencoderKLFlux2
    unet, vae = p.sd_model.forge_objects.unet, p.sd_model.forge_objects.vae
    if (type(unet.model) is not KModel or type(vae) is not VAE
            or type(vae.first_stage_model) not in (IntegratedAutoencoderKL, AutoencoderKLFlux2)
            or unet.load_device.type != "cuda" or vae.device != unet.load_device
            or len(shape) != 3 or memory_management.VAE_ALWAYS_TILED
            or unet.patches or unet.object_patches or unet.weight_wrapper_patches
            or unet.extra_model_patchers_during_sampling):
        return
    device = unet.load_device
    patchers = (unet, vae.patcher)
    scratch = max(unet.memory_required([p.batch_size * (1 if p.cfg_scale == 1 else 2), *shape]),
                  p.batch_size * vae.memory_used_decode((1, *shape), vae.vae_dtype))
    resident = sum(model.loaded_size() for model in patchers if model.current_device == device)
    weights = sum(model.model_size() for model in patchers)
    if resident >= weights:
        return
    available = memory_management.get_free_memory(device) + resident
    required = weights + scratch + memory_management.minimum_inference_memory() + 512 * 1024**2
    if available < required:
        return
    failed = False
    try:
        memory_management.load_models_gpu(list(patchers), memory_required=scratch)
    except torch.OutOfMemoryError:
        failed = True
    if failed:
        memory_management.soft_empty_cache(force=True)
    else:
        logger.info("Bulk native denoiser/VAE co-residency admitted by memory estimate")


def _process_images_inner(p: StableDiffusionProcessing, conditioning_group: Optional[conditioning_batch.ConditioningBatch] = None) -> Processed:
    """this is the main loop that both txt2img and img2img use; it calls func_init once inside all the scopes and func_sample once per batch"""

    _times = 1
    _is_video = False
    video_path = None
    if shared.sd_model.is_wan and args.dynamic_args.wan:
        _times = ((getattr(p, "batch_size", 1) - 1) // 4) + 1  # https://github.com/comfyanonymous/ComfyUI/blob/v0.3.64/comfy_extras/nodes_wan.py#L41
        p.batch_size = (_times - 1) * 4 + 1
        _is_video: bool = _times > 1
        if _is_video:
            p.do_not_save_grid = True

    if args.dynamic_args.pid and isinstance(p, StableDiffusionProcessingTxt2Img):
        raise RuntimeError("PiD does not support txt2img")

    if isinstance(p.prompt, list):
        assert len(p.prompt) > 0
    else:
        assert p.prompt is not None

    devices.torch_gc(force=False)

    seed = get_fixed_seed(p.seed)
    subseed = get_fixed_seed(p.subseed)

    if p.restore_faces is None:
        p.restore_faces = opts.face_restoration

    if p.tiling is None:
        p.tiling = opts.tiling

    if p.refiner_checkpoint not in (None, "", "None", "none"):
        p.refiner_checkpoint_info = sd_models.get_closet_checkpoint_match(p.refiner_checkpoint)
        if p.refiner_checkpoint_info is None:
            raise Exception(f"Could not find checkpoint with name {p.refiner_checkpoint}")

    if hasattr(shared.sd_model, "fix_dimensions"):
        p.width, p.height = shared.sd_model.fix_dimensions(p.width, p.height)

    video_request = getattr(p, "_forge_video_request", None)
    if video_request is not None:
        from modules.generation.video_generation import prepare_wan_conditioning
        prepare_wan_conditioning(p)

    p.sd_model_name = shared.sd_model.sd_checkpoint_info.name_for_extra
    p.sd_model_hash = shared.sd_model.sd_model_hash
    p.sd_vae_name = sd_vae.get_loaded_vae_name()
    p.sd_vae_hash = sd_vae.get_loaded_vae_hash()

    apply_circular_forge(p.sd_model, p.tiling)
    p.sd_model.comments = []
    p.sd_model.extra_generation_params = {}
    if p.infinite_generation:
        p.extra_generation_params["Batch count"] = "Infinite"

    p.fill_fields_from_opts()
    if p.infinite_generation:
        # Preserve raw prompts before setup_prompts applies initial styles.
        # Every subsequent cycle must regenerate from these original inputs.
        p._infinite_prompt_template = p.prompt[0] if isinstance(p.prompt, list) else p.prompt
        p._infinite_negative_prompt_template = p.negative_prompt[0] if isinstance(p.negative_prompt, list) else p.negative_prompt
        p._infinite_batch_size = p.batch_size
    p.setup_prompts()

    if p.infinite_generation and getattr(p, "enable_hr", False):
        # setup_prompts resolves empty HR prompts to the raw first-pass
        # templates. Keep those inputs for future style reloads.
        p._infinite_hr_prompts_template = list(p.hr_prompt) if isinstance(p.hr_prompt, list) else [p.hr_prompt]
        p._infinite_hr_negative_prompts_template = list(p.hr_negative_prompt) if isinstance(p.hr_negative_prompt, list) else [p.hr_negative_prompt]

    if isinstance(seed, list):
        p.all_seeds = seed
    else:
        p.all_seeds = [int(seed) + (x if p.subseed_strength == 0 else 0) for x in range(len(p.all_prompts))]

    if isinstance(subseed, list):
        p.all_subseeds = subseed
    else:
        p.all_subseeds = [int(subseed) + x for x in range(len(p.all_prompts))]

    if p.scripts is not None:
        p.scripts.process(p)

    if p.infinite_generation:
        p._infinite_seed_is_sequence = isinstance(seed, list)
        p._infinite_subseed_is_sequence = isinstance(subseed, list)
        p._infinite_next_seed_offset = inf.normalize_cycle(
            p, p._infinite_batch_size, p._infinite_seed_is_sequence, p._infinite_subseed_is_sequence
        )
        p._infinite_base_seeds = list(p.all_seeds)
        p._infinite_base_subseeds = list(p.all_subseeds)
        p._infinite_pending_groups = []
        p._infinite_cycle = 0
    _split_batches_for_extra_networks(p)
    _bulk_microbatch(p)
    batch_plan = getattr(p, "_extra_network_batch_plan", None)
    original_batch_size = getattr(p, "_extra_network_original_batch_size", p.batch_size)
    original_n_iter = getattr(p, "_extra_network_original_n_iter", p.n_iter)
    grid_requested_images = requested_images(original_batch_size, original_n_iter, batch_plan)
    from modules import progress
    from modules.generation.outputs.completed_gallery import gallery as completed_gallery
    selected_script = p.script_args.get(0, 0) if isinstance(p.script_args, dict) else (p.script_args[0] if p.script_args else 0)
    stream_completed = (
        getattr(opts, "forge_show_completed_images", True) and not opts.do_not_show_images
        and not p.is_api and not selected_script and not _is_video
        and not getattr(p, "txt2img_upscale", False)
        and not p._retain_all_pixels
        and (p.scripts is None or not scripts_require_latents(p.scripts, p.script_args, "requires_all_results"))
        and completed_gallery.enable(progress.current_task, grid_requested_images, p.infinite_generation)
    )
    # The normal completed ledger avoids duplicate encoding. Keep the
    # bounded native preview available if publishing the latest result fails.
    preview_fallback = (
        progress.current_recovery_owner is not None and not p.is_api
        and not _is_video and not opts.do_not_show_images
        and opts.live_previews_enable
    )
    # Haoming normally shows native sampling/completed previews, even
    # when the retained ledger publishes the same completed image. The
    # ledger is needed independently to recover missed mobile batches.
    preview_completed = preview_fallback and (not stream_completed or
        getattr(opts, "forge_live_gallery_mode", "haoming") == "haoming")
    grouped_img2img = isinstance(p, StableDiffusionProcessingImg2Img) and (batch_plan is not None or p.infinite_generation)
    if grouped_img2img:
        if _is_video or args.dynamic_args.pid or getattr(p, "init_latent", None) is not None:
            raise ValueError("Regrouped img2img requires standard image inputs, not video, PiD, or precomputed latents.")
        source_images = list(p.init_images or ())
        grouped_inputs.source_indices([], original_batch_size, len(source_images))
        initial_geometry = (p.width, p.height, p.inpaint_full_res)
        if p.image_mask is not None and len({image.size for image in source_images}) > 1:
            raise ValueError("Grouped inpainting source images must have identical sizes.")
    infotexts = []
    output_images = []
    from modules.generation.batch.batch_resources import trim_saved_prefix, grid_pages, image_bytes, flush_saves
    gallery_budget = 0
    grid_budget = 0
    gallery_omitted = 0
    gallery_kept = 0
    plain_bulk = _bulk_plain_txt2img(p, "requires_all_results")
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend import memory_management
    from modules.generation.outputs.gallery_storage import compact_saved_samples, materialize_saved_samples
    from modules.runtime.memory.memory_admission import script_callbacks_safe
    from modules.paths_internal import extensions_builtin_dir
    file_gallery = (
        single_gpu_flag("memory_safeguards") and getattr(p, "_forge_native_ui_request", False)
        and not p.is_api and progress.current_recovery_owner is not None
        and images.save_image is images._NATIVE_SAVE_IMAGE
        and _bulk_plain_txt2img(p, "requires_all_results", require_bulk=False, allow_krea_gallery=True)
        and not getattr(p, "is_xyz_pass", False)
        and p.save_samples() and not opts.return_mask and not opts.return_mask_composite
        and not getattr(opts, "forge_bulk_gallery_mib", 0)
        and str(opts.samples_format).lower() == "png"
        and (opts.save_images_add_number or getattr(opts, "save_images_replace_action", "Override") != "Override")
        and not any(script_callbacks.callback_map.get(name) for name in
                    ("callbacks_before_image_saved", "callbacks_image_saved", "callbacks_image_grid"))
        and script_callbacks_safe(p.scripts, p.script_args, ("postprocess",), extensions_builtin_dir)
        and (grid_requested_images >= 8 or memory_management.host_pressure_level() > 0)
        and (p.do_not_save_grid or not (opts.return_grid or opts.grid_save)
             or skip_automatic_grid(getattr(opts, "forge_skip_grid_at_image_count", DEFAULT_THRESHOLD),
                                    requested = grid_requested_images, completed=0,
                                    preserve = p.scripts is not None and scripts_require_latents(
                                        p.scripts, p.script_args, "requires_image_grid")))
    )
    gallery_compacted = 0
    compacted_through = 0
    if (plain_bulk and batch_plan is None and not p.is_api and p.save_samples()
            and not opts.return_mask and not opts.return_mask_composite):
        gallery_budget = max(0, int(getattr(opts, "forge_bulk_gallery_mib", 0))) * 1024**2
    if plain_bulk and not p.is_api and not script_callbacks.callback_map.get("callbacks_image_grid"):
        grid_budget = max(0, int(getattr(opts, "forge_bulk_grid_mib", 0))) * 1024**2
    # File-backed retention requires a confirmed synchronous, unique save.
    async_save = (not file_gallery and plain_bulk and getattr(opts, "forge_bulk_async_save", False)
                  and (p.scripts is None or not scripts_require_latents(p.scripts, p.script_args, "requires_sync_image_saves")))
    last_completed = None
    output_order_records = []
    infotext_order_records = []
    latent_order_records = []
    pixel_order_records = []
    with torch.inference_mode():
        with devices.autocast():
            if not grouped_img2img:
                with phase("request/latent and sampler init"):
                    p.init(p.all_prompts, p.all_seeds, p.all_subseeds)

            # for OSX, loading the model during sampling changes the generated picture, so it is loaded here
            if shared.opts.live_previews_enable and opts.show_progress_type == "Approx NN":
                sd_vae_approx.model()

            sd_unet.apply_unet()

        if state.job_count == -1 and not p.infinite_generation:
            state.job_count = p.n_iter

        skipped_indices = set()
        # Do not share speculative conditioning with reordered/microbatched,
        # infinite or grouped-image execution.
        group_size = conditioning_batch.group_size(p) if batch_plan is None and not grouped_img2img else 1
        group = conditioning_group if group_size > 1 else None
        batch_iterator = itertools.count() if p.infinite_generation else range(p.n_iter)
        for n in batch_iterator:
            p.iteration = n
            if state.interrupted or state.stopping_generation:
                break
            # Track actual processing batches independently of the legacy
            # sampler-pass counter (hires fix increments that twice).
            hires = bool(getattr(p, "enable_hr", False))
            skipped_first = hires and getattr(p, "firstpass_image", None) is not None
            state.forge_batch_progress = (n + 1, None if p.infinite_generation else p.n_iter,
                                          state.job_no + int(skipped_first), 2 if hires and not skipped_first else 1)
            if n and not p._retain_all_pixels:
                p.pixels_after_sampling.clear()

            if p.infinite_generation:
                state.infinite_batch = n + 1
                if n:
                    # The previous completed result stays committed until a new batch succeeds.
                    output_images.clear()
                    infotexts.clear()
                    p.extra_result_images.clear()
                    p.latents_after_sampling.clear()
                    p.pixels_after_sampling.clear()

            if state.skipped:
                state.skipped = False

            if state.interrupted or state.stopping_generation:
                break

            if not getattr(p, "txt2img_upscale", False) or p.hr_checkpoint_name is None:
                # hiresfix quickbutton may not need reload of firstpass model
                sd_models.forge_model_reload()  # model can be changed for example by refiner, hiresfix

            if p.infinite_generation and n:
                if p._infinite_pending_groups:
                    _take_infinite_group(p)
                else:
                    _refresh_infinite_batch(p)

            lora_schedule.begin_activation(p, (), online=args.dynamic_args.online_lora)
            p.sd_model.forge_objects = p.sd_model.forge_objects_original.shallow_copy()
            if batch_plan is not None:
                batch_indices = batch_plan[n]
                p._current_batch_indices = batch_indices
                p.batch_size = len(batch_indices)
                p.prompts = [p.all_prompts[index] for index in batch_indices]
                p.negative_prompts = [p.all_negative_prompts[index] for index in batch_indices]
                p.seeds = [p.all_seeds[index] for index in batch_indices]
                p.subseeds = [p.all_subseeds[index] for index in batch_indices]
            else:
                p._current_batch_indices = None
                batch_start = 0 if p.infinite_generation else n * p.batch_size
                batch_end = batch_start + p.batch_size
                batch_indices = list(range(batch_start, min(batch_end, len(p.all_prompts))))
                p.prompts = p.all_prompts[batch_start:batch_end]
                p.negative_prompts = p.all_negative_prompts[batch_start:batch_end]
                p.seeds = p.all_seeds[batch_start:batch_end]
                p.subseeds = p.all_subseeds[batch_start:batch_end]

            if not p.prompts:
                break
            if grouped_img2img:
                # Encode only the source slots selected for this LoRA group.
                # A new group must not reuse the preceding group's masks/latents.
                indices = (getattr(p, "_infinite_source_indices", None) or batch_indices) if p.infinite_generation else batch_indices
                p.batch_size = len(p.prompts)
                p.width, p.height, p.inpaint_full_res = initial_geometry
                p.init_latent = p.image_conditioning = None
                p.mask = p.nmask = p.mask_for_overlay = None
                p.overlay_images = p.color_corrections = p.paste_to = None
                with grouped_inputs.group_sources(p, source_images, original_batch_size, indices), devices.autocast():
                    p.init(p.prompts, p.seeds, p.subseeds)

            if args.dynamic_args.pid:
                _shape = (3, p.height, p.width)
            else:
                latent_channels = shared.sd_model.forge_objects.vae.latent_channels
                _shape = (latent_channels, _times, p.height // opt_f, p.width // opt_f) if shared.sd_model.is_wan else (latent_channels, p.height // opt_f, p.width // opt_f)

            p.rng = rng.ImageRNG(_shape, p.seeds, subseeds=p.subseeds, subseed_strength=p.subseed_strength, seed_resize_from_h=p.seed_resize_from_h, seed_resize_from_w=p.seed_resize_from_w)

            if p.scripts is not None:
                p.scripts.before_process_batch(p, batch_number=n, prompts=p.prompts, seeds=p.seeds, subseeds=p.subseeds)

            if len(p.prompts) == 0:
                break

            batch_prompts = list(p.prompts)
            _check_randomized_adapter_batch(p, batch_prompts)
            p.parse_extra_network_prompts()
            parsed_batch_prompts = list(p.prompts)

            if not p.disable_extra_networks:
                with phase("request/extra networks and LoRA"):
                    extra_networks.activate(p, p.extra_network_data)

            p.sd_model.forge_objects = p.sd_model.forge_objects_after_applying_lora.shallow_copy()

            if p.scripts is not None:
                p.scripts.process_batch(p, batch_number=n, prompts=p.prompts, seeds=p.seeds, subseeds=p.subseeds)

            # Freeze the per-image text actually going into conditioning.
            # Preserve extra-network tags when the callback did not change
            # the parsed prompt; never substitute the original template.
            batch_prompts = forge_prompt_metadata.effective_batch(
                batch_prompts, parsed_batch_prompts, p.prompts)
            batch_negative_prompts = list(p.negative_prompts)
            forge_prompt_metadata.record_batch(p, batch_indices, batch_prompts, batch_negative_prompts)
            info_prompts, info_negative_prompts = batch_prompts, batch_negative_prompts
            if not p.infinite_generation and opts.save_prompt_comments:
                info_prompts = forge_prompt_metadata.matching_comments(
                    p, "prompts", batch_indices, batch_prompts)
                info_negative_prompts = forge_prompt_metadata.matching_comments(
                    p, "negative_prompts", batch_indices, batch_negative_prompts)

            with phase("request/conditioning"):
                if conditioning_group is None and group_size > 1 and p.n_iter > 1 and n % group_size == 0:
                    upcoming = range(n + 1, min(n + group_size, p.n_iter))
                    group = conditioning_batch.ConditioningBatch((p, i) for i in upcoming) if upcoming else None
                if group is None:
                    p.setup_conds()
                else:
                    group.setup_conds(p)
            if state.interrupted:
                break
            if state.skipped:
                if not p.infinite_generation and batch_plan is None:
                    skipped_indices.update(batch_indices)
                state.current_latent = None
                state.nextjob()
                if getattr(p, "enable_hr", False):
                    state.nextjob()
                continue
            if n == 0:
                _bulk_keep_models(p, _shape)
            p.extra_generation_params.update(p.sd_model.extra_generation_params)

            for comment in p.sd_model.comments:
                p.comment(comment)

            if p.infinite_generation:
                shared.state.job = f"Infinite generation - batch {n+1}"
            elif p.n_iter > 1:
                shared.state.job = f"Batch {n+1} out of {p.n_iter}"

            sigmas_backup = None
            try:
                if (opts.sd_noise_schedule == "Zero Terminal SNR" or getattr(p.sd_model.model_config, "ztsnr", False)) and p is not None:
                    p.extra_generation_params["Noise Schedule"] = "Zero Terminal SNR"
                    predictor = p.sd_model.forge_objects.unet.model.predictor
                    sigmas_backup = predictor.sigmas
                    predictor.set_sigmas(rescale_zero_terminal_snr_sigmas(sigmas_backup))

                from backend.sampling.krea_cache import sampling_krea_cache_scope
                from backend.sampling.invariant_cache import sampling_invariant_scope
                from backend.args import args as backend_args
                from backend.performance.performance_profile import component_scope, feature_value, patcher_execution_mode

                unet_patcher = getattr(getattr(p.sd_model, "forge_objects", None), "unet", None)
                model = getattr(unet_patcher, "model", None)
                cache_namespace = (
                    id(model),
                    id(unet_patcher),
                    getattr(unet_patcher, "patches_uuid", None),
                )
                position_embedder = getattr(getattr(model, "diffusion_model", None), "pe_embedder", None)
                mode = patcher_execution_mode(unet_patcher, preparing=True)
                with component_scope(getattr(unet_patcher, "load_device", None), "denoiser", mode):
                    invariant_bytes = feature_value(backend_args, "invariant_cache_mib", 0) * 1024 * 1024
                    adaptive_adapters = bool(invariant_bytes and feature_value(backend_args, "activation_space_lora")
                            and (getattr(unet_patcher, "patches", None) or getattr(unet_patcher, "weight_wrapper_patches", None)))
                    adapter_reserve = invariant_bytes // 2 if adaptive_adapters else 0
                    with sampling_krea_cache_scope(cache_namespace, position_embedder=position_embedder), sampling_invariant_scope(
                            invariant_bytes, adapter_reserve=adapter_reserve, adaptive_adapters=adaptive_adapters):
                        samples_ddim = p.sample(conditioning=p.c, unconditional_conditioning=p.uc, seeds=p.seeds, subseeds=p.subseeds, subseed_strength=p.subseed_strength, prompts=p.prompts)

                for sample_index, x_sample in enumerate(samples_ddim):
                    p.latents_after_sampling.append(x_sample)
                    if batch_plan is not None and p._retain_all_latents:
                        original_index = batch_indices[min(sample_index, len(batch_indices) - 1)]
                        latent_order_records.append((original_index, len(latent_order_records), x_sample))
            finally:
                if sigmas_backup is not None:
                    predictor.set_sigmas(sigmas_backup)

            if p.scripts is not None:
                ps = scripts.PostSampleArgs(samples_ddim)
                p.scripts.post_sample(p, ps)
                samples_ddim = ps.samples
                del ps  # Do not retain this batch through the next sampling call.

            from modules.generation import video_output
            dedicated_output = _is_video and video_request is not None and video_output.direct_output_allowed(p)

            def finish_video_output(path, text):
                # Video page consumes the movie, not an image gallery.
                p.latents_after_sampling.clear()
                p.pixels_after_sampling.clear()
                infotexts.append(text)
                if n == 0 and not cmd_opts.no_prompt_history:
                    with open(os.path.join(paths.data_path, "params.txt"), "w", encoding="utf8") as file:
                        file.write(text)
                state.nextjob()

            if dedicated_output:
                p.prompts = list(batch_prompts)
                p.negative_prompts = list(batch_negative_prompts)
                text = create_infotext(p, info_prompts, p.seeds, p.subseeds,
                                       use_main_prompt=True, index=0, all_negative_prompts=info_negative_prompts)
                try:
                    video_output.check_active()
                    video_path = video_output.try_causal_output(p, samples_ddim, text)
                except video_output.VideoInterrupted:
                    video_path = None
                    break
                if video_path is not None:
                    del samples_ddim
                    finish_video_output(video_path, text)
                    devices.torch_gc(force=False)
                    continue

            direct_pixels = False
            if getattr(samples_ddim, "already_decoded", False):
                x_samples_ddim = samples_ddim
            else:
                if opts.sd_vae_decode_method != "Full":
                    p.extra_generation_params["VAE Decoder"] = opts.sd_vae_decode_method
                if (getattr(backend_args, "vae_direct_pixels", False)
                        and opts.sd_vae_decode_method == "Full"
                        and not (state.interrupted or state.skipped or state.stopping_generation)
                        and not any(getattr(backend_args, key, None) is not None for key in
                                    ("multi_gpu_devices", "parallel_cfg", "parallel_batch"))):
                    from backend.diffusion_engine.base import ForgeDiffusionEngine
                    from backend.patcher.vae import VAE
                    direct_pixels = can_decode_direct_pixels(p.sd_model, samples_ddim, ForgeDiffusionEngine, VAE)
                if direct_pixels:
                    with record_region("forge::vae_direct_pixels"):
                        x_samples_ddim = p.sd_model.decode_first_stage_pixels(samples_ddim, output_device=devices.cpu)
                else:
                    x_samples_ddim = decode_latent_batch(p.sd_model, samples_ddim, target_device=devices.cpu, check_for_nans=True, as_tensor=True)

            if not isinstance(x_samples_ddim, torch.Tensor):
                x_samples_ddim = torch.stack(x_samples_ddim)
            x_samples_ddim = x_samples_ddim.float()
            if (
                isinstance(samples_ddim, torch.Tensor)
                and x_samples_ddim.device == samples_ddim.device
                and x_samples_ddim.untyped_storage().data_ptr() == samples_ddim.untyped_storage().data_ptr()
            ):
                # Passthrough decoders and views must not mutate retained samples.
                x_samples_ddim = x_samples_ddim.clone()
            with record_region("forge::cpu_pixel_normalization"):
                if not direct_pixels:
                    x_samples_ddim.add_(1.0).mul_(0.5)
                x_samples_ddim.clamp_(0.0, 1.0)

            if len(x_samples_ddim.shape) == 5:
                x_samples_ddim = x_samples_ddim.reshape(-1, *x_samples_ddim.shape[-3:])

            del samples_ddim

            devices.test_for_nans(x_samples_ddim)
            devices.torch_gc(force=False)

            if dedicated_output:
                try:
                    # Tiled/custom VAE fallback still streams normalized
                    # CPU frames without building a second RGB/PIL gallery.
                    video_path = video_output.save_normalized(p, x_samples_ddim, text)
                except video_output.VideoInterrupted:
                    video_path = None
                    break
                del x_samples_ddim
                finish_video_output(video_path, text)
                continue

            state.nextjob()

            if p.scripts is not None:
                p.scripts.postprocess_batch(p, x_samples_ddim, batch_number=n)

            # Do not reconstruct the batch from an earlier global template.
            # Keep the sampled prompt snapshot separate from mutable hooks.
            p.prompts = list(batch_prompts)
            p.negative_prompts = list(batch_negative_prompts)
            if p.scripts is not None:
                batch_params = scripts.PostprocessBatchListArgs(list(x_samples_ddim))
                p.scripts.postprocess_batch_list(p, batch_params, batch_number=n)
                x_samples_ddim = batch_params.images

            def infotext(index=0, use_main_prompt=False):
                return create_infotext(p, info_prompts, p.seeds, p.subseeds,
                    use_main_prompt = use_main_prompt, index=index,
                    all_negative_prompts = info_negative_prompts)

            save_samples = p.save_samples(is_video=_is_video)
            completed_batch = [] if stream_completed else None
            last_completed_image = None
            if _is_video:
                frames = []

            for i, x_sample in enumerate(x_samples_ddim):
                p.batch_index = i
                sample_index = 0 if video_request is not None and _is_video else i // _times if _is_video else i
                original_index = batch_indices[min(sample_index, len(batch_indices) - 1)]
                script_image_index = original_index if batch_plan is not None else i + p.iteration * p.batch_size
                p._current_output_index = original_index if batch_plan is not None else None
                prompt_index = min(sample_index, len(batch_prompts) - 1)
                image_prompt = info_prompts[prompt_index]
                output_start = len(output_images)
                x_sample = x_sample.cpu().numpy()
                if x_sample.ndim != 3 or x_sample.shape[0] not in (1, 3, 4):
                    raise RuntimeError(
                        f"Decoded image has invalid shape {tuple(x_sample.shape)}; "
                        "the selected VAE/model did not return an RGB/RGBA image."
                    )
                with record_region("forge::cpu_pixel_uint8"):
                    if getattr(backend_args, "fast_image_postprocess", False):
                        x_sample = chw_to_uint8(x_sample)
                    else:
                        if x_sample.shape[0] == 1:
                            x_sample = np.repeat(x_sample, 3, axis=0)
                        x_sample = 255.0 * np.moveaxis(x_sample, 0, 2)
                        x_sample = x_sample.astype(np.uint8)
                if _is_video:
                    frames.append(x_sample)

                if p.restore_faces:
                    if save_samples and opts.save_images_before_face_restoration:
                        images.save_image(Image.fromarray(x_sample), p.outpath_samples, "", p.seeds[sample_index], image_prompt, opts.samples_format, info=infotext(sample_index), p=p, suffix="-before-face-restoration")

                    devices.torch_gc()

                    x_sample = modules.face_restoration.restore_faces(x_sample)
                    devices.torch_gc()

                image = Image.fromarray(x_sample)

                if p.scripts is not None:
                    pp = scripts.PostprocessImageArgs(image, script_image_index)
                    p.scripts.postprocess_image(p, pp)
                    image = pp.image

                mask_for_overlay = getattr(p, "mask_for_overlay", None)

                if not shared.opts.overlay_inpaint:
                    overlay_image = None
                elif getattr(p, "overlay_images", None) is not None and i < len(p.overlay_images):
                    overlay_image = p.overlay_images[i]
                else:
                    overlay_image = None

                if p.scripts is not None:
                    ppmo = scripts.PostProcessMaskOverlayArgs(i, mask_for_overlay, overlay_image)
                    p.scripts.postprocess_maskoverlay(p, ppmo)
                    mask_for_overlay, overlay_image = ppmo.mask_for_overlay, ppmo.overlay_image

                if p.color_corrections is not None and i < len(p.color_corrections):
                    if save_samples and opts.save_images_before_color_correction:
                        image_without_cc, _ = apply_overlay(image, p.paste_to, overlay_image)
                        images.save_image(image_without_cc, p.outpath_samples, "", p.seeds[sample_index], image_prompt, opts.samples_format, info=infotext(sample_index), p=p, suffix="-before-color-correction")
                    image = apply_color_correction(p.color_corrections[i], image)

                # If the intention is to show the output from the model
                # that is being composited over the original image,
                # we need to keep the original image around
                # and use it in the composite step.
                image, original_denoised_image = apply_overlay(image, p.paste_to, overlay_image)

                p.pixels_after_sampling.append(image)
                if batch_plan is not None and p._retain_all_pixels:
                    pixel_order_records.append((original_index, len(pixel_order_records), image))

                pp = scripts.PostprocessImageArgs(image, script_image_index)
                if p.scripts is not None:
                    p.scripts.postprocess_image_after_composite(p, pp)
                    image = pp.image

                text = pp.infotext or infotext(sample_index)
                if save_samples:
                    if async_save:
                        images.save_image(image, p.outpath_samples, "", p.seeds[sample_index], image_prompt, opts.samples_format, info=text, p=p, suffix=pp.suffix, allow_async=True)
                    else:
                        images.save_image(image, p.outpath_samples, "", p.seeds[sample_index], image_prompt, opts.samples_format, info=text, p=p, suffix=pp.suffix,
                                          **({"retained_gallery": output_images} if file_gallery else {}))

                # Legacy save hooks can mutate generation metadata. Retain
                # their post-save infotext semantics; reuse only the native
                # callback-free result.
                if pp.infotext is None and save_samples and (images.save_image is not images._NATIVE_SAVE_IMAGE
                        or script_callbacks.callback_map.get("callbacks_before_image_saved")
                        or script_callbacks.callback_map.get("callbacks_image_saved")):
                    text = infotext(sample_index)
                infotexts.append(text)
                if batch_plan is not None:
                    infotext_order_records.append((original_index, len(infotext_order_records), text))
                if opts.enable_pnginfo:
                    image.info["parameters"] = text
                output_images.append(image)
                if preview_completed:
                    last_completed_image = image
                if completed_batch is not None:
                    completed_batch.append((image, p.seeds[sample_index], text))

                if mask_for_overlay is not None:
                    if opts.return_mask or opts.save_mask:
                        image_mask = mask_for_overlay.convert("RGB")
                        if save_samples and opts.save_mask:
                            images.save_image(image_mask, p.outpath_samples, "", p.seeds[sample_index], image_prompt, opts.samples_format, info=infotext(sample_index), p=p, suffix="-mask")
                        if opts.return_mask:
                            image_mask._forge_auxiliary = True
                            output_images.append(image_mask)

                    if opts.return_mask_composite or opts.save_mask_composite:
                        image_mask_composite = Image.composite(original_denoised_image.convert("RGBA").convert("RGBa"), Image.new("RGBa", original_denoised_image.size), images.resize_image(2, mask_for_overlay, *original_denoised_image.size).convert("L")).convert("RGBA")
                        if save_samples and opts.save_mask_composite:
                            images.save_image(image_mask_composite, p.outpath_samples, "", p.seeds[sample_index], image_prompt, opts.samples_format, info=infotext(sample_index), p=p, suffix="-mask-composite")
                        if opts.return_mask_composite:
                            image_mask_composite._forge_auxiliary = True
                            output_images.append(image_mask_composite)

                # Every gallery image, including returned masks, needs an infotext.
                for _ in range(len(output_images) - output_start - 1):
                    infotexts.append(text)
                    if batch_plan is not None:
                        infotext_order_records.append((original_index, len(infotext_order_records), text))

                if batch_plan is not None:
                    output_order_records.append((original_index, len(output_order_records), output_start, len(output_images)))

            p._current_output_index = None

            if completed_batch is not None:
                # Publish only after all per-image postprocessing and saving.
                # Drain async saves so the ledger can keep file references.
                if completed_batch and not state.interrupted and not state.skipped:
                    if async_save:
                        flush_saves()
                    published = False
                    for completed_image, completed_seed, completed_text in completed_batch:
                        try:
                            published = completed_gallery.publish(progress.current_task, completed_image, completed_seed, completed_text)
                        except Exception:
                            published = False
                            logger.warning("Unable to publish completed image", exc_info=True)
                    if not published and preview_fallback:
                        last_completed_image = completed_batch[-1][0]
                completed_batch.clear()

            # Expose a bounded completed preview for Haoming, or when
            # ledger publication failed. Forge mode uses the ledger itself.
            if last_completed_image is not None and not state.interrupted and not state.skipped:
                try:
                    preview = last_completed_image.copy()
                    preview.thumbnail((1024, 1024), Image.Resampling.BILINEAR)
                    state.assign_current_image(preview)
                except Exception:
                    logger.warning("Unable to update completed batch preview", exc_info=True)
            last_completed_image = None

            if file_gallery:
                if async_save:
                    flush_saves()
                gallery_compacted += compact_saved_samples(output_images, min(compacted_through, len(output_images)))
                compacted_through = len(output_images)

            if not save_samples or state.interrupted or state.skipped:
                if gallery_omitted:
                    # Preserve incomplete results without changing the gallery prefix.
                    p.extra_result_images.extend(output_images[gallery_kept:])
                    del output_images[gallery_kept:]
                    del infotexts[gallery_kept:]
                else:
                    # Never trim a prefix that could contain unsaved results.
                    gallery_budget = 0
            if save_samples and not state.interrupted and not state.skipped:
                if gallery_budget:
                    if gallery_omitted:
                        gallery_omitted += len(output_images) - gallery_kept
                        del output_images[gallery_kept:]
                        del infotexts[gallery_kept:]
                    else:
                        gallery_omitted += trim_saved_prefix(output_images, infotexts, gallery_budget)
                        gallery_kept = len(output_images)

            if _is_video:
                if video_request is None:
                    video_path = images.save_video(p, frames, info=infotext(use_main_prompt=True))
                elif (not state.interrupted and not state.skipped and not state.stopping_generation
                      and len(frames) == p.batch_size):
                    sink = getattr(video_request, "frame_sink", None)
                    if sink is not None:
                        sink(iter(frames))
                        video_path = "progressive-section"
                    else:
                        video_path = images.save_video(p, frames, fps=video_request.fps, info=infotext(use_main_prompt=True))
                del frames

            del x_samples_ddim

            if not p._retain_all_latents:
                p.latents_after_sampling.clear()

            devices.torch_gc(force=False)

            if p.infinite_generation and output_images and not state.interrupted and not state.skipped:
                last_completed = inf.capture_completed(p, output_images, infotexts, video_path)

            if n == 0 and not cmd_opts.no_prompt_history:
                with open(os.path.join(paths.data_path, "params.txt"), "w", encoding="utf8") as file:
                    processed = Processed(p, [])
                    file.write(processed.infotext(p, 0))

        if p.infinite_generation:
            if last_completed is not None:
                output_images, infotexts, video_path = inf.restore_completed(p, last_completed)
            elif state.interrupted or state.skipped:
                # An incomplete first batch is not a committed result.
                output_images.clear()
                infotexts.clear()
                p.extra_result_images.clear()
                p.pixels_after_sampling.clear()
                video_path = None

        if batch_plan is not None:
            output_images, infotexts = batch_planning.restore_grouped_output_order(output_images, output_order_records, infotext_order_records)
            p.batch_size = original_batch_size
            p.n_iter = original_n_iter
            generated_indices = {record[0] for record in output_order_records}
            completed = len(generated_indices) >= len(p.all_prompts)
            state_index = len(p.all_prompts) - 1 if completed and p.all_prompts else (output_order_records[-1][0] if output_order_records else 0)
            p.iteration = state_index // original_batch_size
            last_batch_start = p.iteration * original_batch_size
            last_batch_end = last_batch_start + original_batch_size
            p.prompts = p.all_prompts[last_batch_start:last_batch_end]
            p.negative_prompts = p.all_negative_prompts[last_batch_start:last_batch_end]
            p.seeds = p.all_seeds[last_batch_start:last_batch_end]
            p.subseeds = p.all_subseeds[last_batch_start:last_batch_end]
            if p._retain_all_latents:
                p.latents_after_sampling[:] = [latent for _, _, latent in sorted(latent_order_records)]
            if p._retain_all_pixels:
                p.pixels_after_sampling[:] = [pixel for _, _, pixel in sorted(pixel_order_records)]
            p._current_batch_indices = None
            p._current_output_index = None

        if skipped_indices and output_images and batch_plan is None and not p.infinite_generation:
            for attr in ("all_prompts", "all_negative_prompts", "all_seeds", "all_subseeds",
                         "_all_prompts_c", "_all_negative_prompts_c",
                         "_all_prompts_stripped_c", "_all_negative_prompts_stripped_c"):
                values = getattr(p, attr, None)
                if isinstance(values, list):
                    setattr(p, attr, [v for i, v in enumerate(values) if i not in skipped_indices])
            if p.all_prompts:
                p.main_prompt, p.main_negative_prompt = p.all_prompts[0], p.all_negative_prompts[0]

        if not infotexts:
            infotexts.append(Processed(p, []).infotext(p, 0))

        p.color_corrections = None

        flush_saves()
        if gallery_omitted:
            p.comment(f"Bulk gallery limit omitted {gallery_omitted} saved images; files remain on disk.")
        index_of_first_image = 0
        unwanted_grid_because_of_img_count = len(output_images) < 2 and opts.grid_only_if_multiple
        selected_script = p.script_args.get(0, 0) if isinstance(p.script_args, dict) else (p.script_args[0] if p.script_args else 0)
        preserve_grid = (p.is_api or bool(selected_script) or getattr(p, "is_xyz_pass", False)
                         or (p.scripts is not None and scripts_require_latents(p.scripts, p.script_args, "requires_image_grid")))
        skip_bulk_grid = skip_automatic_grid(
            getattr(opts, "forge_skip_grid_at_image_count", DEFAULT_THRESHOLD),
            requested = grid_requested_images,
            completed = completed_images(output_images, gallery_omitted),
            infinite = p.infinite_generation,
            preserve = preserve_grid,
        )
        if (output_images and (opts.return_grid or opts.grid_save) and not p.do_not_save_grid
                and not unwanted_grid_because_of_img_count and not skip_bulk_grid):
            # If a late setting requires a grid, preserve the PIL contract.
            if file_gallery:
                output_images = materialize_saved_samples(output_images)
            pages = grid_pages(output_images, grid_budget) if grid_budget else (output_images,)
            grids = []
            returned_bytes = 0
            text = infotexts[0]
            for page_index, page in enumerate(pages):
                if len(page) < 2 and opts.grid_only_if_multiple:
                    continue
                grid = (images.image_grid(page, original_batch_size, max_bytes=grid_budget)
                        if grid_budget else images.image_grid(page, original_batch_size))
                if grid is None:
                    logger.warning("Skipping grid page exceeding configured memory budget")
                    continue
                if opts.return_grid and (not grid_budget or returned_bytes + image_bytes(grid) <= grid_budget):
                    if opts.enable_pnginfo:
                        grid.info["parameters"] = text
                    grids.append(grid)
                    returned_bytes += image_bytes(grid)
                if opts.grid_save:
                    # The saved grid and returned grid share the first image's
                    # resolved metadata, rather than the final batch's template.
                    grid_info = text
                    images.save_image(grid, p.outpath_grids, "grid", p.all_seeds[0], p.all_prompts[0], opts.grid_format, info=grid_info, short_filename=not opts.grid_extended_filename, p=p, grid=True, suffix=f"-page-{page_index + 1:04d}" if grid_budget and len(page) < len(output_images) else "")
            if grids:
                output_images[:0] = grids
                infotexts[:0] = [text] * len(grids)
                index_of_first_image = len(grids)

    if not p.disable_extra_networks and p.extra_network_data:
        extra_networks.deactivate(p, p.extra_network_data)

    # The outer private UI job still performs its authoritative cleanup.
    # Only skip this duplicate trim for an admitted CPU-only postprocess.
    reuse_cache = (file_gallery and single_gpu_flag("experimental_memory_optimizations")
                   and not state.interrupted and not state.skipped
                   and devices.torch_gc is devices._NATIVE_TORCH_GC
                   and script_callbacks_safe(p.scripts, p.script_args, ("postprocess",), extensions_builtin_dir)
                   and not memory_management.host_pressure_level()
                   and memory_management.get_free_memory() >= memory_management.minimum_inference_memory() + 256 * 1024**2)
    if (not reuse_cache and getattr(opts, "forge_reuse_job_allocator", False)
            and getattr(p, "_forge_native_ui_request", False) and not p.is_api
            and progress.current_recovery_owner is not None and not state.interrupted and not state.skipped
            and _bulk_plain_txt2img(p, "requires_all_results", require_bulk=False, allow_krea_gallery=True)
            and script_callbacks_safe(p.scripts, p.script_args, ("postprocess",), extensions_builtin_dir)):
        from modules.shared_state import State, _NATIVE_STATE_END

        reuse_cache = (type(state) is State and getattr(state.end, "__func__", None) is _NATIVE_STATE_END
                       and devices.can_reuse_job_allocator())
    if reuse_cache:
        devices.torch_gc(force=False)
    else:
        devices.torch_gc()

    res = Processed(
        p,
        images_list=output_images,
        seed=p.all_seeds[0],
        info=infotexts[0],
        subseed = p.all_subseeds[0],
        index_of_first_image = index_of_first_image,
        infotexts = infotexts,
        extra_images_list = p.extra_result_images,
    )

    if batch_plan is not None and output_order_records:
        # On interruption, group order may have skipped original slots.
        actual_indices = [record[0] for record in sorted(output_order_records)]
        res.all_prompts = [p.all_prompts[i] for i in actual_indices]
        res.all_negative_prompts = [p.all_negative_prompts[i] for i in actual_indices]
        res.all_seeds = [p.all_seeds[i] for i in actual_indices]
        res.all_subseeds = [p.all_subseeds[i] for i in actual_indices]
        res.seed, res.subseed = res.all_seeds[0], res.all_subseeds[0]
    res.video_path = video_path

    if file_gallery and gallery_compacted:
        logger.info("Retained %s completed saved samples as file references", gallery_compacted)
    if p.scripts is not None:
        if file_gallery and not script_callbacks_safe(p.scripts, p.script_args, ("postprocess",), extensions_builtin_dir):
            res.images = materialize_saved_samples(res.images)
            res.extra_images = materialize_saved_samples(res.extra_images)
        p.scripts.postprocess(p, res)

    return res


def process_extra_images(processed: Processed):
    """used by API processing functions to ensure extra images are PIL image objects"""
    extra_images = []
    for img in processed.extra_images:
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        if not isinstance(img, Image.Image):
            continue
        extra_images.append(img)
    processed.extra_images = extra_images


def old_hires_fix_first_pass_dimensions(width: int, height: int) -> tuple[int, int]:
    """old algorithm for auto-calculating first pass size"""

    desired_pixel_count = 512 * 512
    actual_pixel_count = width * height
    scale = math.sqrt(desired_pixel_count / actual_pixel_count)
    width = sRound(scale * width)
    height = sRound(scale * height)

    return width, height


@dataclass(repr=False)
class StableDiffusionProcessingTxt2Img(StableDiffusionProcessing):
    enable_hr: bool = False
    denoising_strength: float = 0.75
    firstphase_width: int = 0
    firstphase_height: int = 0
    hr_scale: float = 2.0
    hr_upscaler: str = None
    hr_second_pass_steps: int = 0
    hr_resize_x: int = 0
    hr_resize_y: int = 0
    hr_checkpoint_name: str = None
    hr_additional_modules: list = field(default=None)
    hr_sampler_name: str = None
    hr_scheduler: str = None
    hr_prompt: str = ""
    hr_negative_prompt: str = ""
    hr_cfg: float = 1.0
    hr_distilled_cfg: float = 3.5
    force_task_id: str = None

    cached_hr_uc = [None, None, None]
    cached_hr_c = [None, None, None]

    hr_checkpoint_info: dict = field(default=None, init=False)
    hr_upscale_to_x: int = field(default=0, init=False)
    hr_upscale_to_y: int = field(default=0, init=False)
    truncate_x: int = field(default=0, init=False)
    truncate_y: int = field(default=0, init=False)
    applied_old_hires_behavior_to: tuple = field(default=None, init=False)
    latent_scale_mode: dict = field(default=None, init=False)
    hr_c: tuple | None = field(default=None, init=False)
    hr_uc: tuple | None = field(default=None, init=False)
    all_hr_prompts: list = field(default=None, init=False)
    all_hr_negative_prompts: list = field(default=None, init=False)
    hr_prompts: list = field(default=None, init=False)
    hr_negative_prompts: list = field(default=None, init=False)
    hr_extra_network_data: list = field(default=None, init=False)

    def __post_init__(self):
        super().__post_init__()

        if self.firstphase_width != 0 or self.firstphase_height != 0:
            self.hr_upscale_to_x = self.width
            self.hr_upscale_to_y = self.height
            self.width = self.firstphase_width
            self.height = self.firstphase_height

        self.cached_hr_uc = StableDiffusionProcessingTxt2Img.cached_hr_uc
        self.cached_hr_c = StableDiffusionProcessingTxt2Img.cached_hr_c

    def calculate_target_resolution(self):
        if opts.use_old_hires_fix_width_height and self.applied_old_hires_behavior_to != (self.width, self.height):
            self.hr_resize_x = self.width
            self.hr_resize_y = self.height
            self.hr_upscale_to_x = self.width
            self.hr_upscale_to_y = self.height

            self.width, self.height = old_hires_fix_first_pass_dimensions(self.width, self.height)
            self.applied_old_hires_behavior_to = (self.width, self.height)

        if self.hr_resize_x == 0 and self.hr_resize_y == 0:
            self.extra_generation_params["Hires upscale"] = self.hr_scale
            self.hr_upscale_to_x = sRound(self.width * self.hr_scale)
            self.hr_upscale_to_y = sRound(self.height * self.hr_scale)
        else:
            if self.hr_resize_y == 0:
                self.hr_upscale_to_x = self.hr_resize_x
                self.hr_upscale_to_y = self.hr_resize_x * (self.height / self.width)
            elif self.hr_resize_x == 0:
                self.hr_upscale_to_x = self.hr_resize_y * (self.width / self.height)
                self.hr_upscale_to_y = self.hr_resize_y
            else:
                self.hr_upscale_to_x = self.hr_resize_x
                self.hr_upscale_to_y = self.hr_resize_y

            self.hr_upscale_to_x = sRound(self.hr_upscale_to_x)
            self.hr_upscale_to_y = sRound(self.hr_upscale_to_y)

            self.extra_generation_params["Hires resize"] = f"{self.hr_upscale_to_x}x{self.hr_upscale_to_y}"

    @staticmethod
    def get_hr_prompt(p, index, prompt_text, all_prompts=None, **kwargs):
        index = batch_planning.effective_prompt_index(p, index, all_prompts)
        hr_prompt = p.all_hr_prompts[index]
        return hr_prompt if hr_prompt != prompt_text else None

    @staticmethod
    def get_hr_negative_prompt(p, index, negative_prompt, all_prompts=None, **kwargs):
        index = batch_planning.effective_prompt_index(p, index, all_prompts)
        hr_negative_prompt = p.all_hr_negative_prompts[index]
        return hr_negative_prompt if hr_negative_prompt != negative_prompt else None

    def init(self, all_prompts, all_seeds, all_subseeds):
        if self.enable_hr:

            if self.hr_checkpoint_name and self.hr_checkpoint_name != "Use same checkpoint":
                self.hr_checkpoint_info = sd_models.get_closet_checkpoint_match(self.hr_checkpoint_name)
                if self.hr_checkpoint_info is None:
                    raise ValueError(f'Could not find checkpoint with name "{self.hr_checkpoint_name}"')

                self.extra_generation_params["Hires checkpoint"] = self.hr_checkpoint_info.short_title

            if isinstance(self.hr_additional_modules, list):
                if self.hr_additional_modules == []:
                    self.extra_generation_params["Hires Module 1"] = "Built-in"
                elif "Use same choices" in self.hr_additional_modules:
                    self.extra_generation_params["Hires Module 1"] = "Use same choices"
                else:
                    for i, m in enumerate(self.hr_additional_modules):
                        self.extra_generation_params[f"Hires Module {i+1}"] = os.path.splitext(os.path.basename(m))[0]

            if self.hr_scheduler is None:
                self.hr_scheduler = self.scheduler

            self.latent_scale_mode = shared.latent_upscale_modes.get(self.hr_upscaler, None) if self.hr_upscaler is not None else shared.latent_upscale_modes.get(shared.latent_upscale_default_mode, "nearest")
            if self.enable_hr and self.latent_scale_mode is None:
                if not any(x.name == self.hr_upscaler for x in shared.sd_upscalers):
                    raise ValueError(f'Could not find upscaler named "{self.hr_upscaler}"')

            self.calculate_target_resolution()

            if self.infinite_generation:
                return

            if not state.processing_has_refined_job_count:
                if state.job_count == -1:
                    state.job_count = self.n_iter
                if getattr(self, "txt2img_upscale", False):
                    total_steps = (self.hr_second_pass_steps or self.steps) * state.job_count
                else:
                    total_steps = (self.steps + (self.hr_second_pass_steps or self.steps)) * state.job_count
                shared.total_tqdm.updateTotal(total_steps)
                state.job_count = state.job_count * 2
                state.processing_has_refined_job_count = True

    def sample(self, conditioning, unconditional_conditioning, seeds, subseeds, subseed_strength, prompts):
        self.sampler = sd_samplers.create_sampler(self.sampler_name, self.sd_model)
        if (_shift := self.sd_model.set_shift(shift=self.distilled_cfg_scale)) is not None:
            self.extra_generation_params["Shift"] = round(_shift, 2)

        if self.firstpass_image is not None and self.enable_hr:
            # here we don't need to generate image, we just take self.firstpass_image and prepare it for hires fix

            if self.latent_scale_mode is None:
                image = np.array(self.firstpass_image).astype(np.float32) / 255.0 * 2.0 - 1.0
                image = np.moveaxis(image, 2, 0)

                samples = None
                decoded_samples = torch.asarray(np.expand_dims(image, 0))
                decoded_samples = torch.clamp((decoded_samples + 1.0) / 2.0, min=0.0, max=1.0)

            else:
                image = np.array(self.firstpass_image).astype(np.float32) / 255.0
                image = np.moveaxis(image, 2, 0)
                image = torch.from_numpy(np.expand_dims(image, axis=0))
                image = image.to(shared.device, dtype=torch.float32)

                if opts.sd_vae_encode_method != "Full":
                    self.extra_generation_params["VAE Encoder"] = opts.sd_vae_encode_method

                samples = images_tensor_to_samples(image, approximation_indexes.get(opts.sd_vae_encode_method), self.sd_model)
                self.sd_model.ini_latent = None  # Edit Model
                decoded_samples = None
                devices.torch_gc()

        else:
            # here we generate an image normally

            x = self.rng.next()
            if shared.sd_model.is_wan and args.dynamic_args.wan:  # enforce batch_size of 1
                x = x[0].unsqueeze(0)

            self.sd_model.forge_objects = self.sd_model.forge_objects_after_applying_lora.shallow_copy()
            apply_token_merging(self.sd_model, self.get_token_merging_ratio())

            if self.scripts is not None:
                self.scripts.process_before_every_sampling(self, x=x, noise=x, c=conditioning, uc=unconditional_conditioning)

            if self.modified_noise is not None:
                x = self.modified_noise
                self.modified_noise = None

            samples = self.sampler.sample(self, x, conditioning, unconditional_conditioning, image_conditioning=self.txt2img_image_conditioning(x))
            del x

            if not self.enable_hr:
                return samples

            devices.torch_gc()

            if self.latent_scale_mode is None:
                decoded_samples = decode_latent_batch(self.sd_model, samples, target_device=devices.cpu, check_for_nans=True)
                decoded_samples = torch.stack(decoded_samples).float()
                decoded_samples = torch.clamp((decoded_samples + 1.0) / 2.0, min=0.0, max=1.0)
            else:
                decoded_samples = None

        fp_checkpoint = getattr(shared.opts, "sd_model_checkpoint")
        fp_additional_modules = getattr(shared.opts, "forge_additional_modules")

        reload = False
        if "Use same choices" not in (getattr(self, "hr_additional_modules", []) or []):
            modules_changed = main_entry.modules_change(self.hr_additional_modules, preset=None, save=False, refresh=False)
            if modules_changed:
                reload = True

        if self.hr_checkpoint_name and self.hr_checkpoint_name != "Use same checkpoint":
            checkpoint_changed = main_entry.checkpoint_change(self.hr_checkpoint_name, preset=None, save=False, refresh=False)
            if checkpoint_changed:
                reload = True

        if reload:
            try:
                main_entry.refresh_model_loading_parameters()
                sd_models.forge_model_reload()
            finally:
                main_entry.modules_change(fp_additional_modules, preset=None, save=False, refresh=False)
                main_entry.checkpoint_change(fp_checkpoint, preset=None, save=False, refresh=False)
                main_entry.refresh_model_loading_parameters()

        return self.sample_hr_pass(samples, decoded_samples, seeds, subseeds, subseed_strength, prompts)

    def sample_hr_pass(self, samples, decoded_samples, seeds, subseeds, subseed_strength, prompts):
        if shared.state.interrupted:
            return samples

        devices.torch_gc()
        if (_shift := self.sd_model.set_shift(shift=self.hr_distilled_cfg)) is not None:
            self.extra_generation_params["Hires Shift"] = round(_shift, 2)

        if self.sd_model.use_distilled_cfg_scale:
            self.extra_generation_params["Hires Distilled CFG Scale"] = self.hr_distilled_cfg

        if self.hr_sampler_name is not None and self.hr_sampler_name != self.sampler_name:
            self.extra_generation_params["Hires sampler"] = self.hr_sampler_name
        if self.hr_scheduler is not None and self.hr_scheduler != self.scheduler:
            self.extra_generation_params["Hires schedule type"] = self.hr_scheduler
        if self.hr_upscaler is not None:
            self.extra_generation_params["Hires upscaler"] = self.hr_upscaler
        if self.hr_second_pass_steps:
            self.extra_generation_params["Hires steps"] = self.hr_second_pass_steps

        self.extra_generation_params["Denoising strength"] = self.denoising_strength
        self.extra_generation_params["Hires CFG Scale"] = self.hr_cfg

        self.extra_generation_params["Hires prompt"] = self.get_hr_prompt
        self.extra_generation_params["Hires negative prompt"] = self.get_hr_negative_prompt

        self.is_hr_pass = True
        target_width = self.hr_upscale_to_x
        target_height = self.hr_upscale_to_y

        def save_intermediate(image, index):
            """saves image before applying hires fix, if enabled in options; takes as an argument either an image or batch with latent space images"""

            if not self.save_samples() or not opts.save_images_before_highres_fix:
                return

            if not isinstance(image, Image.Image):
                image = sd_samplers.sample_to_image(image, index, approximation=0)

            sample_index = inf.intermediate_index(self, index)
            all_prompts = self.all_prompts
            negatives = self.all_negative_prompts
            save_prompt = prompts[index]
            if opts.save_prompt_comments and not self.infinite_generation:
                indices = range(len(all_prompts))
                all_prompts = forge_prompt_metadata.matching_comments(self, "prompts", indices, all_prompts)
                negatives = forge_prompt_metadata.matching_comments(self, "negative_prompts", indices, negatives)
                save_prompt = all_prompts[sample_index]
            info = create_infotext(self, all_prompts, self.all_seeds, self.all_subseeds, index=sample_index, all_negative_prompts=negatives)
            images.save_image(image, self.outpath_samples, "", seeds[index], save_prompt, opts.samples_format, info=info, p=self, suffix="-before-highres-fix")

        img2img_sampler_name = self.hr_sampler_name or self.sampler_name

        self.sampler = sd_samplers.create_sampler(img2img_sampler_name, self.sd_model)

        if self.latent_scale_mode is not None:
            for i in range(samples.shape[0]):
                save_intermediate(samples, i)

            if _5d := (len(samples.shape) == 5):
                samples = samples.squeeze(2)

            samples = torch.nn.functional.interpolate(samples, size=(target_height // opt_f, target_width // opt_f), mode=self.latent_scale_mode["mode"], antialias=self.latent_scale_mode["antialias"])

            if _5d:
                samples = samples.unsqueeze(2)

            # Avoid making the inpainting conditioning unless necessary as
            # this does need some extra compute to decode / encode the image again.
            if getattr(self, "inpainting_mask_weight", shared.opts.inpainting_mask_weight) < 1.0:
                image_conditioning = self.img2img_image_conditioning(decode_first_stage(self.sd_model, samples), samples)
            else:
                image_conditioning = self.txt2img_image_conditioning(samples)
        else:
            if len(decoded_samples.shape) == 5:
                decoded_samples = decoded_samples.squeeze(1)

            batch_images = []
            for i, x_sample in enumerate(decoded_samples):
                x_sample = 255.0 * np.moveaxis(x_sample.cpu().numpy(), 0, 2)
                x_sample = x_sample.astype(np.uint8)
                image = Image.fromarray(x_sample)

                save_intermediate(image, i)

                image = images.resize_image(0, image, target_width, target_height, upscaler_name=self.hr_upscaler)
                image = np.array(image).astype(np.float32) / 255.0
                image = np.moveaxis(image, 2, 0)
                batch_images.append(image)

            decoded_samples = torch.from_numpy(np.array(batch_images))
            decoded_samples = decoded_samples.to(shared.device, dtype=torch.float32)

            if opts.sd_vae_encode_method != "Full":
                self.extra_generation_params["VAE Encoder"] = opts.sd_vae_encode_method

            samples = images_tensor_to_samples(decoded_samples, approximation_indexes.get(opts.sd_vae_encode_method))
            self.sd_model.ini_latent = None  # Edit Model
            devices.torch_gc()

            image_conditioning = self.img2img_image_conditioning(decoded_samples, samples)

        shared.state.nextjob()

        samples = samples[:, :, self.truncate_y // 2 : samples.shape[2] - (self.truncate_y + 1) // 2, self.truncate_x // 2 : samples.shape[3] - (self.truncate_x + 1) // 2]

        self.rng = rng.ImageRNG(samples.shape[1:], self.seeds, subseeds=self.subseeds, subseed_strength=self.subseed_strength, seed_resize_from_h=self.seed_resize_from_h, seed_resize_from_w=self.seed_resize_from_w)
        noise = self.rng.next()

        self.outpath_samples = opts.outdir_hires_samples or self.outpath_samples

        # GC now before running the next img2img to prevent running out of memory
        devices.torch_gc()

        if not self.disable_extra_networks:
            with devices.autocast():
                extra_networks.activate(self, self.hr_extra_network_data)

        with devices.autocast():
            self.calculate_hr_conds()

        if self.scripts is not None:
            self.scripts.before_hr(self)

        self.sd_model.forge_objects = self.sd_model.forge_objects_after_applying_lora.shallow_copy()
        apply_token_merging(self.sd_model, self.get_token_merging_ratio(for_hr=True))

        if self.scripts is not None:
            self.scripts.process_before_every_sampling(self, x=samples, noise=noise, c=self.hr_c, uc=self.hr_uc)

        if self.modified_noise is not None:
            noise = self.modified_noise
            self.modified_noise = None

        samples = self.sampler.sample_img2img(self, samples, noise, self.hr_c, self.hr_uc, steps=self.hr_second_pass_steps or self.steps, image_conditioning=image_conditioning)

        self.sampler = None
        devices.torch_gc()

        decoded_samples = decode_latent_batch(self.sd_model, samples, target_device=devices.cpu, check_for_nans=True)

        self.is_hr_pass = False
        return decoded_samples

    def close(self):
        super().close()
        self.hr_c = None
        self.hr_uc = None
        if not opts.persistent_cond_cache:
            from modules.model_management.switching.model_reload_lifecycle import clear_conditioning_lists
            clear_conditioning_lists(self, StableDiffusionProcessingTxt2Img)

    def setup_prompts(self):
        super().setup_prompts()

        if not self.enable_hr:
            return

        if self.hr_prompt == "":
            self.hr_prompt = self.prompt

        if self.hr_negative_prompt == "":
            self.hr_negative_prompt = self.negative_prompt

        if isinstance(self.hr_prompt, list):
            self.all_hr_prompts = self.hr_prompt
        else:
            self.all_hr_prompts = self.batch_size * self.n_iter * [self.hr_prompt]

        if isinstance(self.hr_negative_prompt, list):
            self.all_hr_negative_prompts = self.hr_negative_prompt
        else:
            self.all_hr_negative_prompts = self.batch_size * self.n_iter * [self.hr_negative_prompt]

        self.all_hr_prompts = [shared.prompt_styles.apply_styles_to_prompt(x, self.styles) for x in self.all_hr_prompts]
        self.all_hr_negative_prompts = [shared.prompt_styles.apply_negative_styles_to_prompt(x, self.styles) for x in self.all_hr_negative_prompts]

    def calculate_hr_conds(self):
        if self.hr_c is not None:
            return

        hr_prompts = prompt_parser.SdConditioning(self.hr_prompts, width=self.hr_upscale_to_x, height=self.hr_upscale_to_y, distilled_cfg_scale=self.hr_distilled_cfg)
        hr_negative_prompts = prompt_parser.SdConditioning(self.hr_negative_prompts, width=self.hr_upscale_to_x, height=self.hr_upscale_to_y, is_negative_prompt=True, distilled_cfg_scale=self.hr_distilled_cfg)

        sampler_config = sd_samplers.find_sampler_config(self.hr_sampler_name or self.sampler_name)
        steps = self.hr_second_pass_steps or self.steps
        total_steps = sampler_config.total_steps(steps) if sampler_config else steps

        if self.hr_cfg == 1:
            self.hr_uc = None
            logger.info("Negative Prompts are Ignored when CFG = 1.0")
        else:
            self.hr_uc = self.get_conds_with_caching(prompt_parser.get_learned_conditioning, hr_negative_prompts, self.firstpass_steps, [self.cached_hr_uc, self.cached_uc], self.hr_extra_network_data, total_steps)

        self.hr_c = self.get_conds_with_caching(prompt_parser.get_multicond_learned_conditioning, hr_prompts, self.firstpass_steps, [self.cached_hr_c, self.cached_c], self.hr_extra_network_data, total_steps)

    def setup_conds(self):
        if self.is_hr_pass:
            # if we are in hr pass right now, the call is being made from the refiner, and we don't need to setup firstpass cons or switch model
            self.hr_c = None
            self.calculate_hr_conds()
            return

        super().setup_conds()

        self.hr_uc = None
        self.hr_c = None

        if self.enable_hr and self.hr_checkpoint_info is None:
            if shared.opts.hires_fix_use_firstpass_conds:
                self.calculate_hr_conds()
            else:
                with devices.autocast():
                    extra_networks.activate(self, self.hr_extra_network_data)

                self.calculate_hr_conds()

                with devices.autocast():
                    extra_networks.activate(self, self.extra_network_data)

    def get_conds(self):
        if self.is_hr_pass:
            return self.hr_c, self.hr_uc

        return super().get_conds()

    def parse_extra_network_prompts(self):
        res = super().parse_extra_network_prompts()

        if self.enable_hr:
            batch_indices = getattr(self, "_current_batch_indices", None)
            if batch_indices is None:
                batch_start = 0 if self.infinite_generation else self.iteration * self.batch_size
                batch_end = batch_start + self.batch_size
                self.hr_prompts = self.all_hr_prompts[batch_start:batch_end]
                self.hr_negative_prompts = self.all_hr_negative_prompts[batch_start:batch_end]
            else:
                self.hr_prompts = [self.all_hr_prompts[index] for index in batch_indices]
                self.hr_negative_prompts = [self.all_hr_negative_prompts[index] for index in batch_indices]

            _check_randomized_adapter_batch(self, self.hr_prompts)
            self.hr_prompts, self.hr_extra_network_data = extra_networks.parse_prompts(self.hr_prompts)

        return res


@dataclass(repr=False)
class StableDiffusionProcessingImg2Img(StableDiffusionProcessing):
    init_images: list = None
    resize_mode: int = 0
    denoising_strength: float = 0.75
    image_cfg_scale: float = None
    mask: Any = None
    mask_blur: int = 4
    mask_round: bool = True
    inpainting_fill: int = 0
    inpaint_full_res: bool = True  # Only masked
    inpaint_full_res_padding: int = 0
    inpainting_mask_invert: int = 0
    initial_noise_multiplier: float = None
    latent_mask: Image = None
    force_task_id: str = None

    image_mask: Any = field(default=None, init=False)

    nmask: torch.Tensor = field(default=None, init=False)
    image_conditioning: torch.Tensor = field(default=None, init=False)
    init_img_hash: str = field(default=None, init=False)
    mask_for_overlay: Image = field(default=None, init=False)
    init_latent: Any = field(default=None, init=True)

    def __post_init__(self):
        super().__post_init__()

        self.image_mask = self.mask
        self.mask = None
        self.initial_noise_multiplier = opts.initial_noise_multiplier if self.initial_noise_multiplier is None else self.initial_noise_multiplier

    @property
    def mask_blur_x(self):
        return self.mask_blur

    @property
    def mask_blur_y(self):
        return self.mask_blur

    def init(self, all_prompts, all_seeds, all_subseeds):
        self.extra_generation_params["Denoising strength"] = self.denoising_strength

        self.image_cfg_scale: float = None

        self.sampler = sd_samplers.create_sampler(self.sampler_name, self.sd_model)

        if (args.dynamic_args.kontext or args.dynamic_args.edit) and self.denoising_strength < 0.9:
            logger.warning("Edit Models require High Denoising Strength")
        if args.dynamic_args.wan and self.denoising_strength < 1.0:
            logger.warning("Video Models require High Denoising Strength")

        if args.dynamic_args.pid:
            assert self.image_mask is None
            args.dynamic_args.lq_latent[1] = torch.tensor([self.denoising_strength], dtype=torch.float32)
            self.denoising_strength = 1.0
            self.resize_mode = 3  # skip resize image
            if self.init_latent is not None:
                args.dynamic_args.lq_latent[0] = self.init_latent.squeeze(2)
                return

        crop_region = None

        image_mask = self.image_mask

        if image_mask is not None:
            image_mask = create_binary_mask(image_mask, round=self.mask_round)
            _orig_size: tuple[int, int] = image_mask.size

            if self.inpainting_mask_invert:
                image_mask = ImageOps.invert(image_mask)
                self.extra_generation_params["Mask mode"] = "Inpaint not masked"

            orig_mask = np.array(image_mask, dtype=np.float32) / 255.0 if opts.img2img_inpaint_precise_mask else np.array(image_mask, dtype=np.uint8)

            if self.mask_blur > 0:
                kernel_size = 2 * int(2.5 * self.mask_blur + 0.5) + 1
                orig_mask = cv2.GaussianBlur(orig_mask, (kernel_size, kernel_size), self.mask_blur)
                image_mask = Image.fromarray(np.clip((orig_mask * 255.0).round(), 0, 255).astype(np.uint8) if opts.img2img_inpaint_precise_mask else orig_mask)

                self.extra_generation_params["Mask blur"] = self.mask_blur

            if self.inpaint_full_res:
                self.mask_for_overlay = image_mask
                mask = image_mask.convert("L")
                crop_region = masking.get_crop_region_v2(mask, self.inpaint_full_res_padding)
                if crop_region:
                    crop_region = masking.expand_crop_region(crop_region, self.width, self.height, mask.width, mask.height)
                    x1, y1, x2, y2 = crop_region
                    mask = mask.crop(crop_region)
                    image_mask = images.resize_image(2, mask, self.width, self.height)
                    self.paste_to = (x1, y1, x2 - x1, y2 - y1)
                    self.extra_generation_params["Inpaint area"] = "Only masked"
                    self.extra_generation_params["Masked area padding"] = self.inpaint_full_res_padding
                else:
                    crop_region = None
                    image_mask = None
                    self.mask_for_overlay = None
                    self.inpaint_full_res = False
                    massage = 'Unable to perform "Inpaint Only mask" because Mask is empty ; Switched to img2img mode'
                    self.sd_model.comments.append(massage)
                    logger.warning(massage)
            else:
                if self.resize_mode == 3:
                    logger.warning('"Latent Upscale" is not supported for "Whole picture" inpainting; falling back to "Just Resize"')
                    self.resize_mode = 0
                image_mask = images.resize_image(self.resize_mode, image_mask, self.width, self.height)
                np_mask = np.array(image_mask, dtype=np.float32) / 255.0
                np_mask = np.clip((np.power(np_mask, 0.5) * 255.0).round(), 0, 255).astype(np.uint8)
                self.mask_for_overlay = Image.fromarray(np_mask)
                if opts.img2img_inpaint_precise_mask:
                    orig_mask = cv2.resize(orig_mask, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

            self.overlay_images = []

        latent_mask = self.latent_mask if self.latent_mask is not None else image_mask

        if self.scripts is not None:
            self.scripts.before_process_init_images(self, dict(crop_region=crop_region, image_mask=image_mask))

        add_color_corrections = opts.img2img_color_correction and self.color_corrections is None
        if add_color_corrections:
            self.color_corrections = []

        imgs = []

        for img in self.init_images:
            self.init_img_hash = hashlib.md5(img.tobytes()).hexdigest()

            # Save init image
            if opts.save_init_img:
                images.save_image(img, path=opts.outdir_init_images, basename=None, forced_filename=self.init_img_hash, save_to_dirs=False, existing_info=img.info)

            image = images.flatten(img, opts.img2img_background_color)
            _image_size: tuple[int, int] = image.size

            if crop_region is None and self.resize_mode != 3:  # Whole picture / img2img
                image = images.resize_image(self.resize_mode, image, self.width, self.height)
                self.width, self.height = image.size

            if image_mask is not None:
                _scales = tuple(y / x for y, x in zip(_image_size, _orig_size))
                assert _scales[0] == _scales[1], "Only uniform Scaling is supported"
                pre_scale: float = _scales[0]
                assert pre_scale % 0.25 == 0, "Inpaint only supports Scale divisible by 0.25"

                if pre_scale != 1.0 and opts.img2img_inpaint_precise_mask:
                    h, w = orig_mask.shape
                    orig_mask = cv2.resize(orig_mask, (round(w * pre_scale), round(h * pre_scale)), interpolation=cv2.INTER_LINEAR)

                if self.mask_for_overlay.size != image.size:
                    self.mask_for_overlay = images.resize_image(self.resize_mode, self.mask_for_overlay, image.width, image.height)

                if opts.img2img_inpaint_precise_mask:
                    self.overlay_images.append((image.copy(), orig_mask))
                else:
                    image_masked = Image.new("RGBa", (image.width, image.height))
                    image_masked.paste(image.convert("RGBA").convert("RGBa"), mask=ImageOps.invert(self.mask_for_overlay.convert("L")))
                    self.overlay_images.append(image_masked.convert("RGBA"))

            if crop_region is not None:  # Only masked
                if pre_scale != 1.0:
                    crop_region = tuple(round(c * pre_scale) for c in crop_region)
                    x1, y1, x2, y2 = crop_region
                    self.paste_to = (x1, y1, x2 - x1, y2 - y1)
                image = image.crop(crop_region)
                image = images.resize_image(2, image, self.width, self.height)

            if image_mask is not None and self.inpainting_fill != 1:
                image = masking.fill(image, latent_mask)

            if add_color_corrections:
                self.color_corrections.append(setup_color_correction(image))

            image = np.array(image).astype(np.float32) / 255.0
            image = np.moveaxis(image, 2, 0)

            imgs.append(image)

        from backend.diffusion_engine.wan import Wan
        single_video_source = (getattr(self, "_forge_video_request", None) is not None
                               and type(self.sd_model) is Wan and len(imgs) == 1
                               and opts.sd_vae_encode_method == "Full" and image_mask is None)
        if len(imgs) == 1:
            batch_images = np.expand_dims(imgs[0], axis=0)
            if not single_video_source:
                batch_images = batch_images.repeat(self.batch_size, axis=0)
            if self.overlay_images is not None:
                self.overlay_images = self.overlay_images * self.batch_size

            if self.color_corrections is not None and len(self.color_corrections) == 1:
                self.color_corrections = self.color_corrections * self.batch_size

        elif len(imgs) <= self.batch_size:
            self.batch_size = len(imgs)
            batch_images = np.array(imgs)
        else:
            raise RuntimeError(f"bad number of images passed: {len(imgs)}; expecting {self.batch_size} or less")

        image = torch.from_numpy(batch_images)
        image = image.to(shared.device, dtype=torch.float32)

        if opts.sd_vae_encode_method != "Full":
            self.extra_generation_params["VAE Encoder"] = opts.sd_vae_encode_method

        if single_video_source:
            signed = image.to(shared.device, dtype=devices.dtype_vae) * 2 - 1
            self.init_latent = self.sd_model.get_first_stage_encoding(
                self.sd_model.encode_video_start(signed, self.batch_size))
            del signed
        else:
            self.init_latent = images_tensor_to_samples(image, approximation_indexes.get(opts.sd_vae_encode_method), self.sd_model)
        devices.torch_gc()

        if self.resize_mode == 3:
            if _5d := (self.init_latent.ndim == 5):
                self.init_latent = self.init_latent.squeeze(2)
            self.init_latent = torch.nn.functional.interpolate(self.init_latent, size=(self.height // opt_f, self.width // opt_f), mode="bilinear")
            if _5d:
                self.init_latent = self.init_latent.unsqueeze(2)

        if image_mask is not None:
            init_mask = latent_mask
            latmask = init_mask.convert("RGB").resize((self.init_latent.shape[-1], self.init_latent.shape[-2]))
            latmask = np.moveaxis(np.array(latmask, dtype=np.float32), 2, 0) / 255
            latmask = latmask[0]
            if self.mask_round:
                latmask = np.around(latmask)
            latmask = np.tile(latmask[None], (self.init_latent.shape[1], 1, 1))

            self.mask = torch.asarray(1.0 - latmask).to(shared.device).type(devices.dtype)
            self.nmask = torch.asarray(latmask).to(shared.device).type(devices.dtype)

            if len(self.mask.shape) != len(self.init_latent.shape):
                x_dims = self.init_latent.dim()
                if x_dims == 4:
                    self.nmask = self.nmask[None, :, :, :]
                    self.mask = self.mask[None, :, :, :]
                elif x_dims == 5:
                    self.nmask = self.nmask[None, :, None, :, :]
                    self.mask = self.mask[None, :, None, :, :]

            if self.inpainting_fill == 0:
                self.extra_generation_params["Masked content"] = "fill"
            elif self.inpainting_fill == 2:
                _dim = (self.init_latent.shape[1], self.init_latent.shape[-2], self.init_latent.shape[-1])
                self.init_latent = self.init_latent * self.mask + create_random_tensors(_dim, all_seeds[0 : self.init_latent.shape[0]]) * self.nmask
                self.extra_generation_params["Masked content"] = "latent noise"
            elif self.inpainting_fill == 3:
                self.init_latent = self.init_latent * self.mask
                self.extra_generation_params["Masked content"] = "latent nothing"

        self.image_conditioning = self.img2img_image_conditioning(image * 2 - 1, self.init_latent, image_mask, self.mask_round)

    def sample(self, conditioning, unconditional_conditioning, seeds, subseeds, subseed_strength, prompts):
        x = self.rng.next()
        if (_shift := self.sd_model.set_shift(shift=self.distilled_cfg_scale)) is not None:
            self.extra_generation_params["Shift"] = round(_shift, 2)

        if shared.sd_model.is_wan and args.dynamic_args.wan:  # enforce batch_size of 1
            x = x[0].unsqueeze(0)

        if args.dynamic_args.pid:
            self.init_latent = x.detach().clone()
            args.dynamic_args.context_handler.orig_lq_latent = args.dynamic_args.lq_latent[0].clone()

        if self.initial_noise_multiplier != 1.0:
            self.extra_generation_params["Noise multiplier"] = self.initial_noise_multiplier
            x *= self.initial_noise_multiplier

        self.sd_model.forge_objects = self.sd_model.forge_objects_after_applying_lora.shallow_copy()
        apply_token_merging(self.sd_model, self.get_token_merging_ratio())

        if self.scripts is not None:
            self.scripts.process_before_every_sampling(self, x=self.init_latent, noise=x, c=conditioning, uc=unconditional_conditioning)

        if self.modified_noise is not None:
            x = self.modified_noise
            self.modified_noise = None

        samples = self.sampler.sample_img2img(self, self.init_latent, x, conditioning, unconditional_conditioning, image_conditioning=self.image_conditioning)

        if self.mask is not None:
            blended_samples = samples * self.nmask + self.init_latent * self.mask

            if self.scripts is not None:
                mba = scripts.MaskBlendArgs(samples, self.nmask, self.init_latent, self.mask, blended_samples)
                self.scripts.on_mask_blend(self, mba)
                blended_samples = mba.blended_latent

            samples = blended_samples

        del x
        devices.torch_gc()

        return samples

    def get_token_merging_ratio(self, for_hr=False):
        return self.token_merging_ratio or ("token_merging_ratio" in self.override_settings and opts.token_merging_ratio) or opts.token_merging_ratio_img2img or opts.token_merging_ratio
