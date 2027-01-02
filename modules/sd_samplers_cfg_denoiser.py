import torch

from backend.performance import record_region
from backend.performance.preparation_timing import phase, finish_preparation
from backend.sampling.reconstruction_cache import ReconstructionCache, condition_source_key
from backend.single_gpu_fastpaths import schedule_options_safe, single_gpu_flag
from backend.sampling.sampling_function import sampling_function, should_skip_unconditional
from modules import prompt_parser, script_callbacks, sd_samplers_common
from modules.script_callbacks import AfterCFGCallbackParams, CFGDenoiserParams, cfg_after_cfg_callback, cfg_denoiser_callback
from modules.shared import opts, state


def catenate_conds(conds):
    if not isinstance(conds[0], dict):
        return torch.cat(conds)

    return {key: torch.cat([x[key] for x in conds]) for key in conds[0].keys()}


def subscript_cond(cond, a, b):
    if not isinstance(cond, dict):
        return cond[a:b]

    return {key: vec[a:b] for key, vec in cond.items()}


def pad_cond(tensor, repeats, empty):
    if not isinstance(tensor, dict):
        return torch.cat([tensor, empty.repeat((tensor.shape[0], repeats, 1))], axis=1)

    tensor["crossattn"] = pad_cond(tensor["crossattn"], repeats, empty)
    return tensor


class CFGDenoiser(torch.nn.Module):
    """
    Classifier free guidance denoiser. A wrapper for stable diffusion model (specifically for unet)
    that can take a noisy picture and produce a noise-free picture using two guidances (prompts)
    instead of one. Originally, the second prompt is just an empty string, but we use non-empty
    negative prompt.
    """

    def __init__(self, sampler):
        super().__init__()

        self.model_wrap = None
        self.mask = None
        self.nmask = None
        self.init_latent = None

        self.steps = None
        """number of steps as specified by user in UI"""
        self.total_steps = None
        """expected number of calls to denoiser calculated from self.steps and specifics of the selected sampler"""

        self.step = 0
        self.image_cfg_scale = None
        self.padded_cond_uncond = False
        self.padded_cond_uncond_v0 = False
        self.sampler = sampler
        self.p = None

        self.classic_ddim_eps_estimation = False

        self._refiner_pass = False
        self._conditioning_device_cache = {}
        self._reconstruction_cache = ReconstructionCache()
        self._conditioning_schedule_key = None

    @staticmethod
    def _selected_schedule_entry(schedule, step):
        for entry in schedule:
            if step <= entry.end_at_step:
                return entry
        return schedule[0]

    @classmethod
    def _cond_cache_key(cls, cond, step, *, native_only=False):
        if cond is None:
            return None
        keys = tuple(condition_source_key(cls._selected_schedule_entry(schedule, step).cond,
                                          prompt_parser.DictWithShape, native_only = native_only) for schedule in cond)
        return keys if all(key is not None for key in keys) else None

    @classmethod
    def _multicond_cache_key(cls, cond, step, *, native_only=False):
        keys = tuple(
            tuple((condition_source_key(cls._selected_schedule_entry(item.schedules, step).cond,
                                        prompt_parser.DictWithShape, native_only = native_only), item.weight) for item in batch)
            for batch in cond.batch
        )
        return keys if all(key is not None and type(weight) in (int, float)
                           for batch in keys for key, weight in batch) else None

    def clear_conditioning_cache(self):
        self._conditioning_device_cache.clear()
        self._reconstruction_cache.clear()
        self._conditioning_schedule_key = None

    @property
    def inner_model(self):
        raise NotImplementedError()

    def combine_denoised(self, x_out, conds_list, uncond, cond_scale, timestep, x_in, cond):
        denoised_uncond = x_out[-uncond.shape[0] :]
        denoised = torch.clone(denoised_uncond)

        for i, conds in enumerate(conds_list):
            for cond_index, weight in conds:
                denoised[i] += (x_out[cond_index] - denoised_uncond[i]) * (weight * cond_scale)

        return denoised

    def combine_denoised_for_edit_model(self, x_out, cond_scale):
        out_cond, out_img_cond, out_uncond = x_out.chunk(3)
        denoised = out_uncond + cond_scale * (out_cond - out_img_cond) + self.image_cfg_scale * (out_img_cond - out_uncond)

        return denoised

    def get_pred_x0(self, x_in, x_out, sigma):
        return x_out

    def update_inner_model(self):
        self.model_wrap = None

        c, uc = self.p.get_conds()
        self.sampler.sampler_extra_args["cond"] = c
        self.sampler.sampler_extra_args["uncond"] = uc

    def pad_cond_uncond(self, *args, **kwargs):
        raise NotImplementedError

    def pad_cond_uncond_v0(self, *args, **kwargs):
        raise NotImplementedError

    def forward(self, x, sigma, uncond, cond, cond_scale, s_min_uncond, image_cond, **kwargs):
        if state.interrupted or state.skipped:
            raise sd_samplers_common.InterruptedException

        original_x_device = x.device
        original_x_dtype = x.dtype

        if self.classic_ddim_eps_estimation:
            acd = self.inner_model.inner_model.alphas_cumprod
            fake_sigmas = ((1 - acd) / acd) ** 0.5
            real_sigma = fake_sigmas[sigma.round().long().clip(0, int(fake_sigmas.shape[0]))]
            real_sigma_data = 1.0
            x = x * (((real_sigma**2.0 + real_sigma_data**2.0) ** 0.5)[:, None, None, None])
            sigma = real_sigma

        if sd_samplers_common.apply_refiner(self, x, sigma[0]):
            cond = self.sampler.sampler_extra_args["cond"]
            uncond = self.sampler.sampler_extra_args["uncond"]
            self._refiner_pass = True

        cond_cache_key = self._multicond_cache_key(cond, self.step)
        uncond_cache_key = self._cond_cache_key(uncond, self.step)
        schedule_key = (cond_cache_key, uncond_cache_key)
        if schedule_key != self._conditioning_schedule_key:
            self.clear_conditioning_cache()
            self._conditioning_schedule_key = schedule_key
        def reconstruct():
            composition, text = prompt_parser.reconstruct_multicond_batch(cond, self.step)
            negative = prompt_parser.reconstruct_cond_batch(uncond, self.step) if uncond is not None else None
            return composition, text, negative

        eligible = False
        if (single_gpu_flag("conditioning_reconstruction_cache") and cond_cache_key is not None
                and (uncond is None or uncond_cache_key is not None)
                and self._multicond_cache_key(cond, self.step, native_only=True) is not None
                and (uncond is None or self._cond_cache_key(uncond, self.step, native_only=True) is not None)
                and self.mask is None and not torch.is_grad_enabled()
                and not any(script_callbacks.callback_map.get(key) for key in
                            ("callbacks_cfg_denoiser", "callbacks_cfg_denoised", "callbacks_cfg_after_cfg"))
                and not kwargs.get("model_options")):
            from backend.args import dynamic_args
            from backend.modules.k_model import KModel
            from backend.nn.anima import Anima
            from backend.nn.flux import IntegratedFluxTransformer2DModel
            from backend.nn.krea import SingleStreamDiT
            from backend.nn.lumina import NextDiT
            from backend.sampling.invariant_cache import cache_dependencies_safe
            patcher = self.inner_model.inner_model.forge_objects.unet
            model = patcher.model
            options = patcher.model_options
            eligible = (type(model) is KModel and type(model.diffusion_model) in
                        (Anima, IntegratedFluxTransformer2DModel, SingleStreamDiT, NextDiT)
                        and not self.inner_model.inner_model.is_inpaint
                        and not dynamic_args.ref_latents and dynamic_args.context_handler is None
                        and not patcher.object_patches and not patcher.extra_model_patchers_during_sampling
                        and patcher.controlnet_linked_list is None and patcher.extra_concat_condition is None
                        and set(options) <= {"transformer_options"}
                        and schedule_options_safe(options.get("transformer_options", {}))
                        and cache_dependencies_safe(model.diffusion_model))
        cond_composition, cond, uncond = self._reconstruction_cache.get(
            schedule_key, cond, uncond, reconstruct, enabled = eligible)

        if self.mask is not None:
            predictor = self.inner_model.inner_model.forge_objects.unet.model.predictor

            if self.init_latent.ndim == 5:
                _sigma = sigma[:, None, None, None, None]
            else:
                _sigma = sigma[:, None, None, None]

            noisy_initial_latent = predictor.noise_scaling(_sigma, torch.randn_like(self.init_latent).to(self.init_latent), self.init_latent, max_denoise=False)
            x = x * self.nmask + noisy_initial_latent * self.mask

        denoiser_params = CFGDenoiserParams(x, image_cond, sigma, state.sampling_step, state.sampling_steps, cond, uncond, self)
        cfg_denoiser_callback(denoiser_params)

        if self.p.is_hr_pass == True:
            cond_scale = self.p.hr_cfg
        if self._refiner_pass:
            cond_scale = self.p.refiner_cfg or cond_scale

        if 0 < self.step / self.total_steps <= opts.skip_early_cond:
            cond_scale = 1.0
            self.p.extra_generation_params["Skip Early CFG"] = opts.skip_early_cond
        elif should_skip_unconditional(self.step, sigma, s_min_uncond, opts.s_min_uncond_all):
            cond_scale = 1.0
            self.p.extra_generation_params["NGMS"] = s_min_uncond
            if opts.s_min_uncond_all:
                self.p.extra_generation_params["NGMS all steps"] = opts.s_min_uncond_all

        extra_model_options = kwargs.get("model_options", {})
        condition_cache = None
        if not script_callbacks.callback_map["callbacks_cfg_denoiser"]:
            condition_cache = self._conditioning_device_cache
        with phase("denoiser/first evaluation"), record_region("forge::denoiser_eval"):
            denoised = sampling_function(
                self,
                denoiser_params = denoiser_params,
                cond_scale = cond_scale,
                cond_composition = cond_composition,
                extra_model_options = extra_model_options,
                condition_cache = condition_cache,
                cond_cache_key = cond_cache_key,
                uncond_cache_key = uncond_cache_key,
                return_full = False,
            )
        finish_preparation()

        if self.mask is not None:
            blended_latent = denoised * self.nmask + self.init_latent * self.mask

            if self.p.scripts is not None:
                from modules import scripts

                mba = scripts.MaskBlendArgs(denoised, self.nmask, self.init_latent, self.mask, blended_latent, denoiser=self, sigma=sigma)
                self.p.scripts.on_mask_blend(self.p, mba)
                blended_latent = mba.blended_latent

            denoised = blended_latent

        after_cfg_callback_params = AfterCFGCallbackParams(denoised, state.sampling_step, state.sampling_steps)
        cfg_after_cfg_callback(after_cfg_callback_params)
        denoised = after_cfg_callback_params.x

        with record_region("forge::preview_snapshot"):
            sd_samplers_common.store_latent(denoised.detach().clone())

        if self._refiner_pass and getattr(self.p, "_forge_refiner_required", False):
            self.p._forge_refiner_evaluations += 1
        self.step += 1

        if self.classic_ddim_eps_estimation:
            eps = (x - denoised) / sigma[:, None, None, None]
            return eps

        return denoised.to(device=original_x_device, dtype=original_x_dtype)
