"""Prepare text conditioning for a bounded group before its first denoising pass"""

import logging
from copy import copy
from itertools import islice
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.processing import StableDiffusionProcessing
import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

from backend.args import dynamic_args
from backend.logging import setup_logger
from backend.memory.recovery.memory_errors import fatal_cuda_error
from modules import shared

logger = logging.getLogger("batching")
setup_logger(logger)


def group_size(p: "StableDiffusionProcessing") -> int:
    from modules.generation.batch.batch_resources import current_bulk
    from modules.generation.conditioning.lora_schedule import blocks_parallel
    if (getattr(p, "enable_hr", False) or p.is_hr_pass
            or p.refiner_checkpoint not in (None, "None", "none", "")
            or getattr(p, "infinite_generation", False) or current_bulk() is not None or blocks_parallel()):
        return 1

    # Scripts group jobs before process_images applies per-request overrides
    size = p.override_settings.get("deferred_sampling_group_size", shared.opts.deferred_sampling_group_size)
    return min(32, max(1, int(size)))


def _uses_image_reference(p: "StableDiffusionProcessing") -> bool:
    from modules.processing import StableDiffusionProcessingImg2Img

    if not isinstance(p, StableDiffusionProcessingImg2Img) or not dynamic_args.can_reference():
        return False

    if dynamic_args.moss:
        return shared.opts.moss_do_reference != "Disable"
    for family in ("klein", "qwen21", "anima", "krea2"):
        if getattr(dynamic_args, family):
            return getattr(shared.opts, f"{family}_do_reference")

    # Kontext, Qwen-Image-Edit, Wan I2V
    return True


def grouped_jobs(jobs, size, prepare):
    """Preview the first batch of each upcoming job without running its scripts"""
    jobs = iter(jobs)
    while chunk := tuple(islice(jobs, size)):
        group = None
        if len(chunk) > 1:
            group = ConditioningBatch((prepare(job), 0) for job in chunk[1:])
        for job in chunk:
            yield job, group


class _CacheFull(Exception):
    """Stop preparation even when the parser is midway through an `AND` prompt"""


class ConditioningBatch:
    """Stand in for the encoder in the prompt parser, scoped to one group"""

    def __init__(self, upcoming):
        self.upcoming = upcoming
        self.cache = {}
        self.remaining = 256 * 1024**2
        self.context = None
        self.preparing = False

    def get_learned_conditioning(self, texts):
        if self.preparing and not self.remaining:
            raise _CacheFull

        # TI metadata can accumulate across AND components of the same prompt
        params = dynamic_args.last_extra_generation_params
        key = (tuple(texts), texts.is_negative_prompt, texts.width, texts.height, texts.distilled_cfg_scale, tuple(params.items()))
        try:
            hash(key)
        except TypeError:
            if self.preparing:
                raise _CacheFull
            return shared.sd_model.get_learned_conditioning(texts)
        if key in self.cache:
            values, indices, spec, metadata = self.cache[key]
            params.update(metadata)
            restored = [v if self.preparing else v.to(device, copy=True) for v, device in values]
            return tree_unflatten([restored[i] for i in indices], spec)

        result = shared.sd_model.get_learned_conditioning(texts)
        if not self.remaining:
            return result

        tensors, spec = tree_flatten(result)

        views = {}
        unique = []
        indices = []
        size = 0
        for t in tensors:
            if not torch.is_tensor(t) or t.layout != torch.strided:
                self.remaining = 0
                return result
            view = (t.device, t.dtype, t.data_ptr(), t.shape, t.stride(), t.is_conj(), t.is_neg())
            if view not in views:
                size += t.nbytes
                if size > self.remaining:
                    self.remaining = 0
                    return result
                views[view] = len(unique)
                unique.append(t)
            indices.append(views[view])

        try:
            # Copy slices so a short prompt cannot retain a full encoder allocation
            values = [(t.to("cpu", copy=True, memory_format=torch.contiguous_format), t.device) for t in unique]
        except (MemoryError, RuntimeError) as error:
            if fatal_cuda_error(error):
                raise
            self.remaining = 0
            return result
        self.cache[key] = values, indices, spec, params.copy()
        self.remaining -= size
        return tree_unflatten([values[i][0] for i in indices], spec) if self.preparing else result

    def setup_conds(self, p: "StableDiffusionProcessing"):
        upcoming, self.upcoming = self.upcoming, None
        model = p.sd_model

        # Check after model reload and overrides, even if an earlier batch consumed the reference
        if dynamic_args.wan or dynamic_args.is_referencing or dynamic_args.ref_latents or model.ref_latents or model.ini_latent is not None or _uses_image_reference(p) or getattr(p, "enable_hr", False) or p.refiner_checkpoint_info:
            self.cache.clear()
            self.remaining = 0
            return p.setup_conds()

        from backend.memory.recovery.cuda_oom_recovery import _native_text_safe, _reference_free
        from modules.generation.conditioning.lora_schedule import blocks_parallel
        from modules.model_management.switching.model_reload_lifecycle import conditioning_revision
        from modules.sd_models import model_data
        from modules.runtime.memory.memory_admission import script_callbacks_safe
        from modules.paths_internal import extensions_builtin_dir
        patcher = model.forge_objects.clip.patcher
        if (blocks_parallel() or p.extra_network_data or not _reference_free(model, dynamic_args)
                or not _native_text_safe(model, patcher)
                or not script_callbacks_safe(p.scripts, p.script_args,
                                             ("before_process_batch", "process_batch"), extensions_builtin_dir)):
            self.cache.clear()
            self.remaining = 0
            return p.setup_conds()

        opts = shared.opts
        context = (
            conditioning_revision(model_data),
            id(patcher),
            patcher.patches_uuid,
            model.current_lora_hash,
            p.extra_network_data,
            opts.CLIP_stop_at_last_layers,
            opts.emphasis,
            opts.sdxl_crop_left,
            opts.sdxl_crop_top,
            opts.sdxl_zero_neg,
            opts.comma_padding_backtrack,
            opts.neta_template_positive,
            opts.neta_template_negative,
        )
        if self.context is not None and context != self.context:
            self.cache.clear()
            self.remaining = 0
            return p.setup_conds()

        self.context = context
        p._conditioning_batch = self
        try:
            p.setup_conds()
        finally:
            p._conditioning_batch = None

        if upcoming is None:
            return

        # Only the real iteration runs hooks, activates networks and publishes metadata
        saved_params, saved_comments = model.extra_generation_params, model.comments
        saved_dynamic = dynamic_args.last_extra_generation_params.copy()
        model.extra_generation_params, model.comments = {}, []
        self.preparing = True
        try:
            cached_c, cached_uc = p.cached_c.copy(), p.cached_uc.copy()
            for source, n in upcoming:
                if not self.remaining or shared.state.interrupted or shared.state.stopping_generation or shared.state.skipped:
                    break
                if source.override_settings != p.override_settings:
                    break
                future = copy(source)
                future.extra_generation_params = source.extra_generation_params.copy()
                if source is not p:
                    future.setup_prompts()
                start = n * future.batch_size
                future.prompts = future.all_prompts[start : start + future.batch_size]
                future.negative_prompts = future.all_negative_prompts[start : start + future.batch_size]
                future.parse_extra_network_prompts()
                if not future.prompts or future.extra_network_data != p.extra_network_data:
                    break
                future.cached_c, future.cached_uc = cached_c, cached_uc
                future._conditioning_batch = self
                future.setup_conds()
        except _CacheFull:
            pass
        except Exception as e:
            if fatal_cuda_error(e):
                raise
            self.remaining = 0
            logger.warning(f"Could not prepare upcoming conditioning, continuing on demand...\n{e}")
        finally:
            self.preparing = False
            dynamic_args.last_extra_generation_params.clear()
            dynamic_args.last_extra_generation_params.update(saved_dynamic)
            model.extra_generation_params, model.comments = saved_params, saved_comments
