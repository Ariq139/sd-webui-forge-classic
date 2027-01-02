from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.prompt_parser import SdConditioning

import torch
from huggingface_guess import model_list

from backend import memory_management
from backend.memory.recovery.cuda_oom_recovery import native_text_oom_retry, conservative_kind
from backend.memory.recovery.adaptive_oom_budget import text_workspace
from backend.args import dynamic_args
from backend.single_gpu_fastpaths import version_reference_latents
from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
from backend.misc.image_resize import resize_reference
from backend.patcher.clip import CLIP
from backend.patcher.unet import UnetPatcher
from backend.patcher.vae import VAE
from backend.text_processing.krea2_engine import Qwen3VL4BEngine
from modules.shared import opts


class Krea2(ForgeDiffusionEngine):
    sampling_latent_dim = 3
    video_temporal_stride = 0
    pixel_space_sampling = False
    matched_guesses = [model_list.Krea2]

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)

        clip = CLIP(model_dict={"qwen3vl_4b": huggingface_components["text_encoder"]}, tokenizer_dict={"qwen3vl_4b": huggingface_components["tokenizer"]})

        vae = VAE(model=huggingface_components["vae"], is_wan=True)

        k_predictor = self._get_predictor()

        unet = UnetPatcher.from_model(model=huggingface_components["transformer"], diffusers_scheduler=None, k_predictor=k_predictor, config=estimated_config)

        self.text_processing_engine_qwen = Qwen3VL4BEngine(
            text_encoder=clip.cond_stage_model.qwen3vl_4b,
            tokenizer=clip.tokenizer.qwen3vl_4b,
        )

        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

        self.is_wan = True
        self.use_shift = True

    def bulk_image_allowed(self, *, gallery=False):
        # Still-image gallery storage is audited for this temporal-VAE
        # engine; do not implicitly admit its microbatch/replay paths.
        return gallery and type(self) is Krea2

    def clear_raw_conditioning_cache(self):
        super().clear_raw_conditioning_cache()
        self.text_processing_engine_qwen.prompt_cache.clear()
        from backend.model_specific.krea.krea_txt2img_cache import clear_persistent_krea_outputs
        clear_persistent_krea_outputs(self.forge_objects.unet.model.diffusion_model)

    @native_text_oom_retry
    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: "SdConditioning"):
        started = perf_counter()
        # The common policy owns the retry. This method only selects the
        # existing conservative execution variant when asked by that policy.
        conservative = conservative_kind() == "text"
        result = (self._get_learned_conditioning(prompt, conservative=True) if conservative
                  else self._get_learned_conditioning(prompt))
        memory_management.logger.info("Krea conditioning completed in %.2fs", perf_counter() - started)
        return result

    def _get_learned_conditioning(self, prompt: "SdConditioning", *, conservative=False):
        clip_patcher = self.forge_objects.clip.patcher
        has_image_conditioning = self.ini_latent is not None or bool(self.ref_latents)
        from backend.memory.placement.placement_scope import placement_scope
        from backend.text_processing.krea_text_cache import cache_signature, text_placement, native_text_path
        from backend.text_processing.krea_text_experiments import text_experiments
        from backend.text_processing.embedding_residency import extend_krea_scope
        from backend.single_gpu_fastpaths import single_gpu_flag
        engine = self.text_processing_engine_qwen
        # Plan the experimental placement once, so cache lookup and any
        # subsequent miss use the same decoder and placement contract.
        planned_scope = None
        if single_gpu_flag("experimental_memory_optimizations") and not has_image_conditioning and not conservative:
            planned_scope = extend_krea_scope(engine, clip_patcher,
                text_placement(engine, clip_patcher, prompts=prompt), conservative=conservative)
        signature = cache_signature(engine, clip_patcher, image_conditioning=has_image_conditioning,
                                    conservative=conservative, scope=planned_scope)
        engine.note_emphasis(prompt)
        keys = token_chunks = None
        if signature is not None and planned_scope is not None:
            from backend.text_processing.token_cache import token_key
            token_chunks = {line: engine._tokenize_with_weights(line, []) for line in dict.fromkeys(prompt)}
            keys = {line: token_key(chunk) for line, chunk in token_chunks.items()}
        if signature is not None:
            hits, missing = engine.prompt_cache.prepare(signature, prompt, keys=keys)
            if not missing:
                if not prompt.is_negative_prompt:
                    dynamic_args.ref_latents.clear()
                memory_management.logger.info("Krea conditioning: %d cached prompt(s); encoder loading skipped", len(hits))
                return [hits[line] for line in prompt]
        else:
            engine.prompt_cache.clear()
            hits, missing = {}, prompt

        # Prepare VAE latents before requesting the complete multimodal encoder.
        from backend.model_specific.krea.krea_reference_preparation import reference_admitted
        if (has_image_conditioning and not conservative and not prompt.is_negative_prompt
                and opts.krea2_do_reference and reference_admitted(self)):
            references = [*self.ref_latents]
            if self.ini_latent is not None:
                references.insert(0, self.ini_latent)
            prepared = [self.encode_vision(image) for image in references]
            with placement_scope(clip_patcher.model, ()):
                memory_management.load_model_gpu(clip_patcher)
                result = self._condition_prepared_references(prompt, prepared)
            self.ini_latent = None
            return result

        scope = planned_scope if planned_scope is not None else (() if has_image_conditioning else text_placement(
            engine, clip_patcher, prompts=missing, conservative=conservative))
        with placement_scope(clip_patcher.model, scope):
            with text_experiments(engine, enabled=not has_image_conditioning
                                  and native_text_path(engine, clip_patcher), experiments=not conservative):
                result = self._encode_conditioning(prompt, missing, has_image_conditioning, conservative,
                                                   experiments = not conservative and not has_image_conditioning
                                                   and native_text_path(engine, clip_patcher), token_chunks=token_chunks)
        if signature is None:
            return result
        if planned_scope is not None and signature != cache_signature(
                engine, clip_patcher, image_conditioning=has_image_conditioning,
                conservative=conservative, scope=planned_scope):
            # A changed option or revision invalidates retained results.
            # The current encode still follows its ordinary return contract.
            engine.prompt_cache.clear()
            hits.update(zip(missing, result))
            return [hits[line] for line in prompt]
        for line, cond in zip(missing, result):
            key = line if keys is None else keys.get(line)
            if key is not None and memory_management.host_pressure_level() == 0:
                engine.prompt_cache.remember(key, cond)
            hits[line] = cond
        if memory_management.host_pressure_level() != 0:
            engine.prompt_cache.clear()
        return [hits[line] for line in prompt]

    def _encode_conditioning(self, prompt, missing, has_image_conditioning, conservative, *, experiments=False, token_chunks=None):
        clip_patcher = self.forge_objects.clip.patcher
        device = clip_patcher.load_device
        from backend.single_gpu_fastpaths import single_gpu_flag
        from backend.model_specific.krea.krea_batch_policy import conditioning_reserve
        from backend.memory.placement.placement_scope import requested_scope
        reserve = (conditioning_reserve(missing, max(0, memory_management.minimum_inference_memory()
                                                     - memory_management.extra_reserved_memory()))
                   if not conservative and not has_image_conditioning and device.type == "cuda"
                   and single_gpu_flag("memory_safeguards") else None)
        if conservative:
            # Every admitted text retry goes through the common loader's
            # adaptive, strict placement scope, regardless of architecture.
            memory_management.load_model_gpu(clip_patcher)
        elif reserve is not None:
            # Let the shared loader free only the required capacity; it can
            # partially unload the denoiser instead of discarding all weights.
            memory_management.load_models_gpu([clip_patcher], memory_required=reserve,
                                               minimum_memory_required = reserve)
        else:
            active_bytes = clip_patcher.model_size() - sum(size for _, size in requested_scope(clip_patcher.model))
            workspace = memory_management.minimum_inference_memory()
            if not has_image_conditioning and device.type == "cuda":
                from backend.text_processing.krea_text_cache import native_text_path
                if native_text_path(self.text_processing_engine_qwen, clip_patcher):
                    workspace = text_workspace(clip_patcher, missing)
            # Reference conditioning already requests eviction of other models
            # below. Do not invent a fixed workspace for unaudited custom paths.
            headroom = active_bytes + workspace
            if any(model is not clip_patcher for model in memory_management.loaded_models()) and (
                has_image_conditioning or memory_management.get_free_memory(device) < headroom
            ):
                memory_management.unload_models_except([clip_patcher], device=device)
            memory_management.load_model_gpu(clip_patcher)

        if not prompt.is_negative_prompt:
            _references = [*self.ref_latents]
            if self.ini_latent is not None:
                _references.insert(0, self.ini_latent)
                self.ini_latent = None

            if opts.krea2_do_reference and bool(_references):
                return self.get_learned_conditioning_with_image(prompt, _references)
            else:
                dynamic_args.ref_latents.clear()

        from backend.text_processing.embedding_residency import bind_loaded_scope
        scope = requested_scope(clip_patcher.model)
        table_scope = scope if scope and scope[0][0] == "qwen3vl_4b.model.embed_tokens" and not has_image_conditioning else ()
        with bind_loaded_scope(clip_patcher, self.text_processing_engine_qwen.text_encoder, table_scope):
            if token_chunks is None:
                return self.text_processing_engine_qwen(missing, experiments=experiments)
            return self.text_processing_engine_qwen(missing, experiments=experiments, token_chunks=token_chunks)

    @torch.inference_mode()
    def get_learned_conditioning_with_image(self, prompt: list[str], images: list[torch.Tensor]):
        return self._condition_prepared_references(prompt, [self.encode_vision(image) for image in images])

    def _condition_prepared_references(self, prompt, prepared):
        images_vl = [v for v, _ in prepared]
        ref_latents = [r.squeeze(2) for _, r in prepared]
        dynamic_args.ref_latents = version_reference_latents(ref_latents, flag="krea_reference_cache")
        return self.text_processing_engine_qwen(prompt, images=images_vl)

    @torch.inference_mode()
    def encode_vision(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        samples = image.movedim(-1, 1)  # b, c, h, w

        _vision = resize_reference(samples, 1, 768).movedim(1, -1)[:, :, :, :3]

        s = resize_reference(samples)
        sample = self.forge_objects.vae.encode(s.movedim(1, -1)[:, :, :, :3], output_device=s.device)
        _latent = self.forge_objects.vae.first_stage_model.process_in(sample)

        return (_vision, _latent)

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        token_count = len(self.text_processing_engine_qwen.tokenize(prompt))
        return token_count, max(999, token_count)

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor):
        if opts.krea2_do_reference:
            self.store_reference(x[:1].movedim(1, -1).mul(0.5).add(0.5).cpu())

        if not dynamic_args.is_referencing:
            return super().encode_first_stage(x)

Krea2._forge_conditioning_replay_methods = (
    ("_get_learned_conditioning", Krea2._get_learned_conditioning),
    ("_encode_conditioning", Krea2._encode_conditioning),
)
