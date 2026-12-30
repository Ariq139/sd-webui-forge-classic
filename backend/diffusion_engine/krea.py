from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.prompt_parser import SdConditioning

import torch
from huggingface_guess import model_list

from backend import memory_management
from backend.cuda_oom_recovery import (managed_conditioning, is_cuda_allocation_oom,
                                       retry_environment, conservative_placement)
from backend.adaptive_oom_budget import adaptive_reserve, failure_memory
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

    def clear_raw_conditioning_cache(self):
        super().clear_raw_conditioning_cache()
        self.text_processing_engine_qwen.prompt_cache.clear()
        from backend.krea_txt2img_cache import clear_persistent_krea_outputs
        clear_persistent_krea_outputs(self.forge_objects.unet.model.diffusion_model)

    @managed_conditioning
    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: "SdConditioning"):
        initial_latent = self.ini_latent
        reference_latents = list(dynamic_args.ref_latents)
        started = perf_counter()
        try:
            result = self._get_learned_conditioning(prompt)
            memory_management.logger.info("Krea conditioning completed in %.2fs", perf_counter() - started)
            return result
        except Exception as error:
            if not memory_management.is_oom(error):
                raise
            typed_cuda_oom = is_cuda_allocation_oom(error)
            failure = failure_memory(error) if typed_cuda_oom else None
        # Release the failed call's traceback before freeing memory and retrying.
        self.ini_latent = initial_latent
        dynamic_args.ref_latents = list(reference_latents)
        clip_patcher = self.forge_objects.clip.patcher
        from backend.text_processing.krea_text_cache import native_text_path
        # The ordinary extension/reference fallback keeps its old call shape.
        # Only the exact native text path uses the stricter second attempt.
        strict_retry = (typed_cuda_oom and type(self) is Krea2 and initial_latent is None
                        and not self.ref_latents and not reference_latents
                        and clip_patcher.load_device.type == "cuda"
                        and clip_patcher.offload_device.type == "cpu"
                        and retry_environment(clip_patcher.load_device)
                        and memory_management.vram_state in (
                            memory_management.VRAMState.NORMAL_VRAM, memory_management.VRAMState.LOW_VRAM)
                        and getattr(self._get_learned_conditioning, "__func__", None) is _NATIVE_GET_CONDITIONING
                        and getattr(self._encode_conditioning, "__func__", None) is _NATIVE_ENCODE_CONDITIONING
                        and native_text_path(self.text_processing_engine_qwen, clip_patcher))
        devices = {clip_patcher.load_device}
        unet = self.forge_objects.unet
        if hasattr(unet, "secondary_device"):
            devices.update((unet.load_device, unet.secondary_device))
        cleanup_errors = []
        for device in devices:
            try:
                memory_management.unload_models_except([] if strict_retry else [clip_patcher], device=device)
            except Exception as error:
                cleanup_errors.append(error)
                memory_management.logger.exception("Failed to release models on %s before Krea conditioning retry", device)
        try:
            memory_management.soft_empty_cache(force=True)
        except Exception as error:
            cleanup_errors.append(error)
            memory_management.logger.exception("Failed to clear the cache before Krea conditioning retry")
        if cleanup_errors:
            raise RuntimeError("Krea conditioning retry aborted because memory cleanup failed") from cleanup_errors[0]
        try:
            if strict_retry:
                with conservative_placement("text", failure=failure):
                    result = self._get_learned_conditioning(prompt, conservative=True, strict_retry=True)
            else:
                result = self._get_learned_conditioning(prompt, conservative=True)
            memory_management.logger.info("Krea conditioning completed after OOM retry in %.2fs", perf_counter() - started)
            return result
        except Exception as error:
            self.ini_latent = initial_latent
            dynamic_args.ref_latents = list(reference_latents)
            if memory_management.is_oom(error):
                if strict_retry and isinstance(error, torch.cuda.OutOfMemoryError):
                    from traceback import clear_frames
                    clear_frames(error.__traceback__)
                # No further retry is possible. Release the encoder too so a
                # failed conditioning pass does not occupy both devices.
                for device in devices:
                    try:
                        memory_management.unload_models_except([], device=device)
                    except Exception:
                        memory_management.logger.exception("Failed to release models on %s after Krea conditioning OOM", device)
                try:
                    memory_management.soft_empty_cache(force=True)
                except Exception:
                    memory_management.logger.exception("Failed to clear the cache after Krea conditioning OOM")
            raise

    def _get_learned_conditioning(self, prompt: "SdConditioning", *, conservative=False, strict_retry=False):
        clip_patcher = self.forge_objects.clip.patcher
        has_image_conditioning = self.ini_latent is not None or bool(self.ref_latents)
        from backend.placement_scope import placement_scope
        from backend.text_processing.krea_text_cache import cache_signature, text_placement, native_text_path
        from backend.text_processing.krea_text_experiments import text_experiments
        from backend.text_processing.embedding_residency import extend_krea_scope
        from backend.single_gpu_fastpaths import single_gpu_flag
        engine = self.text_processing_engine_qwen
        # Plan the experimental placement once, so cache lookup and any
        # subsequent miss use the same decoder and placement contract.
        planned_scope = None
        if single_gpu_flag("krea_comfy_memory") and not has_image_conditioning and not conservative:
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
        from backend.krea_reference_preparation import reference_admitted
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
                                                   and native_text_path(engine, clip_patcher), token_chunks=token_chunks,
                                                   **({"strict_retry": True} if strict_retry else {}))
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

    def _encode_conditioning(self, prompt, missing, has_image_conditioning, conservative, *, experiments=False, token_chunks=None, strict_retry=False):
        clip_patcher = self.forge_objects.clip.patcher
        device = clip_patcher.load_device
        from backend.single_gpu_fastpaths import single_gpu_flag
        from backend.krea_batch_policy import conditioning_reserve
        from backend.placement_scope import requested_scope
        reserve = (conditioning_reserve(missing, max(0, memory_management.minimum_inference_memory()
                                                     - memory_management.extra_reserved_memory()))
                   if not conservative and not has_image_conditioning and device.type == "cuda"
                   and single_gpu_flag("memory_safeguards") else None)
        if strict_retry:
            # The shared loader plans an adaptive reserve from this retry's
            # failure evidence, native geometry and reclaimed device capacity.
            memory_management.load_models_gpu([clip_patcher], strict_minimum_memory=True)
        elif reserve is not None:
            # Let the shared loader free only the required capacity; it can
            # partially unload the denoiser instead of discarding all weights.
            memory_management.load_models_gpu([clip_patcher], memory_required=reserve,
                                               minimum_memory_required = reserve)
        else:
            active_bytes = clip_patcher.model_size() - sum(size for _, size in requested_scope(clip_patcher.model))
            # Keep the old reference/custom-path eviction guard. It is not
            # the strict recovery reservation and has no native geometry proof.
            workspace = max(4 * 1024**3, memory_management.minimum_inference_memory())
            from backend.text_processing.krea_text_cache import native_text_path
            if (not has_image_conditioning and device.type == "cuda"
                    and native_text_path(self.text_processing_engine_qwen, clip_patcher)):
                workspace = adaptive_reserve(clip_patcher, text=True, prompt=missing, retry=False)
                workspace += memory_management.extra_reserved_memory()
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

_NATIVE_GET_CONDITIONING = Krea2._get_learned_conditioning
_NATIVE_ENCODE_CONDITIONING = Krea2._encode_conditioning
