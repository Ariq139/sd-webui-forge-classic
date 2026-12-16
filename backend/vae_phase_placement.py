"""Guarded phase-only placement for native image VAEs."""
import torch

from backend.vae_phase_policy import phase_prefixes


def requested_2d_phase(vae, samples, *, encode):
    from backend import memory_management as mm
    from backend.args import args
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (not single_gpu_flag("vae_phase_residency") or vae.is_wan or vae.device.type != "cuda"
            or type(samples) is not torch.Tensor or samples.ndim != 4
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.is_autocast_enabled("cuda") or torch.cuda.is_current_stream_capturing()
            or mm.vram_state not in (mm.VRAMState.NORMAL_VRAM, mm.VRAMState.LOW_VRAM)
            or any(getattr(args, name, False) for name in ("gpu_only", "highvram", "novram", "deterministic"))):
        return ()
    from backend.patcher.base import ModelPatcher
    from backend.nn.vae import (IntegratedAutoencoderKL, AutoencoderKLFlux2,
                                _NATIVE_INTEGRATED_ENCODE, _NATIVE_INTEGRATED_DECODE,
                                _NATIVE_FLUX2_ENCODE, _NATIVE_FLUX2_DECODE,
                                _NATIVE_FLUX2_PREPROCESS, _NATIVE_FLUX2_POSTPROCESS)
    from backend.nn.wan_vae_2d import (Qwen2DVAE, _NATIVE_QWEN2D_ENCODE, _NATIVE_QWEN2D_DECODE,
                                       _NATIVE_QWEN2D_FLATTEN, _NATIVE_QWEN2D_RESTORE)
    from backend.sampling.invariant_cache import cache_dependencies_safe, native_bound_method
    from backend.placement_scope import applied_scope, build_scope
    from backend.wan_decoder_placement import scope_sources_on_cpu
    model, p = vae.first_stage_model, vae.patcher
    if (type(p) is not ModelPatcher or p.model is not model
            or p.load_device != vae.device or p.offload_device.type != "cpu"
            or p.patches or p.backup or p.weight_wrapper_patches or p.object_patches
            or p.object_patches_backup or p.force_cast_weights
            or p.model_options != {"transformer_options": {}}
            or not cache_dependencies_safe(model)
            or any(getattr(m, "weight_function", None) or getattr(m, "bias_function", None)
                   or getattr(m, "forge_force_cast_weights", False) for m in model.modules())):
        return ()
    if type(model) is IntegratedAutoencoderKL:
        originals = (_NATIVE_INTEGRATED_ENCODE, _NATIVE_INTEGRATED_DECODE)
    elif type(model) is AutoencoderKLFlux2:
        originals = (_NATIVE_FLUX2_ENCODE, _NATIVE_FLUX2_DECODE)
        if (IntegratedAutoencoderKL.encode is not _NATIVE_INTEGRATED_ENCODE
                or IntegratedAutoencoderKL.decode is not _NATIVE_INTEGRATED_DECODE
                or not native_bound_method(model.preprocess_decode, _NATIVE_FLUX2_PREPROCESS)
                or not native_bound_method(model.postprocess_encode, _NATIVE_FLUX2_POSTPROCESS)):
            return ()
    elif type(model) is Qwen2DVAE:
        originals = (_NATIVE_QWEN2D_ENCODE, _NATIVE_QWEN2D_DECODE)
        if (not native_bound_method(model._flatten_frames, _NATIVE_QWEN2D_FLATTEN)
                or not native_bound_method(model._restore_frames, _NATIVE_QWEN2D_RESTORE)):
            return ()
    else:
        return ()
    if (not native_bound_method(model.encode, originals[0])
            or not native_bound_method(model.decode, originals[1])):
        return ()
    prefixes = phase_prefixes(model, encode=encode)
    scope = build_scope(model, prefixes, mm.module_size)
    previous = applied_scope(model)
    loaded = getattr(model, "model_loaded_weight_memory", 0)
    if not previous:
        # Do not evict a warm unscoped VAE merely to narrow its placement.
        if loaded or not scope_sources_on_cpu(model, scope):
            return ()
    return scope
