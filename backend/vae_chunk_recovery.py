"""Keep committed CPU image chunks after a later native VAE allocation OOM."""
import torch


def eligible(vae, samples, output_device):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (not single_gpu_flag("krea_comfy_memory") or type(samples) is not torch.Tensor
            or samples.ndim != (5 if vae.is_wan else 4) or samples.shape[0] < 2
            or vae.device.type != "cuda"
            or torch.device(output_device).type != "cpu" or torch.is_grad_enabled()
            or torch.compiler.is_compiling() or torch.is_autocast_enabled("cuda")
            or torch.cuda.is_current_stream_capturing()):
        return False
    from backend.patcher.vae import (VAE, _NATIVE_VAE_DECODE_MODEL,
        _NATIVE_VAE_TILED_METHODS, _NATIVE_VAE_VIDEO_TILED_METHODS,
        _NATIVE_VAE_PROCESS_INPUT, _NATIVE_VAE_PROCESS_OUTPUT)
    from backend.patcher.base import ModelPatcher
    from backend.nn.vae import (IntegratedAutoencoderKL, AutoencoderKLFlux2,
        _NATIVE_INTEGRATED_ENCODE, _NATIVE_INTEGRATED_DECODE,
        _NATIVE_FLUX2_ENCODE, _NATIVE_FLUX2_DECODE, _NATIVE_FLUX2_PREPROCESS, _NATIVE_FLUX2_POSTPROCESS)
    from backend.nn.wan_vae_2d import (Qwen2DVAE, _NATIVE_QWEN2D_ENCODE, _NATIVE_QWEN2D_DECODE,
        _NATIVE_QWEN2D_FLATTEN, _NATIVE_QWEN2D_RESTORE)
    from backend.sampling.invariant_cache import cache_dependencies_safe, native_bound_method
    p, m = vae.patcher, vae.first_stage_model
    if (type(vae) is not VAE or type(p) is not ModelPatcher or p.model is not m
            or p.patches or p.backup or p.weight_wrapper_patches or p.object_patches
            or p.object_patches_backup or p.force_cast_weights
            or p.model_options != {"transformer_options": {}}
            or getattr(p, "extra_model_patchers_during_sampling", None)
            or getattr(vae._decode_model, "__func__", None) is not _NATIVE_VAE_DECODE_MODEL
            or vae.process_input is not _NATIVE_VAE_PROCESS_INPUT or vae.process_output is not _NATIVE_VAE_PROCESS_OUTPUT
            or any(not native_bound_method(getattr(vae, name), original)
                   for name, original in _NATIVE_VAE_TILED_METHODS)
            or not cache_dependencies_safe(m)
            or any(getattr(layer, "weight_function", None) or getattr(layer, "bias_function", None)
                   or getattr(layer, "forge_force_cast_weights", False) for layer in m.modules())):
        return False
    if vae.is_wan:
        from backend.nn.wan_vae import WanVAE, _NATIVE_WAN_ENCODE, _NATIVE_WAN_DECODE
        from backend.wan_decode_transfer import native_wan_decode
        if (type(m) is not WanVAE
                or not native_wan_decode(vae, samples, "krea_comfy_memory", single_frame=False)
                or any(not native_bound_method(getattr(vae, name), original)
                       for name, original in _NATIVE_VAE_VIDEO_TILED_METHODS)):
            return False
        # Never splice a temporal feature map. Each retained item is an
        # entire independent video, and only complete videos are retried.
        originals = (_NATIVE_WAN_ENCODE, _NATIVE_WAN_DECODE)
    elif type(m) is IntegratedAutoencoderKL:
        originals = (_NATIVE_INTEGRATED_ENCODE, _NATIVE_INTEGRATED_DECODE)
    elif type(m) is AutoencoderKLFlux2:
        originals = (_NATIVE_FLUX2_ENCODE, _NATIVE_FLUX2_DECODE)
        if (IntegratedAutoencoderKL.encode is not _NATIVE_INTEGRATED_ENCODE
                or IntegratedAutoencoderKL.decode is not _NATIVE_INTEGRATED_DECODE
                or not native_bound_method(m.preprocess_decode, _NATIVE_FLUX2_PREPROCESS)
                or not native_bound_method(m.postprocess_encode, _NATIVE_FLUX2_POSTPROCESS)):
            return False
    elif type(m) is Qwen2DVAE:
        originals = (_NATIVE_QWEN2D_ENCODE, _NATIVE_QWEN2D_DECODE)
        if (not native_bound_method(m._flatten_frames, _NATIVE_QWEN2D_FLATTEN)
                or not native_bound_method(m._restore_frames, _NATIVE_QWEN2D_RESTORE)):
            return False
    else:
        return False
    return native_bound_method(m.encode, originals[0]) and native_bound_method(m.decode, originals[1])


def can_resume(output, completed, total):
    return (type(output) is torch.Tensor and output.device.type == "cpu"
            and 0 < completed < total and output.shape[0] == total)


def finish_remaining(output, completed, source, run, batch):
    """Only publish complete native/tiled chunks; never redo committed rows."""
    if not can_resume(output, completed, source.shape[0]) or batch < 1:
        raise ValueError("Invalid VAE recovery boundary")
    for start in range(completed, source.shape[0], batch):
        stop = min(start + batch, source.shape[0])
        part = run(source[start:stop])
        if part.shape != output[start:stop].shape or part.dtype != output.dtype or part.device != output.device:
            return None  # the caller can still take the ordinary full tiled fallback
        output[start:stop].copy_(part)
        del part
    return output
