"""Dedicated native video output; publish only complete clips."""
from contextlib import closing

import torch


class VideoInterrupted(Exception):
    pass


def check_active():
    from modules.shared import state
    if state.interrupted or state.skipped or state.stopping_generation:
        raise VideoInterrupted()


def direct_output_allowed(p):
    from modules import script_callbacks
    # Dedicated video has no image gallery or per-image script contract.
    # Preserve every ordinary path that requires materialized images.
    return (getattr(p, "_forge_video_request", None) is not None
            and p.scripts is None and p.n_iter == 1 and not p.is_api
            and not p.infinite_generation and not p.restore_faces
            and not p.save_samples(is_video=True)
            and not p._retain_all_pixels and not p._retain_all_latents
            and not getattr(p, "color_corrections", None)
            and not getattr(p, "mask_for_overlay", None)
            and not any(script_callbacks.callback_map.get(key) for key in
                        ("callbacks_before_image_saved", "callbacks_image_saved",
                         "callbacks_cfg_denoised", "callbacks_cfg_after_cfg")))


def rgb_frames(values, expected):
    from backend.vae.image_postprocessing import chw_to_uint8
    from modules import devices
    count = 0
    for value in values:
        check_active()
        if count >= expected or value.ndim != 3 or value.shape[0] != 3:
            raise RuntimeError("Video decoder returned unexpected frame geometry")
        devices.test_for_nans(value)
        yield chw_to_uint8(value.cpu().numpy())
        count += 1
    check_active()
    if count != expected:
        raise RuntimeError(f"Video decoder returned {count} of {expected} frames")


def save_normalized(p, values, info):
    from modules import images
    with closing(rgb_frames(values, p.batch_size)) as frames:
        sink = getattr(p._forge_video_request, "frame_sink", None)
        if sink is not None:
            sink(frames)
            check_active()
            return "progressive-section"
        return images.save_video(p, frames, fps=p._forge_video_request.fps, info=info,
                                 before_publish=check_active)


def try_causal_output(p, samples, info):
    """No full GPU or CPU float clip, and no retained RGB frame list.

    Failed CUDA decode may use the same sampled latents through the normal
    VAE/tile path. An interruption or encoder failure is not a CUDA retry.
    """
    from modules import shared
    from backend.diffusion_engine.base import ForgeDiffusionEngine
    from backend.diffusion_engine.wan import Wan
    from backend.model_specific.wan.video_memory import consume_decoded_video, decoded_chunk_to_host, native_video_vae
    from backend.memory.recovery.memory_errors import is_device_allocation_oom
    from backend.memory.recovery.cuda_oom_recovery import release_retry_memory
    from backend.sampling.invariant_cache import native_bound_method
    from backend.args import args
    from backend.performance.performance_profile import feature_value, component_scope

    if (not direct_output_allowed(p) or shared.opts.sd_vae_decode_method != "Full"
            or type(p.sd_model) is not Wan or type(samples) is not torch.Tensor
            or samples.ndim != 5 or samples.shape[0] != 1 or samples.shape[2] <= 1
            or not native_bound_method(p.sd_model.decode_first_stage, ForgeDiffusionEngine.decode_first_stage)
            or not native_bound_method(p.sd_model.decode_first_stage_pixels, ForgeDiffusionEngine.decode_first_stage_pixels)):
        return None
    vae = p.sd_model.forge_objects.vae
    if vae.output_channels != 3 or not native_video_vae(vae, samples):
        return None
    with component_scope(vae.device, "vae"):
        direct = bool(feature_value(args, "vae_direct_pixels")) and not any(
            getattr(args, key, None) is not None
            for key in ("multi_gpu_devices", "parallel_cfg", "parallel_batch"))

    def consume(chunks):
        def values():
            for chunk in chunks:
                check_active()
                pixels = vae.process_output(decoded_chunk_to_host(chunk))
                if not direct:
                    # Same signed-output and legacy dtype rounding as the
                    # normal decode_first_stage + CPU normalization.
                    pixels = pixels.mul_(2).sub_(1).to(samples.dtype).float().add_(1).mul_(.5)
                pixels.clamp_(0, 1)
                for frame in pixels[0].movedim(1, 0):
                    yield frame
                del pixels
        with closing(values()) as normalized:
            return save_normalized(p, normalized, info)

    try:
        latent = vae.first_stage_model.process_out(samples)
        return consume_decoded_video(vae, latent, consume)
    except Exception as error:
        if not is_device_allocation_oom(error, vae.device):
            raise
        from traceback import clear_frames
        clear_frames(error.__traceback__)
    release_retry_memory(vae.device)
    from backend import memory_management
    memory_management.logger.info("Causal video output ran out of device memory; reusing sampled latents for normal VAE recovery")
    return None
