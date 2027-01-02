"""Exact native VAE phase scopes and bounded stage transfer evidence."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import torch

from backend.vae.vae_phase_policy import phase_prefixes, select_phase_scope, native_vae_phase_layout

_REQUEST = ContextVar("forge_vae_residency_request", default=None)
_PLACEMENT = ContextVar("forge_vae_placement", default=None)


def native_vae_kind(vae, samples, flag):
    from backend import memory_management as mm
    from backend.args import args
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (not single_gpu_flag(flag) or vae.device.type != "cuda"
            or type(samples) is not torch.Tensor or samples.ndim != vae.latent_dim + 2
            or any(n <= 0 for n in samples.shape)
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.is_autocast_enabled("cuda") or torch.cuda.is_current_stream_capturing()
            or mm.vram_state not in (mm.VRAMState.NORMAL_VRAM, mm.VRAMState.LOW_VRAM)
            or any(getattr(args, name, False) for name in ("gpu_only", "highvram", "novram", "deterministic"))):
        return None
    from backend.patcher.base import ModelPatcher
    from backend.patcher.vae import (VAE, _NATIVE_VAE_PHASE_METHODS, _NATIVE_VAE_TILED_METHODS,
                                    _NATIVE_VAE_VIDEO_TILED_METHODS,
                                    _NATIVE_VAE_PROCESS_INPUT, _NATIVE_VAE_PROCESS_OUTPUT)
    from backend.nn.vae import (IntegratedAutoencoderKL, AutoencoderKLFlux2,
                                _NATIVE_INTEGRATED_ENCODE, _NATIVE_INTEGRATED_DECODE,
                                _NATIVE_FLUX2_ENCODE, _NATIVE_FLUX2_DECODE,
                                _NATIVE_FLUX2_PREPROCESS, _NATIVE_FLUX2_POSTPROCESS)
    from backend.nn.wan_vae_2d import (Qwen2DVAE, _NATIVE_QWEN2D_ENCODE, _NATIVE_QWEN2D_DECODE,
                                       _NATIVE_QWEN2D_FLATTEN, _NATIVE_QWEN2D_RESTORE)
    from backend.nn.wan_vae import WanVAE, _NATIVE_WAN_ENCODE, _NATIVE_WAN_DECODE
    from backend.nn import qwen21_vae
    from backend.sampling.invariant_cache import cache_dependencies_safe, native_bound_method
    model, p = vae.first_stage_model, vae.patcher
    layout = native_vae_phase_layout(model)
    if layout is None:
        return None
    kind = layout[0]
    if (type(vae) is not VAE or type(p) is not ModelPatcher or p.model is not model
            or p.load_device != vae.device or p.offload_device.type != "cpu"
            or p.patches or p.backup or p.weight_wrapper_patches or p.object_patches
            or p.object_patches_backup or p.force_cast_weights or p.weight_inplace_update
            or getattr(p, "extra_model_patchers_during_sampling", None)
            or p.model_options != {"transformer_options": {}}
            or (p.loaded_size() and model.current_weight_patches_uuid != p.patches_uuid)
            or vae.process_input is not _NATIVE_VAE_PROCESS_INPUT
            or vae.process_output is not _NATIVE_VAE_PROCESS_OUTPUT
            or any(not native_bound_method(getattr(vae, name), original) for name, original in
                   (*_NATIVE_VAE_PHASE_METHODS, *_NATIVE_VAE_TILED_METHODS, *_NATIVE_VAE_VIDEO_TILED_METHODS))
            or not cache_dependencies_safe(model)
            or any(getattr(m, "weight_function", None) or getattr(m, "bias_function", None)
                   or getattr(m, "forge_force_cast_weights", False) for m in model.modules())):
        return None
    if type(model) is IntegratedAutoencoderKL and not vae.temporal:
        originals = (_NATIVE_INTEGRATED_ENCODE, _NATIVE_INTEGRATED_DECODE)
    elif type(model) is AutoencoderKLFlux2 and not vae.temporal:
        originals = (_NATIVE_FLUX2_ENCODE, _NATIVE_FLUX2_DECODE)
        if (IntegratedAutoencoderKL.encode is not _NATIVE_INTEGRATED_ENCODE
                or IntegratedAutoencoderKL.decode is not _NATIVE_INTEGRATED_DECODE
                or not native_bound_method(model.preprocess_decode, _NATIVE_FLUX2_PREPROCESS)
                or not native_bound_method(model.postprocess_encode, _NATIVE_FLUX2_POSTPROCESS)):
            return None
    elif type(model) is Qwen2DVAE:
        originals = (_NATIVE_QWEN2D_ENCODE, _NATIVE_QWEN2D_DECODE)
        if (not native_bound_method(model._flatten_frames, _NATIVE_QWEN2D_FLATTEN)
                or not native_bound_method(model._restore_frames, _NATIVE_QWEN2D_RESTORE)):
            return None
    elif type(model) is WanVAE and vae.temporal:
        originals = (_NATIVE_WAN_ENCODE, _NATIVE_WAN_DECODE)
    elif type(model) is qwen21_vae.Wan22VAE:
        originals = (qwen21_vae._NATIVE_WAN22_ENCODE, qwen21_vae._NATIVE_WAN22_DECODE)
        if (qwen21_vae.patchify is not qwen21_vae._NATIVE_WAN22_PATCHIFY
                or qwen21_vae.unpatchify is not qwen21_vae._NATIVE_WAN22_UNPATCHIFY):
            return None
    else:
        return None
    if not (native_bound_method(model.encode, originals[0])
            and native_bound_method(model.decode, originals[1])):
        return None
    # Exact outer methods alone cannot prove the phase boundary if an
    # extension replaced an encoder/decoder subtree.
    if kind == "image":
        from backend.nn import vae as image_vae
        encoder, decoder = image_vae.Encoder, image_vae.Decoder
        ef, df = image_vae._NATIVE_IMAGE_ENCODER_FORWARD, image_vae._NATIVE_IMAGE_DECODER_FORWARD
    elif kind == "qwen2d":
        from backend.nn import wan_vae_2d as qwen2d
        encoder, decoder = qwen2d.QwenImageEncoder2D, qwen2d.QwenImageDecoder2D
        ef, df = qwen2d._NATIVE_QWEN2D_ENCODER_FORWARD, qwen2d._NATIVE_QWEN2D_DECODER_FORWARD
    elif kind == "wan":
        from backend.nn import wan_vae
        encoder, decoder = wan_vae.Encoder3d, wan_vae.Decoder3d
        ef, df = wan_vae._NATIVE_WAN_ENCODER_FORWARD, wan_vae._NATIVE_WAN_DECODER_FORWARD
        if (type(model.decoder) is not decoder
                or not native_bound_method(model.decoder.run_up, wan_vae._NATIVE_WAN_RUN_UP)):
            return None
    else:
        encoder, decoder = qwen21_vae.Encoder3d, qwen21_vae.Decoder3d
        ef, df = qwen21_vae._NATIVE_WAN22_ENCODER_FORWARD, qwen21_vae._NATIVE_WAN22_DECODER_FORWARD
    if (type(model.encoder) is not encoder or type(model.decoder) is not decoder
            or not native_bound_method(model.encoder.forward, ef)
            or not native_bound_method(model.decoder.forward, df)):
        return None
    return kind


def requested_vae_phase(vae, samples, *, encode):
    from backend import memory_management as mm
    from backend.memory.placement.placement_scope import applied_scope, build_scope
    from backend.model_specific.wan.wan_decoder_placement import scope_sources_on_cpu, single_frame_temporal_prefixes
    kind = native_vae_kind(vae, samples, "vae_phase_residency")
    if (kind is None and not encode and vae.temporal and type(samples) is torch.Tensor
            and samples.ndim == 5 and samples.shape[2] == 1):
        # Preserve the original independently gated one-frame Wan optimization.
        if native_vae_kind(vae, samples, "wan_decoder_residency") == "wan":
            kind = "wan"
    if kind is None:
        return ()
    model = vae.first_stage_model
    layout = native_vae_phase_layout(model)
    if layout is None:
        return ()
    prefixes = phase_prefixes(model, encode=encode, causal=layout[1])
    if not prefixes:
        return ()
    scope = build_scope(model, prefixes, mm.module_size)
    if kind == "wan" and not encode and samples.shape[2] == 1:
        from backend.model_specific.wan.wan_decode_transfer import native_wan_decode
        if native_wan_decode(vae, samples, "wan_decoder_residency"):
            from backend.nn.wan_vae import (Decoder3d, Resample, _NATIVE_WAN_DECODER_FORWARD,
                                            _NATIVE_WAN_RUN_UP, _NATIVE_WAN_RESAMPLE_FORWARD)
            extra = single_frame_temporal_prefixes(
                model.decoder, decoder_type=Decoder3d, resample_type=Resample,
                decoder_forward=_NATIVE_WAN_DECODER_FORWARD, run_up=_NATIVE_WAN_RUN_UP,
                resample_forward=_NATIVE_WAN_RESAMPLE_FORWARD)
            if extra:
                scope = build_scope(model, prefixes + extra, mm.module_size) or scope
    return select_phase_scope(scope, applied_scope(model), vae.patcher.loaded_size(),
                              lambda rows: scope_sources_on_cpu(model, rows))


def requested_2d_phase(vae, samples, *, encode):
    # Compatibility entry point; video callers use the common policy directly.
    return () if vae.temporal else requested_vae_phase(vae, samples, encode=encode)


class _PhaseRequest:
    def __init__(self, vae):
        self.vae = vae
        self.plan = None
        self.captures = 0


def vae_residency_request(function):
    """One local timing session per outer VAE invocation, including tiles."""
    @wraps(function)
    def invoke(vae, *args, **kwargs):
        from backend.performance.performance_profile import execution_component_scope
        if (type(vae).__module__, type(vae).__name__) != ("backend.patcher.vae", "VAE"):
            return scoped(vae, *args, **kwargs)
        with execution_component_scope(vae.device, "vae"):
            return scoped(vae, *args, **kwargs)

    def scoped(vae, *args, **kwargs):
        from backend.single_gpu_fastpaths import single_gpu_flag
        if not single_gpu_flag("experimental_memory_optimizations") or _REQUEST.get() is not None:
            return function(vae, *args, **kwargs)
        from backend.memory.residency.runtime_residency import _SESSION, sampling_residency_scope
        from backend.performance import profiler_enabled
        from modules.generation.conditioning.lora_schedule import blocks_parallel
        if (_SESSION.get() is not None or vae.device.type != "cuda"
                or torch.compiler.is_compiling() or torch.is_grad_enabled()
                or profiler_enabled() or blocks_parallel() or torch.cuda.is_current_stream_capturing()):
            return function(vae, *args, **kwargs)
        token = _REQUEST.set(_PhaseRequest(vae))
        try:
            with sampling_residency_scope():
                return function(vae, *args, **kwargs)
        finally:
            _REQUEST.reset(token)
    return invoke


@contextmanager
def vae_placement_request(vae, scope, *, encode):
    """Expose the exact active subtree only during its ordinary model load."""
    from backend.memory.placement.placement_scope import applied_scope
    request = _REQUEST.get()
    plan = None
    if request is not None and request.vae is vae:
        request.plan = None
        if scope and vae.vae_storage_dtype == vae.vae_dtype:
            model, patcher = vae.first_stage_model, vae.patcher
            phase = "encoder" if encode else "decoder"
            owner = getattr(model, phase)
            if all(type(p) is torch.nn.Parameter and p.dtype in (torch.float16, torch.bfloat16, torch.float32)
                   for p in owner.parameters()):
                plan = (patcher, owner, phase + ".", patcher.patches_uuid, tuple(scope), encode)
    token = _PLACEMENT.set(plan)
    try:
        yield
        if plan is not None and applied_scope(vae.first_stage_model) == plan[4]:
            request.plan = plan
    finally:
        _PLACEMENT.reset(token)


def vae_placement_plan(patcher):
    from backend.memory.placement.placement_scope import applied_scope
    plan = _PLACEMENT.get()
    if (plan is not None and plan[0] is patcher and patcher.patches_uuid == plan[3]
            and applied_scope(patcher.model) == plan[4]):
        return plan[1], plan[2]
    return None


@contextmanager
def vae_stage_capture(vae, samples, *, encode, streaming=False):
    from backend.memory.placement.placement_scope import applied_scope
    request = _REQUEST.get()
    plan = request.plan if request is not None and request.vae is vae else None
    # The event owner bounds pending timing and saturates each module's
    # evidence independently. Do not stop safe stage prefetch after four
    # images/tiles merely because early chunks have completed.
    if (plan is None or plan[0] is not vae.patcher
            or plan[3] != vae.patcher.patches_uuid or plan[4] != applied_scope(vae.first_stage_model)
            or encode != plan[5] or not getattr(vae.first_stage_model, "model_lowvram", False)):
        yield
        return
    from backend.memory.residency.runtime_residency import capture_residency
    from backend.vae.transfer.vae_stage_prefetch import vae_prefetch_scope
    kind = native_vae_kind(vae, samples, "experimental_memory_optimizations")
    if kind is None:
        yield
        return
    request.captures += 1
    with capture_residency(plan[1], vae.device, plan[3], prefixes=("",)), \
            vae_prefetch_scope(vae, samples, plan[1], kind, encode, streaming=streaming):
        yield
