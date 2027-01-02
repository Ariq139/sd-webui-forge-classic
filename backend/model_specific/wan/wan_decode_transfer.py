"""Opt-in placement and dense single-frame kernels for the native Wan VAE."""
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.nn.functional as F

from backend.model_specific.wan.wan_decoder_placement import (decoder_scope, scope_sources_on_cpu,
                                           single_frame_temporal_prefixes)

_SINGLE_FRAME = ContextVar("forge_wan_single_frame_decode", default=False)


def native_wan_decode(vae, samples, flag, *, single_frame=True):
    from backend import memory_management as mm
    from backend.args import args
    from backend.nn.wan_vae import WanVAE, _NATIVE_WAN_DECODE
    from backend.patcher.base import ModelPatcher
    from backend.sampling.invariant_cache import cache_dependencies_safe, native_bound_method
    from backend.single_gpu_fastpaths import single_gpu_flag

    p, model = vae.patcher, vae.first_stage_model
    return (single_gpu_flag(flag) and vae.temporal
            and type(model) is WanVAE and type(p) is ModelPatcher and p.model is model
            and native_bound_method(model.decode, _NATIVE_WAN_DECODE)
            and p.load_device == vae.device and p.load_device.type == "cuda"
            and p.offload_device.type == "cpu"
            and mm.vram_state in (mm.VRAMState.NORMAL_VRAM, mm.VRAMState.LOW_VRAM)
            and not any(getattr(args, name, False) for name in ("gpu_only", "highvram", "novram", "deterministic"))
            and type(samples) is torch.Tensor and samples.ndim == 5
            and samples.shape[2] > 0 and (not single_frame or samples.shape[2] == 1)
            and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and not torch.is_autocast_enabled("cuda") and not torch.cuda.is_current_stream_capturing()
            and not p.patches and not p.backup and not p.weight_wrapper_patches
            and not p.object_patches and not p.object_patches_backup and not p.force_cast_weights
            and p.model_options == {"transformer_options": {}}
            and cache_dependencies_safe(model)
            and not any(getattr(m, "weight_function", None) or getattr(m, "bias_function", None)
                        or getattr(m, "forge_force_cast_weights", False) for m in model.modules()))


def requested_decoder_scope(vae, samples):
    from backend import memory_management as mm
    from backend.memory.placement.placement_scope import applied_scope
    if not native_wan_decode(vae, samples, "wan_decoder_residency"):
        return ()
    model = vae.first_stage_model
    from backend.nn.wan_vae import (Decoder3d, Resample, _NATIVE_WAN_DECODER_FORWARD,
                                    _NATIVE_WAN_RUN_UP, _NATIVE_WAN_RESAMPLE_FORWARD)
    extra = single_frame_temporal_prefixes(
        model.decoder, decoder_type = Decoder3d, resample_type=Resample,
        decoder_forward = _NATIVE_WAN_DECODER_FORWARD, run_up=_NATIVE_WAN_RUN_UP,
        resample_forward = _NATIVE_WAN_RESAMPLE_FORWARD)
    scope = decoder_scope(model, mm.module_size, extra)
    # A model placed externally, outside Forge's accounting, must not have
    # GPU weights silently subtracted from the placement estimate.
    if not applied_scope(model):
        if getattr(model, "model_loaded_weight_memory", 0) or not scope_sources_on_cpu(model, scope):
            # A warm unscoped VAE would be unloaded solely to narrow its
            # placement. Keep it and let ordinary partial eviction work.
            return ()
    return scope


@contextmanager
def single_frame_decode(vae, samples):
    token = _SINGLE_FRAME.set(native_wan_decode(vae, samples, "wan_single_frame_conv2d"))
    try:
        yield
    finally:
        _SINGLE_FRAME.reset(token)


def last_temporal_kernel(weight):
    # Materialize the spatial slice on its source device BEFORE H2D.
    return weight.select(2, weight.shape[2] - 1).contiguous()


def spatial_conv(x, weight, bias, stride, padding, dilation, groups):
    return F.conv2d(x.squeeze(2), weight, bias, stride, padding, dilation, groups).unsqueeze(2)


def single_frame_geometry(layer, x):
    return (x.ndim == 5 and x.shape[2] == 1
            and layer.padding_mode == "zeros" and layer.padding[0] == 0
            and layer.stride[0] == layer.dilation[0] == 1
            and layer._padding == layer.kernel_size[0] - 1)


def try_single_frame_conv(layer, x):
    if (not _SINGLE_FRAME.get() or not x.is_cuda or not single_frame_geometry(layer, x)
            or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.is_autocast_enabled("cuda") or torch.cuda.is_current_stream_capturing()
            or layer.weight_function or layer.bias_function
            or getattr(layer, "weight_scale", None) is not None
            or getattr(layer, "forge_force_cast_weights", False)
            or layer._forward_hooks or layer._forward_pre_hooks):
        return None
    from backend.memory.transfer.weight_prefetch import has_prefetched_weights
    if has_prefetched_weights((layer,)):
        return None
    w, b = layer.weight, layer.bias
    if (type(w) not in (torch.Tensor, torch.nn.Parameter) or w.layout != torch.strided
            or w.ndim != 5 or w.dtype != x.dtype
            or w.device.type != "cpu"
            or "_conv_forward" in vars(layer)
            or b is not None and (type(b) not in (torch.Tensor, torch.nn.Parameter)
                                  or b.dtype != x.dtype or b.device.type != "cpu" and b.device != x.device)):
        return None
    from backend.performance import record_region
    # A blocking H2D copy intentionally keeps pageable slice owners alive
    # without changing the existing model pin/transfer ticket accounting.
    with record_region("forge::wan_temporal_slice_prepare"):
        weight = last_temporal_kernel(w).to(device=x.device)
        bias = None if b is None else b.to(device=x.device)
    from backend import memory_management as mm
    # Keep the original cuDNN workaround and its bias/TF32 contract.
    # Resident weights also stay on the original path (no GPU repacking).
    if mm.NVIDIA_CONV3D_WORKAROUND and weight.dtype in (torch.float16, torch.bfloat16):
        with record_region("forge::wan_single_frame_conv3d_slice"):
            return layer._conv_forward(x, weight.unsqueeze(2), bias, autopad="causal_zero")
    with record_region("forge::wan_single_frame_conv2d"):
        return spatial_conv(x, weight, bias, layer.stride[1:], layer.padding[1:],
                            layer.dilation[1:], layer.groups)
