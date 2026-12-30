"""Opt-in FLUX RMSNorm, adjacent-pair RoPE and joint QKV assembly."""
import math

import torch
import torch.nn.functional as F

from backend.model_specific.flux.flux_attention_assembly import assembly_geometry, _SAFE_OPTIONS


def rope_geometry(text, image, pe, scales, eps):
    geometry = assembly_geometry(text, image)
    if geometry is None:
        return None
    b, h, lt, li, d, size = geometry
    x = text[0]
    if (d not in (32, 64, 128, 256) or type(pe) is not torch.Tensor
            or pe.device != x.device or pe.dtype != torch.float32 or pe.requires_grad
            or pe.ndim != 6 or pe.shape[0] not in (1, b)
            or tuple(pe.shape[1:]) != (1, lt + li, d // 2, 2, 2)
            or any(s < 0 for s in pe.stride())
            or sum((n - 1) * s for n, s in zip(pe.shape, pe.stride())) >= 2**31
            or len(scales) != 4 or len(eps) != 4):
        return None
    if any(type(w) not in (torch.Tensor, torch.nn.Parameter) or w.device != x.device
           or w.dtype != x.dtype or w.shape != (d,) or not w.is_contiguous()
           or w.requires_grad for w in scales):
        return None
    if any(type(e) not in (float, int) or not math.isfinite(e) or e <= 0 for e in eps):
        return None
    return geometry


def rope_assembly_reference(text, image, pe, scales, eps):
    """Unfused oracle using the original norm rounding and 2x2 rotary matrices."""
    result = []
    for plane in (0, 1):
        a = F.rms_norm(text[plane], (text[plane].shape[-1],), scales[plane], eps[plane])
        b = F.rms_norm(image[plane], (image[plane].shape[-1],), scales[plane + 2], eps[plane + 2])
        joined = torch.cat((a, b), dim=2)
        pairs = joined.float().unflatten(-1, (-1, 2))
        out = torch.addcmul(pe[..., 0] * pairs[..., 0, None], pe[..., 1], pairs[..., 1, None])
        result.append(out.flatten(-2).to(joined.dtype))
    result.append(torch.cat((text[2], image[2]), dim=2))
    return tuple(result)


def try_flux_rms_rope_assembly(text, image, pe, scales, eps, options):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (not single_gpu_flag("fused_flux_rms_rope_assembly")
            or single_gpu_flag("flux_fused_qk_rope") or torch.is_grad_enabled()
            or torch.compiler.is_compiling() or type(options) is not dict or options.keys() - _SAFE_OPTIONS):
        return None
    geometry = rope_geometry(text, image, pe, scales, eps)
    if geometry is None:
        return None
    x = text[0]
    if (not x.is_cuda or torch.is_autocast_enabled(x.device.type)
            or torch.cuda.get_device_capability(x.device) != (8, 6)
            or torch.cuda.mem_get_info(x.device)[0] < 384 * 1024**2 + geometry[-1]):
        return None
    try:
        from backend.model_specific.flux.flux_rope_assembly_kernel import launch
    except ImportError:
        return None
    from backend.performance import record_region
    with record_region("forge::flux_rms_rope_assembly"):
        return launch(text, image, pe, scales, eps, geometry[:-1])
