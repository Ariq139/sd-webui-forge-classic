"""Full-frame group statistics and bounded, halo-correct spatial convolutions.

The native checkpoint parameters are never mutated. Keep the original
normalization-to-activation dtype boundary. Reduction/convolution kernel
differences still require tolerance-based CUDA validation; opt-in only.
"""
import torch
import torch.nn.functional as F

MIB = 1024**2
_NATIVE_CONV = torch.nn.Conv2d.forward
_NATIVE_NORM = torch.nn.GroupNorm.forward


def strip_ranges(height, rows):
    for start in range(0, height, rows):
        stop = min(height, start + rows)
        yield start, stop, max(0, start - 1), min(height, stop + 1), int(start == 0), int(stop == height)


def native_norm_conv(x, norm, conv, rows, ck):
    stats = ck.group_norm_stats3d(x.unsqueeze(2), norm.num_groups, norm.eps)
    out = torch.empty((x.shape[0], conv.out_channels, *x.shape[2:]), device=x.device,
                      dtype = x.dtype, memory_format=torch.channels_last)
    for a, b, lo, hi, top, bottom in strip_ranges(x.shape[2], rows):
        # Normalize into the original compute dtype before SiLU. Fusing
        # SiLU into the normalization kernel skips this FP16/BF16 rounding
        # boundary; keep it explicit, in place, without a second tile.
        padded = ck.group_norm_silu_pad3d(x[:, :, lo:hi].unsqueeze(2), norm.weight, norm.bias,
            norm.num_groups, norm.eps, [1, 1, top, bottom, 0], False, zero_pad=True, stats=stats)
        F.silu(padded, inplace=True)
        piece = F.conv2d(padded.squeeze(2), conv.weight, conv.bias)
        out[:, :, a:b].copy_(piece)
        del padded, piece
    return out


def try_fused_norm_conv(x, norm, conv, activation, owner):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (not single_gpu_flag("remaining_experiments") or type(x) is not torch.Tensor
            or not x.is_cuda or x.ndim != 4 or x.dtype not in (torch.float16, torch.bfloat16)
            or not x.is_contiguous(memory_format=torch.channels_last) or x.data_ptr() % 16
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(x.device.type)
            or torch.version.hip is not None or type(activation) is not torch.nn.SiLU):
        return None
    from backend.operations import ForgeOperations
    from backend.execution.workspace.tokenwise_workspace import resident_plain
    if (type(norm) not in (torch.nn.GroupNorm, ForgeOperations.GroupNorm)
            or type(conv) not in (torch.nn.Conv2d, ForgeOperations.Conv2d)
            or norm.weight is None or norm.bias is None
            or norm.num_channels != x.shape[1] or x.shape[1] % 8 or x.shape[1] > 2048
            or x.shape[1] % norm.num_groups or norm.num_groups > 1024
            or conv.in_channels != x.shape[1] or conv.kernel_size != (3, 3)
            or conv.stride != (1, 1) or conv.padding != (1, 1)
            or conv.dilation != (1, 1) or conv.groups != 1 or conv.padding_mode != "zeros"
            or not resident_plain(owner, x)):
        return None
    if type(norm) is torch.nn.GroupNorm and getattr(norm.forward, "__func__", None) is not _NATIVE_NORM:
        return None
    if type(conv) is torch.nn.Conv2d and getattr(conv.forward, "__func__", None) is not _NATIVE_CONV:
        return None
    # Forge convolution/norm wrappers can be monkeypatched independently.
    if (type(norm) is ForgeOperations.GroupNorm and getattr(norm.forward, "__func__", None) is not _FORGE_NORM
            or type(conv) is ForgeOperations.Conv2d and getattr(conv.forward, "__func__", None) is not _FORGE_CONV
            or getattr(activation.forward, "__func__", None) is not _NATIVE_SILU):
        return None
    batch, channels, height, width = x.shape
    elem = x.element_size()
    rows = min(height, 16 * MIB // max(1, batch * width * (channels + conv.out_channels) * elem))
    if rows < 2 or rows >= height or (height + rows - 1) // rows > 32:
        return None
    result_bytes = batch * conv.out_channels * height * width * elem
    stats_bytes = 8 * batch * channels * ((height * width + 1023) // 1024)
    native = result_bytes + x.numel() * elem
    # A multi-batch spatial slice may require a contiguous input copy in
    # Kitchen. Include it, and use the larger of stats/stripe live peaks.
    slice_copy = batch * (rows + 2) * width * channels * elem
    stripes = batch * (rows + 2) * (width + 2) * (channels + conv.out_channels) * elem
    bounded = max(stats_bytes, result_bytes + 8 * batch * norm.num_groups + slice_copy + stripes)
    from backend.memory.pressure.optional_memory_policy import use_bounded_workspace
    if not use_bounded_workspace(x.device, native, bounded, 384 * MIB):
        return None
    from backend.quantization.layouts.kitchen_compat import native_abi_enabled
    if not native_abi_enabled():
        return None
    from backend.quant_ops import ck
    try:
        from comfy_kitchen import registry
        from comfy_kitchen.exceptions import NoCapableBackendError
    except (ImportError, AttributeError):
        return None
    try:
        if registry.get_capable_backend("group_norm_stats3d", {"x": x.unsqueeze(2), "num_groups": norm.num_groups, "eps": norm.eps}) != "cuda":
            return None
        if registry.get_capable_backend("group_norm_silu_pad3d", {"x": x.unsqueeze(2), "weight": norm.weight,
                "bias": norm.bias, "num_groups": norm.num_groups, "eps": norm.eps, "pad": [1,1,1,1,0],
                "silu": False, "zero_pad": True, "stats": None, "out": None}) != "cuda":
            return None
    except (AttributeError, NoCapableBackendError):
        return None
    from backend.model_specific.krea.krea_batch_policy import try_readonly_optional
    from backend.performance import record_region

    def run():
        with record_region("forge::vae_fused_spatial_strips"):
            return native_norm_conv(x, norm, conv, rows, ck)
    return try_readonly_optional(run, feature="vae_fused_spatial_strips")


from backend.operations import ForgeOperations
_FORGE_CONV = ForgeOperations.Conv2d.forward
_FORGE_NORM = ForgeOperations.GroupNorm.forward
_NATIVE_SILU = torch.nn.SiLU.forward


def upsample_conv_weight(weight):
    """Compose nearest 2x expansion and a standard 3x3 convolution."""
    import torch.nn.functional as F
    flipped = weight.transpose(0, 1).flip(-1, -2).float()
    result = (F.pad(flipped, (0, 1, 0, 1)) + F.pad(flipped, (1, 0, 0, 1))
              + F.pad(flipped, (0, 1, 1, 0)) + F.pad(flipped, (1, 0, 1, 0)))
    return result.to(weight.dtype)
