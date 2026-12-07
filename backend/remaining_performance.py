"""Bounded, opt-in experiments shared by the remaining performance paths."""
import torch


def lora_addmm(output, hidden, up, scale):
    flat = output.reshape(-1, output.shape[-1])
    rows = hidden.reshape(-1, hidden.shape[-1])
    return torch.addmm(flat, rows, up.t(), alpha=scale).reshape_as(output)


def try_lora_addmm(output, hidden, up, scale):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (not single_gpu_flag("remaining_experiments")
            or not all(type(t) in (torch.Tensor, torch.nn.Parameter) for t in (output, hidden, up))
            or not output.is_cuda or output.dtype not in (torch.float16, torch.bfloat16)
            or not all(t.dtype == output.dtype and t.device == output.device and t.is_contiguous()
                       for t in (hidden, up))
            or not output.is_contiguous() or output.ndim < 2 or hidden.ndim != output.ndim
            or up.ndim != 2 or output.shape[:-1] != hidden.shape[:-1]
            or (output.shape[-1], hidden.shape[-1]) != tuple(up.shape)
            or torch.is_grad_enabled() or torch.is_autocast_enabled(output.device.type)
            or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()):
        return None
    # The fused GEMM changes rounding relative to separate scale and addition.
    # Keep the existing activation-space path as the non-experimental baseline.
    return lora_addmm(output, hidden, up, scale)


def feather_mask(shape, feathers, *, dtype, device):
    """Use original scalar operation order, including overlapping feathers."""
    mask = torch.ones((1, 1, *shape), dtype=dtype, device=device)
    for dim, feather in enumerate(feathers, 2):
        if feather >= mask.shape[dim]:
            continue
        for t in range(feather):
            a = (t + 1) / feather
            mask.narrow(dim, t, 1).mul_(a)
            mask.narrow(dim, mask.shape[dim] - 1 - t, 1).mul_(a)
    return mask


def preview_uint8(image):
    """Preserve legacy preview multiply, round, clamp, and conversion order."""
    return (image * 255.0).round_().clamp_(0.0, 255.0).to(torch.uint8)


def packed_row_view(data, nrows, width, block_size, block_bytes):
    if (data.dtype != torch.uint8 or not data.is_contiguous()
            or nrows <= 0 or width <= 0 or block_size <= 0 or width % block_size):
        return None
    row_bytes = width // block_size * block_bytes
    if data.numel() != nrows * row_bytes:
        return None
    return data.reshape(nrows, row_bytes)


def gather_packed_rows(rows, indices):
    if indices.dtype not in (torch.int32, torch.int64) or indices.numel() == 0:
        return None
    ids = indices.detach().to(device="cpu", dtype=torch.long).flatten()
    if ids.min().item() < 0 or ids.max().item() >= rows.shape[0]:
        return None
    unique, inverse = torch.unique(ids, sorted=True, return_inverse=True)
    return rows.index_select(0, unique), inverse.reshape(indices.shape)


def upsample_conv_weight(weight):
    """Compose nearest 2x expansion and a standard 3x3 convolution."""
    import torch.nn.functional as F
    flipped = weight.transpose(0, 1).flip(-1, -2).float()
    result = (F.pad(flipped, (0, 1, 0, 1)) + F.pad(flipped, (1, 0, 0, 1))
              + F.pad(flipped, (0, 1, 1, 0)) + F.pad(flipped, (1, 0, 1, 0)))
    return result.to(weight.dtype)


def eager_int8_epilogue(acc, row_scale, weight_scale, bias, dtype):
    combined = row_scale.to(device=acc.device, dtype=torch.float32) * weight_scale
    output = (acc.float() * combined).to(dtype)
    if bias is not None:
        output = output + bias.to(device=output.device, dtype=dtype).reshape(1, -1)
    return output
