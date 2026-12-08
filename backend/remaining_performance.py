"""Bounded, opt-in experiments shared by the remaining performance paths."""
import torch


def lora_addmm(output, hidden, up, scale):
    flat = output.reshape(-1, output.shape[-1])
    rows = hidden.reshape(-1, hidden.shape[-1])
    return torch.addmm(flat, rows, up.t(), alpha=scale).reshape_as(output)


def try_lora_addmm(output, hidden, up, scale, *, owned_output=False):
    from backend.single_gpu_fastpaths import single_gpu_flag
    enabled = single_gpu_flag("remaining_experiments")
    if not enabled and output.is_cuda:
        from backend.args import args
        from backend.krea_batch_policy import batch_workspace_ready, batch_optional_allowance
        # The broad experimental flag stays suppressed in constrained batches.
        # Admit just the small, out-of-place fused residual under live headroom.
        need = (0 if owned_output else output.numel() * output.element_size()) + 16 * 1024**2
        enabled = (getattr(args, "remaining_experiments", False)
                   and batch_workspace_ready(output.device)
                   and batch_optional_allowance(output.device, need) >= need)
    if (not enabled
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
    if owned_output:
        output.view(-1, output.shape[-1]).addmm_(hidden.reshape(-1, hidden.shape[-1]), up.t(), alpha=scale)
        return output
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


def complete_prefix_sources(rows, *, special_tokens=()):
    """Map a complete unpadded token prefix to its longest available extension.

    This intentionally does not infer shared KV state for divergent suffixes.
    """
    valid = {name: row for name, row in rows.items()
             if row and not any(token in special_tokens for token in row)}
    sources = {}
    for name, row in valid.items():
        longer = [other for other, candidate in valid.items()
                  if len(candidate) > len(row) and candidate[:len(row)] == row]
        if longer:
            sources[name] = max(longer, key=lambda key: len(valid[key]))
    return sources


def consecutive_tile_groups(tiles, allow_pair):
    """Yield pairs only for adjacent, equal-shaped tiles, preserving stitch order."""
    pending = None
    for tile in tiles:
        if pending is None:
            pending = tile
        elif pending[0].shape == tile[0].shape and allow_pair(pending[0]):
            yield (pending, tile)
            pending = None
        else:
            yield (pending,)
            pending = tile
    if pending is not None:
        yield (pending,)


def bounded_int8_row_chunks(m, n, max_bytes=32 * 1024**2):
    """Keep GEMM row alignment and avoid a very short final CUDA tile."""
    if m < 64 or m % 8 or n <= 0 or m * n * 4 <= max_bytes:
        return None
    limit = min(m, max_bytes // (n * 4))
    limit -= limit % 8
    if limit < 32:
        return None
    chunks = []
    start = 0
    while start < m:
        end = min(m, start + limit)
        if 0 < m - end < 32:
            end = m - 32
        if end - start < 32:
            return None
        chunks.append((start, end))
        start = end
    return chunks if len(chunks) > 1 else None
