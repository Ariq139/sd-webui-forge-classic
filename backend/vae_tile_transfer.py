"""Bounded, precision-preserving host transfers for tiled VAE execution."""
import torch

MIB = 1024**2
MAX_LATENT_BYTES = 8 * MIB
_NATIVE_DTYPES = (torch.float16, torch.bfloat16)


def float_tile(value, output_device, *, enabled):
    # The consumer still sees FP32 before feathering or accumulation. Only
    # the transport uses the decoder/encoder's already computed native dtype.
    if (enabled and type(value) is torch.Tensor and value.is_cuda
            and value.layout == torch.strided and value.dtype in _NATIVE_DTYPES
            and torch.device(output_device).type == "cpu"
            and not torch.is_grad_enabled() and not torch.compiler.is_compiling()):
        with torch.cuda.device(value.device):
            if not torch.cuda.is_current_stream_capturing():
                return value.to(device=output_device).float()
    return value.float()


def own_staged_tile(value, reused):
    # The original per-tile H2D copy owns independent storage. A contiguous
    # view of a staged latent must not expose the next tile to in-place edits.
    return value.clone(memory_format=torch.contiguous_format) if reused else value


def tile_reuses_input(shape, tiles):
    return len(tiles) > 1 or any(size > tile for size, tile in zip(shape[2:], tiles[0]))


def tile_decode_reserve(shape, tiles, estimate, dtype):
    # tiled_scale processes one image at a time; cover every tile orientation.
    return max(estimate((1, shape[1], *(min(s, t) for s, t in zip(shape[2:], tile))), dtype)
               for tile in tiles)


def stage_decode_tiles(samples, device, dtype, tiles, estimate, output_device, *, enabled):
    """Stage at most one small immutable latent batch, only for repeated tiles."""
    if (not enabled or device.type != "cuda" or torch.device(output_device).type != "cpu"
            or type(samples) is not torch.Tensor or samples.device.type != "cpu"
            or samples.layout != torch.strided or not samples.is_contiguous()
            or samples.ndim not in (4, 5) or (samples.ndim == 5 and samples.shape[2] != 1)
            or samples.dtype not in (*_NATIVE_DTYPES, torch.float32) or dtype not in _NATIVE_DTYPES
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or not tiles or any(len(tile) != samples.ndim - 2 or min(tile) <= 0 for tile in tiles)
            or not tile_reuses_input(samples.shape, tiles)):
        return samples
    size = samples.numel() * 2
    if not 0 < size <= MAX_LATENT_BYTES:
        return samples
    required = tile_decode_reserve(samples.shape, tiles, estimate, dtype)
    with torch.cuda.device(device):
        if (torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled("cuda")
                or torch.cuda.mem_get_info(device)[0] < required + 512 * MIB + size):
            return samples
        try:
            # Match the original host conversion before H2D. The staged
            # owner lives only through this tiled invocation, not retries.
            return samples.to(dtype=dtype).to(device=device)
        except (torch.OutOfMemoryError, MemoryError):
            return samples
