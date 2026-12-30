"""Memory estimates for the three 2D tiled VAE passes."""


def tile_memory(shape, tile_x, tile_y, estimate, dtype, *, output_scale, output_channels, output_on_device, stripes=False):
    """Estimate peak tile work plus full output/blending buffers on the VAE GPU."""
    batch, channels, height, width = shape
    orientations = ((tile_y, tile_x), (tile_y * 2, tile_x // 2), (tile_y // 2, tile_x * 2))
    work = max(estimate((1, channels, min(height, y), min(width, x)), dtype) for y, x in orientations)
    if output_on_device:
        # Float32 result, live stripe/divisor and feather/product temporaries.
        output_height, output_width = round(height * output_scale), round(width * output_scale)
        output_bytes = output_height * output_width * output_channels * 4
        legacy = output_bytes * (3 * batch + 4)
        if stripes:
            stripe_height = max(round(min(height, y) * output_scale) for y, _ in orientations)
            stripe_bytes = stripe_height * output_width * (output_channels + 1) * 4
            # Reserve two stripes in case the actual tile geometry grows,
            # a full tile product/decoded output and the bounded mask cache.
            tile_bytes = max(round(min(height, y) * output_scale) * round(min(width, x) * output_scale)
                             for y, x in orientations) * output_channels * 4
            bounded = batch * output_bytes + 2 * stripe_bytes + 2 * tile_bytes + 8 * 1024**2
            work += min(legacy, bounded)
        else:
            work += legacy
    return work


def fit_tiles(tile_x, tile_y, overlap, estimate, budget, *, alignment=1, minimum=16):
    """Shrink only an automatic OOM retry, preserving valid overlap/stride."""
    while estimate(tile_x, tile_y) > budget:
        nx = (tile_x // 2 // alignment) * alignment
        ny = (tile_y // 2 // alignment) * alignment
        no = max(alignment, (overlap // 2 // alignment) * alignment)
        if min(nx, ny) < minimum or min(nx // 2, ny // 2) <= no:
            break
        tile_x, tile_y, overlap = nx, ny, no
    return tile_x, tile_y, overlap


def video_tile_memory(shape, tile_t, tile_x, tile_y, estimate, dtype, *, output_scale, output_channels, output_on_device, downscale=False):
    """Budget the actual T/H/W tile and full video blending/output buffers."""
    from math import prod
    batch, channels, frames, height, width = shape
    # Match tiled_scale_multidim's existing (tile_t, tile_x, tile_y) order.
    work = estimate((1, channels, min(frames, tile_t), min(height, tile_x), min(width, tile_y)), dtype)
    if output_on_device:
        dimensions = [round(scale(size) if callable(scale) else size / scale if downscale else size * scale)
                      for size, scale in zip((frames, height, width), output_scale)]
        output_bytes = prod(dimensions) * output_channels * 4
        # Full batch result plus the live per-image blend/divisor and temporaries.
        work += output_bytes * (batch + 4)
    return work


def retry_tiles(run, x, y, overlap, estimate, available, is_oom, cleanup, *, alignment=1, minimum=16, prepare=None):
    """Retry an automatic tile allocation with strictly smaller legal tiles.

    The exception's frame is released before cleanup. Never swallow a device
    error, increase the tile, or silently reduce output resolution.
    """
    while True:
        try:
            if prepare is not None:
                # Record the geometry after model placement and fitting,
                # so a retry always shrinks the tile that actually failed.
                x, y, overlap = prepare(x, y, overlap)
            return run(x, y, overlap)
        except Exception as error:
            if estimate is None or not is_oom(error):
                raise
            nx = (x // 2 // alignment) * alignment
            ny = (y // 2 // alignment) * alignment
            no = max(alignment, (overlap // 2 // alignment) * alignment)
            if min(nx, ny) < minimum or min(nx // 2, ny // 2) <= no:
                raise
        cleanup()
        x, y, overlap = fit_tiles(nx, ny, no, estimate, available(),
                                   alignment = alignment, minimum=minimum)


def feather_mask(shape, feathers, *, dtype, device):
    """Use original scalar operation order, including overlapping feathers."""
    import torch

    mask = torch.ones((1, 1, *shape), dtype=dtype, device=device)
    for dim, feather in enumerate(feathers, 2):
        if feather >= mask.shape[dim]:
            continue
        for t in range(feather):
            a = (t + 1) / feather
            mask.narrow(dim, t, 1).mul_(a)
            mask.narrow(dim, mask.shape[dim] - 1 - t, 1).mul_(a)
    return mask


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
