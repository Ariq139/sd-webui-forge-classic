"""Memory estimates for the three 2D tiled VAE passes."""


def tile_memory(shape, tile_x, tile_y, estimate, dtype, *, output_scale, output_channels, output_on_device):
    """Estimate peak tile work plus full output/blending buffers on the VAE GPU."""
    batch, channels, height, width = shape
    orientations = ((tile_y, tile_x), (tile_y * 2, tile_x // 2), (tile_y // 2, tile_x * 2))
    work = max(estimate((1, channels, min(height, y), min(width, x)), dtype) for y, x in orientations)
    if output_on_device:
        # The first full result may coexist with a second/third pass and its
        # per-image accumulators. Reserve conservatively for float32 outputs.
        output_bytes = round(height * output_scale) * round(width * output_scale) * output_channels * 4
        work += output_bytes * (3 * batch + 4)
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
                                   alignment=alignment, minimum=minimum)
