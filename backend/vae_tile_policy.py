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
