"""CPU checkpoint row permutations with bounded conversion temporaries."""
import torch

TILE_BYTES = 16 * 1024**2


def permute_rows(rows, order, *, budget=TILE_BYTES):
    if (rows.ndim < 1 or order.ndim != 1 or rows.shape[0] != order.numel()
            or order.dtype != torch.long or rows.device != order.device):
        raise ValueError("Incompatible checkpoint row permutation")
    out = torch.empty_like(rows, memory_format=torch.contiguous_format)
    row_bytes = max(1, rows.numel() * rows.element_size() // max(1, rows.shape[0]))
    step = max(1, budget // row_bytes)
    for start in range(0, order.numel(), step):
        stop = min(start + step, order.numel())
        out[start:stop].copy_(rows.index_select(0, order[start:stop]))
    return out


def permute_decoded_columns(n, k, order, decode, *, dtype=torch.float16, budget=TILE_BYTES):
    """The logical dense destination is necessary; the source decode is tiled."""
    if order.ndim != 1 or order.numel() != k or order.dtype != torch.long or order.device.type != "cpu":
        raise ValueError("Incompatible checkpoint column permutation")
    out = torch.empty((n, k), dtype=dtype, device="cpu")
    # Reserve conversion, decoded values and reordered output per logical row.
    step = max(1, budget // max(1, k * 12))
    for start in range(0, n, step):
        stop = min(start + step, n)
        dense = decode(start, stop)
        if tuple(dense.shape) != (stop-start, k) or dense.device.type != "cpu":
            raise ValueError("Invalid GGUF decoded row geometry")
        out[start:stop].copy_(dense.to(dtype=dtype).index_select(1, order))
        del dense
    return out


def bake_block_tiles(raw, block_bytes, bake, blocks_per_tile):
    """Keep the original source immutable until the entire baked result exists."""
    if (raw.dtype != torch.uint8 or raw.device.type != "cpu" or not raw.is_contiguous()
            or block_bytes <= 0 or raw.numel() % block_bytes
            or raw.numel() == 0 or blocks_per_tile <= 0):
        raise ValueError("Invalid packed block geometry")
    blocks = raw.reshape(-1, block_bytes)
    result = None
    for start in range(0, blocks.shape[0], blocks_per_tile):
        stop = min(start + blocks_per_tile, blocks.shape[0])
        part = bake(blocks[start:stop].clone())
        if (type(part) is not torch.Tensor or part.ndim != 2 or part.shape[0] != stop - start
                or part.device != raw.device or part.dtype not in (torch.uint8, torch.int8)):
            raise ValueError("Invalid baked block geometry")
        if result is None:
            result = torch.empty((blocks.shape[0], part.shape[1]), dtype=part.dtype, device=raw.device)
        elif result.shape[1] != part.shape[1] or result.dtype != part.dtype:
            raise ValueError("Inconsistent baked block geometry")
        result[start:stop].copy_(part)
        del part
    return result


def decode_checkpoint_rows(n, k, decode, *, budget=TILE_BYTES):
    """Preserve the original codec's dtype, including FP32 decoder results."""
    if n <= 0 or k <= 0 or budget <= 0:
        raise ValueError("Invalid checkpoint decode geometry")
    result = None
    # Includes temporary int32, FP32 and packed-block expansion.
    step = max(1, budget // (k * 24))
    for start in range(0, n, step):
        stop = min(start + step, n)
        part = decode(start, stop)
        if (type(part) is not torch.Tensor or tuple(part.shape) != (stop - start, k)
                or part.device.type != "cpu" or not part.is_floating_point()):
            raise ValueError("Invalid decoded checkpoint row geometry")
        if result is None:
            result = torch.empty((n, k), dtype=part.dtype, device="cpu")
        elif result.dtype != part.dtype:
            raise ValueError("Inconsistent checkpoint decode dtype")
        result[start:stop].copy_(part)
        del part
    return result
