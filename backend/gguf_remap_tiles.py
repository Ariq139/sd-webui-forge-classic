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
