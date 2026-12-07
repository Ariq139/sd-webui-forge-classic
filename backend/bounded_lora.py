"""Bound temporary dense allocations for standard 2D LoRA merges."""
import torch

_MIB = 1024**2


def merge_tile_rows(rows, columns, compute_bytes, weight_bytes, budget=16 * _MIB):
    # A matmul result, an optional scaled result and a dtype conversion may
    # coexist. Budget all three instead of just the final dense delta.
    return max(1, min(rows, budget // max(1, columns * (2 * compute_bytes + weight_bytes))))


def bounded_lora_add_(weight, up, down, scale, tile_rows):
    """Preserve multiply -> scale -> cast -> add order on each row range.

    Only callers with disposable merge storage and audited plain adapters
    may use this. Never retry after a partial in-place update.
    """
    for start in range(0, weight.shape[0], tile_rows):
        end = min(weight.shape[0], start + tile_rows)
        delta = torch.mm(up[start:end], down)
        if scale != 1.0:
            delta = delta * scale
        weight[start:end].add_(delta.to(weight.dtype))
        del delta
    return weight
