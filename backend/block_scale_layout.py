"""Byte-preserving NVFP4/MXFP8 transfer admission for Comfy-Kitchen 0.2.40."""
import torch


def _round_up(value, alignment):
    return ((value + alignment - 1) // alignment) * alignment


def _blocked_scale_shape(rows, blocks):
    return (_round_up(rows, 128), _round_up(blocks, 4))


def _matches_block_scale(scale, dtype, rows, blocks):
    if dtype is None or scale.dtype != dtype:
        return False
    expected = _blocked_scale_shape(rows, blocks)
    return tuple(scale.shape) in (expected, (expected[0] * expected[1],))


def block_scale_fields(layout, q, p):
    """Validate padded qdata and exact swizzled scale dimensions, without conversion."""
    if len(p.orig_shape) != 2 or getattr(p, "transposed", False):
        return None
    n, k = p.orig_shape
    if min(n, k) <= 0:
        return None
    if layout == "TensorCoreNVFP4Layout":
        n, k = _round_up(n, 16), _round_up(k, 16)
        if (q.dtype == torch.uint8 and tuple(q.shape) == (n, k // 2)
                and p.scale.dtype == torch.float32 and p.scale.numel() == 1
                and _matches_block_scale(p.block_scale, torch.float8_e4m3fn, n, k // 16)):
            return ("scale", "block_scale"), (("transposed", False),)
    elif layout == "TensorCoreMXFP8Layout":
        n, k = _round_up(n, 32), _round_up(k, 32)
        if (q.dtype == torch.float8_e4m3fn and tuple(q.shape) == (n, k)
                and _matches_block_scale(p.scale, getattr(torch, "float8_e8m0fnu", None), n, k // 32)):
            return ("scale",), (("transposed", False),)
    return None
