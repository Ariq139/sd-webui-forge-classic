"""Pure shape/semantic admission for the pinned Comfy-Kitchen INT8 kernel.

The kernel accepts native grouped-query and rectangular attention with
[batch, heads, tokens, width] tensors. Validate before calling CUDA; unsupported
requests take the ordinary PyTorch SDPA path instead of failing in quantization.
"""
import torch

_FLOAT_DTYPES = frozenset((torch.float16, torch.bfloat16, torch.float32))
_MASK_DTYPES = _FLOAT_DTYPES | frozenset((torch.bool,))


def ck_int8_layout_supported(q, k, v, heads, mask, skip_reshape, enable_gqa=False):
    if (not isinstance(heads, int) or heads <= 0
            or not all(isinstance(t, torch.Tensor) or hasattr(t, "is_cuda") for t in (q, k, v))
            or not q.is_cuda or q.device != k.device or q.device != v.device
            or q.dtype not in _FLOAT_DTYPES or q.dtype != k.dtype or q.dtype != v.dtype):
        return False

    if skip_reshape:
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            return False
        batch, query_heads, query_length, head_dim = q.shape
        if (query_heads != heads or k.shape[0] != batch
                or k.shape[-1] != head_dim or k.shape != v.shape):
            return False
        key_heads, key_length = k.shape[1], k.shape[2]
        if any(t.stride(-1) != 1 for t in (q, k, v)):
            return False
    else:
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            return False
        batch, query_length, q_width = q.shape
        if q_width <= 0 or q_width % heads:
            return False
        query_heads, head_dim = heads, q_width // heads
        if k.shape[0] != batch or k.shape != v.shape or k.shape[-1] % head_dim:
            return False
        key_heads, key_length = k.shape[-1] // head_dim, k.shape[1]

    if (batch <= 0 or query_length <= 0 or key_length <= 0
            or head_dim <= 0 or head_dim > 256 or key_heads <= 0
            or query_heads % key_heads or (key_heads != query_heads and not enable_gqa)):
        return False

    if mask is not None:
        if (mask.device != q.device or mask.dtype not in _MASK_DTYPES
                or mask.ndim not in (2, 3, 4)):
            return False
        # Match _comfy_kitchen_int8_inputs, not a different mask convention.
        dims = tuple(mask.shape)
        if mask.ndim == 2:
            dims = (1, 1, *dims)
        elif mask.ndim == 3:
            dims = (dims[0], 1, dims[1], dims[2])
        target = (batch, query_heads, query_length, key_length)
        try:
            if torch.broadcast_shapes(dims, target) != target:
                return False
        except RuntimeError:
            return False
    return True


def ck_causal_fallback_options(kwargs, mask):
    """Keep masked Qwen segment hints separate from strict Forge causal SDPA."""
    hint = bool(kwargs.get("causal", False))
    explicit = bool(kwargs.get("_forge_causal", False))
    if not hint:
        return explicit, kwargs
    options = dict(kwargs)
    options.pop("causal", None)
    if mask is None:
        options["_forge_causal"] = True
        return True, options
    # Qwen-Image 2.1's segment mask already includes the causal restriction.
    # Keep the selected native CK masked kernel rather than silently sending
    # a potentially huge rectangular segment to the SDPA math fallback.
    return explicit, options
