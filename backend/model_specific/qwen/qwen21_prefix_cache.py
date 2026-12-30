"""Bounded Qwen21 prefix reuse for native, owned single-image residuals.

A causal text prefix has zero-timestep modulation and cannot see the target
image. Cache a complete block's prefix K/V and post-block prefix residual.
A hit executes target rows only, then restores the cached prefix for later
uncached blocks. No approximation, quantized cache, or cross-job state.
Changing GEMM geometry still requires tolerance-based CUDA verification.
"""
import torch

MIB = 1024**2
_FEATURE = "qwen21_prefix_block"


def run_prefix_block(block, x, pe, attn_fn, prefix, options, context_info, compute, attention_function):
    from backend import attention
    from backend.model_specific.krea.krea_batch_policy import optional_failed, try_readonly_optional
    from backend.sampling.invariant_cache import (optional_invariant_slot, optional_invariant_room,
                                                   drop_optional_invariant)
    from backend.memory.pressure.physical_vram import cuda_free_bytes

    def ordinary():
        return compute(x, pe, attn_fn, prefix, True)

    context, cache_options, geometry = context_info
    if (optional_failed(_FEATURE) or type(x) is not torch.Tensor or x.ndim != 3
            or not x.is_cuda or x.shape[0] != 1 or x.dtype != torch.float16
            or not x.is_contiguous() or prefix < 64 or prefix >= x.shape[1]
            or prefix * 16 < x.shape[1] or pe.shape[1] != x.shape[1]
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
            or attention_function is not attention.attention_pytorch
            or attention.attention_function is not attention_function):
        return ordinary()
    prefix_bytes = prefix * x.shape[-1] * x.element_size()
    size = 3 * prefix_bytes
    if size > 16 * MIB:
        return ordinary()
    slot = optional_invariant_slot(block, _FEATURE, context, cache_options,
                                   (geometry, tuple(x.shape), x.dtype, x.device, prefix), size)
    if slot is None:
        return ordinary()
    cache, key = slot
    from backend.memory.residency.resident_denoiser_graph import model_stamp
    weights = model_stamp(block, x.device, extra_namespaces=("backend.nn.qwen21",))
    if weights is None:
        drop_optional_invariant(cache, key)
        return ordinary()
    stamp, owners = weights
    # Kernel-affecting modes are not covered by parameter versions alone.
    stamp = (stamp, tuple((getattr(layer, "quant_format", None),
                           getattr(layer, "_full_precision_mm", None)) for layer in block.modules()))
    entry = cache.get_tiered(key, x.device)
    if entry is None and cache.host_tier is not None and key in cache.host_tier.entries:
        # The exact CPU owner is valid but restoration did not fit today.
        # Do not recapture a second copy on every temporary admission failure.
        return ordinary()
    if entry is not None:
        old_stamp, old_owners, prefix_k, prefix_v, prefix_out = entry
        if old_stamp != stamp or any(owner() is None for owner in old_owners):
            drop_optional_invariant(cache, key)
            del entry, prefix_k, prefix_v, prefix_out
        else:
            # Target cloning and joined K/V are extra live storage. Prefer
            # the authoritative full block whenever the conservative reserve
            # is absent. Never mutate the original residual before success.
            margin = 512 * MIB + 8 * x.numel() * x.element_size()
            if cuda_free_bytes(x.device) < margin:
                drop_optional_invariant(cache, key)
                del entry, prefix_k, prefix_v, prefix_out
                return ordinary()

            def target_only():
                target = x[:, prefix:].clone(memory_format=torch.contiguous_format)

                def attend(q, k, v, heads, preferred_attention=None):
                    keys = torch.cat((prefix_k, k), dim=1)
                    values = torch.cat((prefix_v, v), dim=1)
                    return attention_function(q.flatten(2), keys.flatten(2), values.flatten(2), heads,
                        mask = None, causal=False, transformer_options=options,
                        preferred_attention = preferred_attention)

                return compute(target, pe[:, prefix:].contiguous(), attend, 0, True)

            from backend.performance import record_region
            with record_region("forge::qwen21_prefix_cache_hit"):
                target = try_readonly_optional(target_only, feature=_FEATURE)
            if target is not None:
                x[:, :prefix].copy_(prefix_out)
                x[:, prefix:].copy_(target)
                return x
            # A failed optional target computation still has the original
            # full sequence. Release cached owners before ordinary retry.
            drop_optional_invariant(cache, key)
            del entry, prefix_k, prefix_v, prefix_out
            return ordinary()

    if not optional_invariant_room(cache, x.device, size):
        return ordinary()
    captured = None

    def capture(q, k, v, heads, preferred_attention=None):
        nonlocal captured
        result = attn_fn(q, k, v, heads, preferred_attention)
        if captured is None and optional_invariant_room(cache, x.device, size):
            captured = try_readonly_optional(
                lambda: (k[:, :prefix].contiguous().clone(), v[:, :prefix].contiguous().clone()),
                feature = _FEATURE)
        return result

    result = compute(x, pe, capture, prefix, True)
    if captured is not None and optional_invariant_room(cache, x.device, size):
        after = try_readonly_optional(lambda: result[:, :prefix].contiguous().clone(), feature=_FEATURE)
        if after is not None:
            # A complete entry is published only after the original block
            # returns. Prefix tensors own small storage, not full-sequence
            # views. A failed admission leaves the valid ordinary result.
            cache.put(key, (stamp, owners, *captured, after))
    return result
