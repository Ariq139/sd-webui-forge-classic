"""Bounded equal-length prompt batching; no replay of committed conditioning."""
from math import isfinite

MIB = 1024 ** 2


def unweighted_integer_section(chunks):
    import numbers
    if len(chunks) != 1 or not chunks[0]:
        return None
    if any(not isinstance(token, numbers.Integral) or weight != 1.0 for token, weight in chunks[0]):
        return None
    return [int(token) for token, _ in chunks[0]]


def largest_group(count, fits):
    """The caller supplies a monotone workspace/arithmetic admission predicate."""
    lo, hi = 1, max(1, count)
    while lo < hi:
        middle = (lo + hi + 1) // 2
        if fits(middle):
            lo = middle
        else:
            hi = middle - 1
    return min(count, lo)


def qwen_workspace(cfg, length, count, outputs):
    # Native embeddings and snapshots are FP32 even for half-weight encoders.
    # Include materialized attention, output taps and dense projection scratch.
    return (512 * MIB + 4 * count *
            (length * (cfg.hidden_size * (12 + 4 * outputs)
                       + cfg.intermediate_size * 8
                       + cfg.num_attention_heads * cfg.head_dim * 8)
             + cfg.num_attention_heads * length * length))


def umt5_workspace(cfg, length, count):
    # FP32 embeddings/residuals, relative bias per layer, additive mask,
    # dense FFN and a conservative full attention workspace.
    width, hidden, heads = cfg["d_model"], cfg["d_ff"], cfg["num_heads"]
    return 512 * MIB + 4 * count * (length * (12 * width + 8 * hidden)
                                    + 3 * heads * length * length)


def encode_equal_length(names, *, fits, run, commit, device, cleanup, snapshot=None):
    """Try the largest admitted group; shrink on a CUDA allocation failure.

    A single row remains the ordinary caller's responsibility. Neither
    formatting nor committed outputs are inside the retry boundary.
    """
    from backend.memory.recovery.memory_errors import is_device_allocation_oom
    index, limit = 0, len(names)
    while len(names) - index >= 2 and limit >= 2:
        available = snapshot() if snapshot is not None else None
        predicate = fits if snapshot is None else lambda count: fits(count, available)
        count = largest_group(min(limit, len(names) - index), predicate)
        if count < 2:
            break
        group = names[index:index + count]
        failed = False
        try:
            result = run(group)
        except Exception as error:
            if not is_device_allocation_oom(error, device):
                raise
            from traceback import clear_frames
            clear_frames(error.__traceback__)
            failed = True
        if failed:
            cleanup()
            limit = count // 2
            continue
        if result.shape[0] != count:
            raise RuntimeError("Unexpected native prompt batch dimension")
        commit(group, result)
        del result
        index += count


def context_length_ok(cfg, length):
    maximum = getattr(cfg, "max_position_embeddings", None)
    return type(maximum) is int and 0 < length <= maximum
