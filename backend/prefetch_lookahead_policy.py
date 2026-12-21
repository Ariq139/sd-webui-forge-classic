"""Conservative nonblocking CUDA prefetch lookahead hysteresis.

Only completed timing events can affect this hint. It does not change memory
budgets or prefetch admission, and unknown timings retain prior behavior.
"""


def prefer_deeper(copy_ms, compute_ms, wait_ms, wait_samples, previous):
    # Exposed stream wait is stronger evidence than total copy service time:
    # a fast transfer can still stall a busy compute stream.
    if wait_samples >= 3 and wait_ms >= 0.25:
        return True
    if copy_ms < 0.60 * compute_ms:
        return False
    if copy_ms > 0.85 * compute_ms:
        return True
    return previous


def eligible_targets(offloaded, index, deep, *, distance=3):
    """Ordered, bounded offload candidates. No CUDA operations or allocations."""
    if distance <= 0:
        return ()
    end = min(len(offloaded), index + 1 + distance)
    positions = (i for i in range(index + 1, end) if offloaded[i])
    from itertools import islice
    return tuple(islice(positions, 2 if deep else 1))
