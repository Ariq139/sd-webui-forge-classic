"""Conservative nonblocking CUDA prefetch lookahead hysteresis.

Only completed timing events can widen the search window. Memory budgets and
per-buffer admission stay authoritative; unknown timings retain prior behavior.
"""
from math import ceil, isfinite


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


def adaptive_distance(copy_ms, compute_ms, wait_ms, wait_samples, *, base=3, maximum=6):
    """Estimate how many blocks of lead time a measured transfer needs.

    The caller still applies the existing staging budget and candidate-count
    limits. Incomplete or invalid measurements keep the conservative window.
    """
    base = max(1, int(base))
    maximum = max(base, int(maximum))
    if (wait_samples < 3 or not isfinite(wait_ms) or wait_ms < 0.25
            or not isfinite(copy_ms) or not isfinite(compute_ms)
            or copy_ms <= 0 or compute_ms <= 0):
        return base
    if copy_ms >= maximum * compute_ms:
        return maximum
    return min(maximum, max(base, ceil(copy_ms / compute_ms)))


def pressure_lookahead(distance, deep, pressure):
    """A host-pressure brake on optional lookahead, not ordinary movement."""
    if pressure >= 2:
        return 0, False
    if pressure == 1:
        return min(distance, 3), False
    return distance, deep


def eligible_targets(offloaded, index, deep, *, distance=3):
    """Ordered, bounded offload candidates. No CUDA operations or allocations."""
    if distance <= 0:
        return ()
    end = min(len(offloaded), index + 1 + distance)
    positions = (i for i in range(index + 1, end) if offloaded[i])
    from itertools import islice
    return tuple(islice(positions, 2 if deep else 1))
