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


def adaptive_distance(copy_ms, compute_ms, wait_ms, wait_samples, *, base=3, maximum=None):
    """Measured lead time, bounded by the remaining native stage count."""
    base = max(1, int(base))
    if maximum is not None:
        maximum = max(1, int(maximum))
        base = min(base, maximum)
    if (wait_samples < 3 or not isfinite(wait_ms) or wait_ms < 0.25
            or not isfinite(copy_ms) or not isfinite(compute_ms)
            or copy_ms <= 0 or compute_ms <= 0):
        return base
    if maximum is not None and copy_ms >= maximum * compute_ms:
        return maximum
    ratio = copy_ms / compute_ms
    if not isfinite(ratio):
        return maximum if maximum is not None else base
    distance = max(base, ceil(ratio))
    return min(distance, maximum) if maximum is not None else distance


def configured_stream_count(budget_mib, ram_bytes, copy_engines=None):
    """Use the established one/two streams unless hardware proves more capacity."""
    gib = 1024**3
    if budget_mib <= 0 or ram_bytes < 8 * gib:
        return 0
    baseline = 1 if budget_mib <= 32 or ram_bytes < 12 * gib else 2
    if type(copy_engines) is not int or copy_engines <= baseline:
        return min(baseline, copy_engines) if type(copy_engines) is int and copy_engines > 0 else baseline
    return int(min(copy_engines, max(baseline, budget_mib // 128),
                   max(baseline, ram_bytes // (8 * gib))))


def active_stream_count(configured, copy_ms, compute_ms, wait_ms, samples, wait_samples):
    """Activate extra streams only with completed stall evidence."""
    baseline = min(configured, 2)
    if (configured <= 2 or samples < 3 or wait_samples < 3
            or not all(isfinite(v) for v in (copy_ms, compute_ms, wait_ms))
            or compute_ms <= 0 or copy_ms <= 0 or wait_ms < 0.25):
        return baseline
    if copy_ms >= (configured - 1) * compute_ms:
        return configured
    return min(configured, max(baseline, ceil(copy_ms / compute_ms) + 1))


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
