"""Capacity and workload pressure arithmetic, without allocator side effects."""
from math import isfinite

MIB = 1024 ** 2
GIB = 1024 ** 3
LEGACY_INFERENCE_FLOOR = 0.8 * GIB


def inference_floor(total):
    """Keep the established floor; scale it on large devices."""
    if not isfinite(total) or total <= 0:
        return LEGACY_INFERENCE_FLOOR
    return max(LEGACY_INFERENCE_FLOOR, total / 64)


def batch_pressure(batch, available, workspace, *, missing_weights=0, reserve=0):
    if batch <= 1:
        return False
    if not all(isfinite(n) and n >= 0 for n in (available, workspace, missing_weights, reserve)):
        return True
    return max(workspace, reserve) + missing_weights > available


def incremental_batch_reserve(base, single, floor):
    return max(base, floor + max(0, base - single))


def optional_transfer_capacity(total, legacy_mib, *, host_total=None):
    if not isfinite(total) or total <= 0 or legacy_mib <= 0:
        return 0
    scaled = max(legacy_mib, int(total // (32 * 64 * MIB)) * 64) if total >= 16 * GIB else legacy_mib
    if host_total is not None:
        if not isfinite(host_total) or host_total <= 0:
            return 0
        scaled = min(scaled, max(0, int(host_total // (32 * MIB))))
    return scaled
