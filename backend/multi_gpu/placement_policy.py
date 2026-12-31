"""Conservative compute-aware ranking of already memory-feasible splits."""
from itertools import accumulate
import math


def estimate_compute_rates(cuda, primary, secondary, *additional):
    """Same-architecture SM-count proxy, not a measured performance ratio."""
    try:
        properties = [cuda.get_device_properties(device) for device in (primary, secondary, *additional)]
        if len({(p.major, p.minor) for p in properties}) != 1:
            return None
        rates = tuple(p.multi_processor_count for p in properties)
        if min(rates) <= 0 or max(rates) < 1.15 * min(rates):
            return None
        return rates
    except (AttributeError, RuntimeError, TypeError, ValueError, AssertionError):
        return None


def peer_access(cuda, primary, secondary):
    """Report directional peer capability without enabling it or copying tensors."""
    try:
        return (bool(cuda.can_device_access_peer(primary.index, secondary.index)),
                bool(cuda.can_device_access_peer(secondary.index, primary.index)))
    except (AttributeError, RuntimeError, TypeError, ValueError, AssertionError):
        return None


def compute_aware_split(candidates, block_sizes, rates):
    """Choose among feasible splits with at most ten points extra utilization.

    Block bytes proxy compute work. Sequential shards favor lower predicted
    total compute cost, not equal execution times as with parallel replicas.
    """
    candidates = tuple(candidates)
    baseline = min(candidates)
    if rates is None:
        return baseline[1]
    try:
        if len(rates) != 2 or any(not math.isfinite(rate) or rate <= 0 for rate in rates):
            return baseline[1]
    except (TypeError, ValueError, OverflowError):
        return baseline[1]
    prefix = (0, *accumulate(block_sizes))
    total = prefix[-1]

    def cost(index):
        return prefix[index] / rates[0] + (total - prefix[index]) / rates[1]

    eligible = (row for row in candidates if row[0] <= baseline[0] + 0.10)
    best = min(eligible, key=lambda row: (cost(row[1]), *row))
    return best[1] if cost(best[1]) < 0.95 * cost(baseline[1]) else baseline[1]


def expand_staging_window(block_sizes, split, offloaded, available, staging):
    """Use spare capacity for two staged blocks, never change placement.

    available excludes fixed weights and mandatory activation/scratch reserves.
    The baseline staging reservation stays authoritative when overlap cannot fit.
    """
    result = list(staging)
    for device, indices in enumerate((range(split), range(split, len(block_sizes)))):
        resident = sum(block_sizes[i] for i in indices if i not in offloaded)
        staged = sorted((block_sizes[i] for i in indices if i in offloaded), reverse=True)
        if len(staged) < 2:
            continue
        limit = min(sum(staged[:2]), available[device] - resident)
        result[device] = max(result[device], limit)
    return tuple(result)
