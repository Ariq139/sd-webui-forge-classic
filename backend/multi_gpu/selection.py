"""Memory-feasible replica subsets and the exact scheduler's worker geometry.

The primary retains sampler ownership. Other devices are candidates, not a
requirement that every selected card must hold a complete model.
"""
from math import isfinite

MIB = 1024 ** 2
HOST_MARGIN = 512 * MIB


def balanced_counts(batch, devices):
    if not 1 <= devices <= batch:
        raise ValueError("Every worker needs at least one sample")
    quotient, remainder = divmod(batch, devices)
    return tuple(quotient + (i < remainder) for i in range(devices))


def cfg_counts(batch, devices):
    if not 2 <= devices <= 2 * batch:
        raise ValueError("CFG needs at least two workers and one sample per worker")
    conditional = (devices + 1) // 2
    return balanced_counts(batch, conditional), balanced_counts(batch, devices - conditional)


def worker_counts(batch, devices, batch_mode):
    if batch_mode:
        return balanced_counts(batch, devices)
    cond, uncond = cfg_counts(batch, devices)
    return (*cond, *uncond)


def host_replica_slots(host_free, model_bytes, *, margin=HOST_MARGIN):
    if not isfinite(host_free) or model_bytes <= 0 or host_free < 0:
        return 0
    return max(0, int((host_free - margin) // model_bytes))


def checkpoint_subset(devices, free, model_bytes, host_free, reserve):
    """Largest memory-feasible group containing the primary.

    Prefer greater spare VRAM among otherwise eligible secondary cards.
    Checkpoint size is only an initial estimate; sampling rechecks live
    model/patch size and the actual number of independent predictions.
    """
    devices, free = tuple(devices), tuple(free)
    if len(devices) != len(free) or len(devices) < 2 or model_bytes <= 0 or reserve < 0:
        return ()
    required = model_bytes + reserve
    if not isfinite(free[0]) or free[0] < required:
        return ()
    slots = host_replica_slots(host_free, model_bytes)
    eligible = sorted((i for i in range(1, len(devices))
                       if isfinite(free[i]) and free[i] >= required),
                      key=lambda i: (-free[i], i))[:slots]
    return (devices[0], *(devices[i] for i in eligible)) if eligible else ()


def choose_workers(devices, available, batch, batch_mode, reserve, *, host_slots):
    """Return (ordered devices, counts) for the largest viable balanced group.

    available is per-device free bytes AFTER the missing replica weights
    have been charged. reserve(count, primary) returns the per-worker
    workspace requirement. Match largest secondary workloads first to
    greatest headroom, but preserve the scheduler's branch/slice order.
    """
    devices = tuple(devices)
    if len(devices) < 2 or batch < 1 or host_slots < 1:
        return (), ()
    maximum = min(len(devices), 1 + host_slots, batch * (1 if batch_mode else 2))
    for count in range(maximum, 1, -1):
        counts = worker_counts(batch, count, batch_mode)
        primary_free, primary_required = available.get(devices[0], -1), reserve(counts[0], True)
        if (not isfinite(primary_free) or not isfinite(primary_required)
                or primary_required < 0 or primary_free < primary_required):
            continue
        remaining = sorted((d for d in devices[1:] if isfinite(available.get(d, -1))),
                           key=lambda d: -available.get(d, -1))
        assignment = [devices[0]] + [None] * (count - 1)
        for index in sorted(range(1, count), key=lambda i: -reserve(counts[i], False)):
            required = reserve(counts[index], False)
            if (not remaining or not isfinite(required) or required < 0
                    or available[remaining[0]] < required):
                break
            assignment[index] = remaining.pop(0)
        if all(d is not None for d in assignment):
            return tuple(assignment), counts
    return (), ()
