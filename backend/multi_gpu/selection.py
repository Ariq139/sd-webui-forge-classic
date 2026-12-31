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


def choose_workers(devices, available, batch, batch_mode, reserve, *, host_slots,
                   max_workers=None, device_reserve=None):
    """Find the largest feasible balanced group containing the primary.

    Device-specific reserves can differ for identical image counts. Match
    eligible workers to devices instead of assuming their costs are identical.
    """
    devices = tuple(devices)
    if len(devices) < 2 or batch < 1 or host_slots < 1:
        return (), ()
    maximum = min(len(devices), 1 + host_slots, batch * (1 if batch_mode else 2))
    if max_workers is not None:
        maximum = min(maximum, max_workers)

    def fits(device, count, primary):
        free = available.get(device, -1)
        if not isfinite(free) or free < 0:
            return False
        needed = (device_reserve(device, count, primary) if device_reserve is not None
                  else reserve(count, primary))
        return isfinite(needed) and 0 <= needed <= free

    secondaries = sorted(devices[1:], key=lambda d: -available.get(d, -1))
    for count in range(maximum, 1, -1):
        counts = worker_counts(batch, count, batch_mode)
        if not fits(devices[0], counts[0], True):
            continue
        candidates = {i: tuple(d for d in secondaries if fits(d, counts[i], False))
                      for i in range(1, count)}
        if any(not ds for ds in candidates.values()):
            continue
        assigned = {}

        def assign(index, seen):
            # Prefer unused devices before displacing an existing assignment.
            for device in candidates[index]:
                if device not in seen and device not in assigned:
                    seen.add(device)
                    assigned[device] = index
                    return True
            for device in candidates[index]:
                if device in seen:
                    continue
                seen.add(device)
                if assign(assigned[device], seen):
                    assigned[device] = index
                    return True
            return False

        order = sorted(candidates, key=lambda i: (len(candidates[i]), -counts[i], i))
        if all(assign(i, set()) for i in order):
            allocation = [devices[0]] + [None] * (count - 1)
            for device, index in assigned.items():
                allocation[index] = device
            return tuple(allocation), counts
    return (), ()
