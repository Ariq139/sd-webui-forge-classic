"""Contiguous N-device placement with bounded dynamic programming."""
from math import isfinite

from backend.multi_gpu.planner import InsufficientDeviceMemory
from backend.multi_gpu.layout import stage_owner


def plan_contiguous(block_sizes, budgets, *, first_fixed=0, policy="balanced_memory",
                    allow_offload=False, compute_rates=None):
    """Return (boundaries, offloaded indices, per-device staging bytes).

    Every participating device owns a non-empty contiguous range. Fixed
    allocations are on the primary, reserves are already in each Budget.
    Minimize CPU transfer bytes first, then peak utilization (or primary
    stage count for prefer_primary). Search O(devices * blocks**2) ranges.
    """
    sizes = tuple(block_sizes)
    budgets = tuple(budgets)
    count, n = len(budgets), len(sizes)
    if policy not in ("balanced_memory", "prefer_primary"):
        raise ValueError("Unknown placement policy")
    if count < 2 or n < count:
        raise InsufficientDeviceMemory("Each requested GPU needs at least one stage")
    if first_fixed < 0 or any(size < 0 for size in sizes):
        raise ValueError("Negative model size")
    prefix = [0]
    for size in sizes:
        prefix.append(prefix[-1] + size)
    rates = tuple(compute_rates or ())
    use_rates = (policy == "balanced_memory" and len(rates) == count
                 and all(isfinite(r) and r > 0 for r in rates))
    # Cache local fits for the optional second, compute-aware search.
    ranges = {}
    for gpu, budget in enumerate(budgets):
        fixed = first_fixed if gpu == 0 else 0
        available = budget.available - fixed
        if available < 0:
            raise InsufficientDeviceMemory("Fixed weights exceed the device budget")
        for start in range(gpu, n - (count - gpu) + 1):
            for end in range(start + 1, n - (count - gpu - 1) + 1):
                total = prefix[end] - prefix[start]
                resident, staging, offloaded = total, 0, []
                if total > available:
                    if not allow_offload:
                        continue
                    # Same conservative whole-stage strategy as the pair planner.
                    for i in sorted(range(start, end), key=lambda i: sizes[i], reverse=True):
                        resident -= sizes[i]
                        staging = max(staging, sizes[i])
                        offloaded.append(i)
                        if resident + staging <= available:
                            break
                    else:
                        continue
                utilization = (fixed + resident + staging) / max(1, budget.available)
                ranges[gpu, start, end] = (total - resident, utilization, tuple(offloaded), staging)

    # State stores offloaded bytes, peak utilization, primary count,
    # compute proxy, end boundaries, offloaded indices and staging.
    def search(limit=None):
        states = {0: (0, 0.0, 0, 0.0, (), (), ())}
        for gpu in range(count):
            next_states = {}
            for start, old in states.items():
                for end in range(start + 1, n - (count - gpu - 1) + 1):
                    local = ranges.get((gpu, start, end))
                    if local is None or (limit is not None and local[1] > limit):
                        continue
                    offload, util, offloaded, staging = local
                    row = (old[0] + offload, max(old[1], util), end if gpu == 0 else old[2],
                           old[3] + ((prefix[end] - prefix[start]) / rates[gpu] if use_rates else 0),
                           old[4] + (end,), old[5] + offloaded, old[6] + (staging,))
                    def rank(r):
                        if limit is not None:
                            return r[0], r[3], r[1], r[4]
                        if policy == "prefer_primary":
                            return r[0], -r[2], r[1], r[4]
                        return r[0], r[1], r[4]
                    if end not in next_states or rank(row) < rank(next_states[end]):
                        next_states[end] = row
            states = next_states
        return states.get(n)

    best = search()
    if best is None:
        raise InsufficientDeviceMemory("No contiguous partition fits the selected GPUs")
    if use_rates:
        alternative = search(best[1] + 0.10)
        if alternative is not None and alternative[0] == best[0] and alternative[3] < 0.95 * best[3]:
            best = alternative
    return best[4][:-1], frozenset(best[5]), best[6]


def expand_windows(block_sizes, boundaries, offloaded, available, staging):
    result = list(staging)
    for gpu in range(len(available)):
        indices = [i for i in range(len(block_sizes)) if stage_owner(boundaries, i) == gpu]
        resident = sum(block_sizes[i] for i in indices if i not in offloaded)
        staged = sorted((block_sizes[i] for i in indices if i in offloaded), reverse=True)
        if len(staged) >= 2:
            result[gpu] = max(result[gpu], min(sum(staged[:2]), available[gpu] - resident))
    return tuple(result)
