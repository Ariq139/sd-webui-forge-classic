"""Conservative contiguous two-device weight placement primitives."""

from dataclasses import dataclass

from backend.multi_gpu.placement_policy import compute_aware_split


class InsufficientDeviceMemory(ValueError):
    """No contiguous partition fits the current device budgets."""


@dataclass(frozen=True)
class Budget:
    free_bytes: int
    reserve_bytes: int

    def __post_init__(self):
        if self.free_bytes < 0 or self.reserve_bytes < 0:
            raise ValueError("Memory values must be non-negative")

    @property
    def available(self):
        return max(0, self.free_bytes - self.reserve_bytes)


def contiguous_split(block_sizes, first_budget, second_budget, *, first_fixed=0, second_fixed=0, policy="balanced_memory", compute_rates=None):
    """Return the split index with the smallest maximum budget utilization.

    Fixed allocations and reserves must include all non-block weights and
    estimated live activations/workspaces. This function cannot measure those
    values or guarantee that a generation fits.
    """
    sizes = tuple(block_sizes)
    if policy not in ("balanced_memory", "prefer_primary"):
        raise ValueError(f"Unknown multi-GPU split policy: {policy}")
    if len(sizes) < 2 or any(size < 0 for size in sizes) or min(first_fixed, second_fixed) < 0:
        raise ValueError("At least two non-negative blocks and non-negative fixed costs are required")
    a, b = first_budget.available, second_budget.available
    total = sum(sizes)
    prefix = 0
    candidates = []
    for index, size in enumerate(sizes[:-1], start=1):
        prefix += size
        used_a, used_b = first_fixed + prefix, second_fixed + total - prefix
        if used_a <= a and used_b <= b:
            utilization = max(used_a / a if a else 0, used_b / b if b else 0)
            candidates.append((utilization, index))
    if not candidates:
        raise InsufficientDeviceMemory("No contiguous split fits both device budgets")
    if policy == "prefer_primary":
        return max(index for _, index in candidates)
    return compute_aware_split(candidates, sizes, compute_rates)


def contiguous_split_with_offload(block_sizes, first_budget, second_budget, *, first_fixed=0, second_fixed=0, policy="balanced_memory", compute_rates=None):
    """Choose a split and whole blocks to offload, reserving room for one block per device."""
    sizes = tuple(block_sizes)
    if policy not in ("balanced_memory", "prefer_primary"):
        raise ValueError(f"Unknown multi-GPU split policy: {policy}")
    if len(sizes) < 2 or any(size < 0 for size in sizes) or min(first_fixed, second_fixed) < 0:
        raise ValueError("At least two non-negative blocks and non-negative fixed costs are required")

    def fit(indices, available):
        resident = sum(sizes[index] for index in indices)
        offloaded = []
        for index in sorted(indices, key=lambda value: sizes[value], reverse=True):
            staging = max((sizes[value] for value in offloaded), default=0)
            if resident + staging <= available:
                return offloaded, resident, staging
            resident -= sizes[index]
            offloaded.append(index)
        staging = max((sizes[value] for value in offloaded), default=0)
        return (offloaded, resident, staging) if resident + staging <= available else None

    candidates = []
    for split in range(1, len(sizes)):
        first = fit(range(split), first_budget.available - first_fixed)
        second = fit(range(split, len(sizes)), second_budget.available - second_fixed)
        if first is None or second is None:
            continue
        offloaded = frozenset(first[0] + second[0])
        offload_bytes = sum(sizes[index] for index in offloaded)
        utilization = max((first_fixed + first[1] + first[2]) / max(first_budget.available, 1),
                          (second_fixed + second[1] + second[2]) / max(second_budget.available, 1))
        candidates.append((offload_bytes, utilization, split, offloaded, (first[2], second[2])))
    if not candidates:
        raise InsufficientDeviceMemory("No split has enough room for a CPU-offloaded block")
    if policy == "prefer_primary":
        chosen = min(candidates, key=lambda item: (item[0], -item[2], item[1]))
    else:
        # Never increase CPU transfers merely to favor a faster GPU.
        least_offload = min(item[0] for item in candidates)
        eligible = [item for item in candidates if item[0] == least_offload]
        split = compute_aware_split(((item[1], item[2]) for item in eligible), sizes, compute_rates)
        chosen = next(item for item in eligible if item[2] == split)
    _, _, split, offloaded, staging = chosen
    return split, offloaded, staging
