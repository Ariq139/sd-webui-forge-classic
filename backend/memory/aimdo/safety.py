"""Fail-closed VBAR ownership and workspace admission primitives.

No torch import: these contracts can be tested without a CUDA driver.
"""


from backend.memory.transfer.transfer_ownership import TransferOwnershipError


class AimdoOwnershipError(TransferOwnershipError):
    """Native pin/stream/region state is uncertain; do not retry or fall back."""


def complete_pending(pending, unpin, *, synchronize=False):
    """Retire successful pins one by one; never replay an earlier unpin."""
    index = 0
    completed = 0
    while index < len(pending):
        entry, event = pending[index]
        if synchronize:
            event.synchronize()
        elif not event.query():
            index += 1
            continue
        unpin(entry.slot)
        pending.pop(index)
        entry.pin_count -= 1
        completed += 1
    return completed


def finish_failed_copy(stream, unpin, slot):
    """Even if only part of the copy was submitted, wait before unpinning."""
    if stream is not None:
        stream.synchronize()
    unpin(slot)


def kept_owner(item):
    """Accept a region owner, patcher, or LoadedModel's weak patcher wrapper."""
    owner = getattr(item, "_aimdo_owner", None)
    if owner is not None:
        return owner
    patcher = getattr(item, "model", None)
    return getattr(patcher, "_aimdo_owner", None)


def missing_page_bytes(offset, size, pages, page_size):
    if offset < 0 or size <= 0 or page_size <= 0:
        raise ValueError("Invalid VBAR slot")
    first = offset // page_size
    end = (offset + size + page_size - 1) // page_size
    if end > len(pages):
        return None
    return sum(not (int(flag) & 1) for flag in pages[first:end]) * page_size


def workspace_admits(missing, physical_free, reusable, allocated, baseline, reserve, scratch):
    """Direct mapping needs physical bytes; torch workspace can reuse its pool.

    A resident hit creates no new pages. Positive live torch growth spends
    the original workspace, but never spends the separate fallback scratch.
    Reclaimable VBAR residency is deliberately NOT counted as free here.
    """
    if missing is None or missing < 0:
        return False
    if missing == 0:
        return True
    physical_free = max(0, physical_free)
    reusable = max(0, reusable)
    remaining = max(0, reserve - max(0, allocated - baseline)) + max(0, scratch)
    return missing <= physical_free and missing + remaining <= physical_free + reusable


def same_layout(entries, plans):
    """Exact ordered module/part identity, not just an equal byte count."""
    return len(entries) == len(plans) and all(
        not entry.closed and not entry.disabled
        and entry.module_ref() is plan.module and entry.name == plan.name
        and entry.kind == plan.kind and entry.parts == plan.parts
        and entry.weight_snapshot.layout_key == plan.weight_snapshot.layout_key
        and (entry.bias_snapshot is None) == (plan.bias_snapshot is None)
        for entry, plan in zip(entries, plans))


def page_capacity(plans, capacity, slot_size):
    """Only publish a prefix wholly inside the actual native VA range."""
    result = []
    used = 0
    for plan in plans:
        size = slot_size(plan)
        if size <= 0:
            raise ValueError("Invalid VBAR slot size")
        if used + size > capacity:
            break
        result.append(plan)
        used += size
    return result
