"""Optional CPU conditioning cache budget, independent of model-manager imports."""
from math import isfinite
from sys import getsizeof

MIB = 1024**2


def cache_capacity(total, available, commit=None):
    from backend.memory.pressure.memory_pressure import pressure_level
    if not all(isfinite(n) and n > 0 for n in (total, available)):
        return 0
    headroom = min(available, commit) if commit is not None else available
    if not isfinite(headroom) or headroom <= 0 or pressure_level(total, available, commit) != 0:
        return 0
    # At 16 GiB physical RAM, the former 64 MiB cap remains the ceiling.
    # Large hosts can retain more; available/commit headroom may only tighten it.
    return max(0, min(int(total // 256), int(headroom // 32)))


def live_cache_capacity():
    try:
        import psutil
        from backend.memory.pressure.memory_pressure import windows_commit_headroom
        memory = psutil.virtual_memory()
        return cache_capacity(memory.total, memory.available, windows_commit_headroom())
    except (ImportError, OSError, AttributeError, ValueError):
        return 0


def key_bytes(value):
    # Charge Python metadata in addition to tensor payload. Keys are known
    # immutable primitive/tuple structures, not arbitrary extension objects.
    size = getsizeof(value)
    if type(value) in (tuple, list):
        size += sum(key_bytes(part) for part in value)
    return size


def key_fits(chunks, budget):
    # Conservative estimate before building the exact tuple/float-bit key.
    # Keep key construction bounded even for malformed or extreme prompts.
    if budget <= 0:
        return False
    size = 64
    for row in chunks:
        size += 64 + 160 * len(row)
        if size > budget:
            return False
    return True
