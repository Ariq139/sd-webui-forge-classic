"""Keep the fast native path unless bounded execution has a memory purpose."""

def bounded_worth_trying(free, native_bytes, bounded_bytes, margin):
    if min(free, native_bytes, bounded_bytes, margin) < 0:
        return False
    return bounded_bytes < native_bytes and bounded_bytes + margin <= free < native_bytes + margin


def use_bounded_workspace(device, native_bytes, bounded_bytes, margin):
    if bounded_bytes >= native_bytes:
        return False
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    if cuda_free_bytes(device) >= native_bytes + margin:
        return False
    # Reusable allocator storage is not driver-free memory. Do not tile merely
    # because an earlier kernel left a large inactive allocation in the cache.
    from backend import memory_management as mm
    return bounded_worth_trying(mm.get_free_memory(device), native_bytes, bounded_bytes, margin)
