"""Cooperative allocation-boundary reclamation; not a CUDA allocator hook.

Only optional, request-owned idle buffers are released here. Canonical model
weights and in-flight transfers remain under their existing patcher/stream
ownership. The ordinary allocation is still authoritative.
"""
from contextvars import ContextVar

import torch

MIB = 1024**2
MIN_ALLOCATION = 16*MIB
_BUSY = ContextVar("forge_native_pressure_busy", default=False)


def required_bytes(source, dtype=None):
    if type(source) in (torch.Tensor, torch.nn.Parameter):
        return source.numel() * (dtype or source.dtype).itemsize
    from backend.quantized_storage import packed_storage
    storage = packed_storage(source)
    if storage is None:
        return 0
    return sum(part.numel()*part.element_size() for part in storage.transfer_parts)


def deficit(free, required, margin):
    return max(0, int(required) + int(margin) - max(0, int(free)))


def relieve(device, required, *, margin=256*MIB):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (required < MIN_ALLOCATION or device.type != "cuda"
            or not single_gpu_flag("krea_comfy_memory")
            or _BUSY.get() or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.is_autocast_enabled(device.type)
            or torch.cuda.is_current_stream_capturing()):
        return 0
    from backend.krea_batch_policy import batch_guard_active
    if batch_guard_active():
        return 0
    from backend import memory_management as mm
    from backend.prefetch_runtime import current_prefetch_session
    from backend.weight_prefetch import active_weight_prefetch
    from backend.sampling.invariant_cache import (reclaim_invariants_for_transfer,
        reclaimable_adapter_bytes, reclaim_adapters_for_transfer, drain_host_invariant_copy,
        trim_host_invariants, retained_invariant_bytes)
    session = current_prefetch_session()
    active = active_weight_prefetch()
    if session is None:
        return 0
    # Do not evict active scratch, graph captures, or in-flight staging.
    # Retired pool entries are already event-protected by their owner.
    pools = []
    for pool in (session.pool, active.pool if active is not None else None):
        if pool is not None and not any(p is pool for p in pools):
            pools.append(pool)
    if session.ordinary is not None and not any(p is session.ordinary.pool for p in pools):
        pools.append(session.ordinary.pool)
    if not any(p.bytes for p in pools) and not retained_invariant_bytes():
        return 0
    before = mm.get_free_memory(device)
    needed = deficit(before, required, margin)
    if not needed:
        return 0
    token = _BUSY.set(True)
    try:
        from backend.performance import record_region
        with record_region("forge::native_allocation_pressure"):
            trim_host_invariants()
            drain_host_invariant_copy()
            for pool in pools:
                needed = deficit(mm.get_free_memory(device), required, margin)
                if not needed:
                    break
                pool.trim(max(0, pool.bytes-needed))
            needed = deficit(mm.get_free_memory(device), required, margin)
            if needed:
                # Do not allocate another host cache at an emergency
                # allocation boundary. Preserve already stored CPU entries.
                reclaim_invariants_for_transfer(needed, device, demote=False)
            needed = deficit(mm.get_free_memory(device), required, margin)
            if needed:
                reclaim_adapters_for_transfer(min(needed, reclaimable_adapter_bytes()))
            return max(0, mm.get_free_memory(device)-before)
    finally:
        _BUSY.reset(token)
