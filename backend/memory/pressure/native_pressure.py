"""Cooperative allocation-boundary reclamation; not a CUDA allocator hook.

Only optional, request-owned idle buffers are released inside the forward.
Unresolved pressure may request shadow-backed eviction at a later, clean
sampling boundary. The ordinary allocation remains authoritative.
"""
from contextvars import ContextVar
from math import isfinite

import torch

MIB = 1024**2
MIN_ALLOCATION = 16 * MIB
_BUSY = ContextVar("forge_native_pressure_busy", default=False)


def required_bytes(source, dtype=None):
    if type(source) in (torch.Tensor, torch.nn.Parameter):
        return source.numel() * (dtype or source.dtype).itemsize
    from backend.quantization.layouts.quantized_storage import packed_storage
    storage = packed_storage(source)
    if storage is None:
        return 0
    return sum(part.numel() * part.element_size() for part in storage.transfer_parts)


def deficit(free, required, margin):
    return max(0, int(required) + int(margin) - max(0, int(free)))


def relieve(device, required, *, margin=256 * MIB):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (required < MIN_ALLOCATION or device.type != "cuda"
            or not single_gpu_flag("experimental_memory_optimizations")
            or _BUSY.get() or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.is_autocast_enabled(device.type)
            or torch.cuda.is_current_stream_capturing()):
        return 0
    from backend.execution.workspace.batch_runtime import batch_guard_active
    if batch_guard_active():
        return 0
    from backend import memory_management as mm
    from backend.memory.transfer.prefetch_runtime import current_prefetch_session
    from backend.memory.transfer.weight_prefetch import active_weight_prefetch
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
    ordinary = session.ordinary
    if ordinary is not None and not any(p is ordinary.pool for p in pools):
        pools.append(ordinary.pool)
    stage_pool = session.stage_pools.get(device)
    if stage_pool is not None and not any(p is stage_pool for p in pools):
        pools.append(stage_pool)
    from backend.sampling.invariant_cache import current_invariant_revision
    revision = current_invariant_revision()
    if not any(p.bytes for p in pools) and not retained_invariant_bytes() and not (ordinary is not None and ordinary.pending):
        if revision is not None:
            observe_pressure(session, revision, device, mm.get_free_memory(device), required, margin)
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
            if ordinary is not None and ordinary.pending and deficit(mm.get_free_memory(device), required, margin):
                # Only completion-proven retired owners can be dropped;
                # an in-flight copy or an active borrower is never reclaimed.
                ordinary.reap(0, reuse=False)
            for pool in pools:
                needed = deficit(mm.get_free_memory(device), required, margin)
                if not needed:
                    break
                pool.trim(max(0, pool.bytes - needed))
            needed = deficit(mm.get_free_memory(device), required, margin)
            if needed:
                # Do not allocate another host cache at an emergency
                # allocation boundary. Preserve already stored CPU entries.
                reclaim_invariants_for_transfer(needed, device, demote=False)
            needed = deficit(mm.get_free_memory(device), required, margin)
            if needed:
                reclaim_adapters_for_transfer(min(needed, reclaimable_adapter_bytes()))
            after = mm.get_free_memory(device)
            observe_pressure(session, revision, device, after, required, margin)
            return max(0, after - before)
    finally:
        _BUSY.reset(token)


# Relocation is bounded by the observed deficit and existing CPU originals,
# not a fixed number of retries or bytes. Keep a noise floor and remember
# failed observations so identical pressure cannot cause eviction churn.
MIN_EVICTION = 64 * MIB


def pressure_retryable(failed, target, amount):
    return (failed is None or target >= failed[0] + MIN_EVICTION
            or amount >= failed[1] + MIN_EVICTION)


def observe_pressure(session, revision, device, free, required, margin):
    amount = deficit(free, required, margin)
    if revision is None or amount < MIN_EVICTION:
        return
    target = max(0, int(required) + int(margin))
    failed = session.native_pressure_failures.get((revision, device))
    if not pressure_retryable(failed, target, amount):
        return
    previous = session.native_pressure_observation
    if (previous is None or previous[:2] != (revision, device)
            or target > previous[3] or target == previous[3] and amount > previous[2]):
        session.native_pressure_observation = (revision, device, amount, target)


def outstanding_pressure(observed, free):
    """Do not act on a stale deficit after optional owners have retired."""
    return min(observed[2], deficit(free, observed[3], 0))


def select_shadows(candidates, needed, limit=None):
    """Release at most the deficit plus one indivisible, eligible weight.

    An explicit caller limit remains supported. Prefer measured low exposed
    transfer cost; unknown/unmeasured candidates are never moved.
    """
    if not isfinite(needed) or needed <= 0:
        return frozenset()
    target = int(needed)
    if limit is not None:
        target = min(target, max(0, int(limit)))
    selected, size = [], 0
    eligible = (row for row in candidates if row[1] > 0 and type(row[2]) in (int, float)
                and isfinite(row[2]) and row[2] > 0)
    for name, bytes_, cost in sorted(eligible, key=lambda row: (row[2] / row[1], row[2], row[0])):
        if size >= target:
            break
        if limit is None or bytes_ <= limit - size:
            selected.append(name)
            size += bytes_
    return frozenset(selected)


def evict_at_boundary(patcher, device, revision):
    from backend.memory.transfer.prefetch_runtime import current_prefetch_session, release_idle_prefetch
    session = current_prefetch_session()
    if session is None or session.native_pressure_observation is None:
        return 0
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.args import args, dynamic_args
    from backend import memory_management as mm
    from backend.memory.transfer.weight_prefetch import active_weight_prefetch
    from backend.execution.workspace.batch_runtime import batch_guard_active
    from backend.patcher.base import ModelPatcher
    from backend.patcher.unet import UnetPatcher
    from backend.memory.placement.resident_placement import _contract, _leaf, native_transfer_request, _generalized_request
    from backend.memory.residency.resident_shadows import existing_pool
    from backend.execution.stages.stage_architectures import residency_prefixes
    from backend.memory.residency.runtime_residency import runtime_evidence, placement_evidence
    observed, session.native_pressure_observation = session.native_pressure_observation, None
    if (observed[:2] != (revision, device)
            or not single_gpu_flag("experimental_memory_optimizations") or device.type != "cuda"
            or type(patcher) not in (ModelPatcher, UnetPatcher)
            or patcher.load_device != device or patcher.offload_device.type != "cpu"
            or mm.vram_state not in (mm.VRAMState.NORMAL_VRAM, mm.VRAMState.LOW_VRAM)
            or getattr(args, "gpu_only", False) or getattr(args, "deterministic", False)
            or dynamic_args.ref_latents or dynamic_args.is_referencing or dynamic_args.context_handler is not None
            or active_weight_prefetch() is not None or batch_guard_active()
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(device.type)
            or not any(loaded.model is patcher for loaded in mm.current_loaded_models)):
        return 0
    needed = outstanding_pressure(observed, mm.get_free_memory(device))
    if needed < MIN_EVICTION:
        return 0
    key = (revision, device)
    if not pressure_retryable(session.native_pressure_failures.get(key), observed[3], needed):
        return 0
    from modules.generation.conditioning.lora_schedule import blocks_parallel
    if blocks_parallel() or mm.host_pressure_level() or not _contract(patcher):
        return 0
    if not (native_transfer_request(patcher) or _generalized_request(patcher)):
        return 0
    root = patcher.model
    pool = existing_pool(root)
    if (pool is None or pool.revision != patcher.patches_uuid
            or root.current_weight_patches_uuid != patcher.patches_uuid):
        return 0
    prefixes = residency_prefixes(root.diffusion_model)
    evidence = runtime_evidence(root.diffusion_model, device, patcher.patches_uuid)
    placement = placement_evidence(root.diffusion_model, device, patcher.patches_uuid)
    candidates = []
    for name, entry in pool.entries.items():
        if not name.startswith("diffusion_model.") or (*key, name) in session.native_pressure_evicted:
            continue
        relative = name[len("diffusion_model."):]
        if not relative.startswith(prefixes):
            continue
        try:
            module = root.get_submodule(name)
        except AttributeError:
            continue
        if (not getattr(module, "forge_patched_weights", False) or not _leaf(module)
                or module.weight.device != device or not pool.matches(name, module.weight)):
            continue
        size = entry[-1]
        candidates.append((name, size, evidence.get(relative, placement.get(relative))))
    names = select_shadows(candidates, needed)
    if not names:
        session.native_pressure_failures[key] = (observed[3], needed)
        return 0
    # No consumer or asynchronous staging may survive a canonical rebind.
    torch.cuda.synchronize(device)
    session.close_ordinary()
    release_idle_prefetch()
    from backend.sampling.invariant_cache import clear_invariants, drain_host_invariant_copy
    drain_host_invariant_copy()
    clear_invariants()
    before = mm.get_free_memory(device)
    needed = outstanding_pressure(observed, before)
    if needed < MIN_EVICTION:
        return 0
    names = select_shadows(candidates, needed)
    if not names:
        return 0
    session.native_pressure_attempts += 1
    freed = patcher.partially_unload(patcher.offload_device, needed, shadow_names=names)
    after = mm.get_free_memory(device)
    for name in names:
        if root.get_submodule(name).weight.device != device:
            session.native_pressure_evicted.add((*key, name))
    if freed and after > before:
        session.native_pressure_failures.pop(key, None)
    else:
        # A failed or ineffective eviction may be reconsidered only when
        # the observed workload requirement materially increases.
        session.native_pressure_failures[key] = (observed[3], needed)
    if freed:
        mm.logger.info("Deferred allocation-pressure eviction: %.0f MiB weights, %.0f MiB free-memory change",
                       freed / MIB, (after - before) / MIB)
    return freed
