"""Optional per-sampler combined INT8 operand reuse, on the same CUDA stream."""

MIB = 1024**2


class PackedProjectionCache:
    def __init__(self, limit=32 * MIB):
        self.limit = limit
        self.entries = {}
        self.bytes = 0
        self.blocked = False

    def get(self, key, stamp):
        entry = self.entries.get(key)
        if entry is None:
            return None
        old_stamp, sources, operands, size = entry
        if old_stamp != stamp:
            self.entries.pop(key)
            self.bytes -= size
            return None
        return operands

    def remember(self, key, stamp, sources, operands, size, allowance):
        if (self.blocked or key in self.entries or len(self.entries) >= 2 or size <= 0
                or self.bytes + size > self.limit or size > allowance // 2):
            return False
        self.entries[key] = (stamp, sources, operands, size)
        self.bytes += size
        return True

    def clear(self):
        self.entries.clear()
        self.bytes = 0

    def reclaim_for_transfer(self, required):
        """Give the authoritative look-ahead transfer priority, once."""
        if not 0 < required <= self.bytes:
            return False
        self.clear()
        self.blocked = True
        return True

    def reset(self):
        self.clear()
        self.blocked = False


def group_stamp(layers, group):
    from backend.memory.residency.resident_denoiser_graph import tensor_stamp
    stamps = []
    for layer, (weight, raw, scale, bias) in zip(layers, group):
        r, s = tensor_stamp(raw, storage=True), tensor_stamp(scale, storage=True)
        b = tensor_stamp(bias, storage=True) if bias is not None else None
        if r is None or s is None or (bias is not None and b is None):
            return None
        p = weight._params
        stamps.append((id(layer), id(weight), r, s, b, p.orig_dtype,
                       tuple(p.orig_shape), p.convrot, p.convrot_groupsize))
    return tuple(stamps)


def reuse_context(source, layers, group):
    import torch
    from backend import memory_management as mm
    from backend.memory.transfer.prefetch_runtime import current_prefetch_session
    from backend.memory.transfer.weight_prefetch import has_prefetched_weights
    session = current_prefetch_session()
    if session is None or torch.cuda.is_current_stream_capturing():
        return None
    cache = session.packed_projections
    if cache.blocked:
        return None
    if mm.host_pressure_level() or torch.cuda.mem_get_info(source.device)[0] < 512 * MIB:
        cache.clear()
        return None
    if has_prefetched_weights(layers):
        return None
    stamp = group_stamp(layers, group)
    if stamp is None:
        return None
    stream = torch.cuda.current_stream(source.device)
    key = (tuple(id(layer) for layer in layers), source.device, source.dtype, stream.cuda_stream)
    if key not in cache.entries and len(cache.entries) >= 2:
        return None
    return cache, key, stamp


def remember_projection(reuse, layers, group, operands):
    from backend.memory.transfer.prefetch_runtime import request_workspace_cap, retained_transfer_bytes, remaining_workspace_budget
    from backend.quantization.layouts.activation_quantization import retained_activation_bytes
    from backend.sampling.invariant_cache import retained_invariant_bytes
    cache, key, stamp = reuse
    if group_stamp(layers, group) != stamp:
        return
    from backend.memory.transfer.transfer_arena import owned_storage_bytes
    # Grouped views may share one packed allocation. Charge the actual unique
    # backing storage, not the same arena once per operand.
    size = owned_storage_bytes(v for v in operands if v is not None)
    capacity = request_workspace_cap()
    # Cache reuse is subordinate to ordinary transfer overlap. Retain no
    # more than one quarter of the shared request cap, even when empty.
    if cache.bytes + size > capacity // 4:
        return
    allowance = remaining_workspace_budget(capacity, retained_transfer_bytes(),
                                           retained_activation_bytes(), retained_invariant_bytes())
    # Keep original CPU owners alive, as well as the combined GPU storage.
    # Invalidate on version/identity change; never retain adapter results.
    cache.remember(key, stamp, (tuple(layers), group), operands, size, allowance)
