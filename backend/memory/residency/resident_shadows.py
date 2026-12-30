"""Reclaimable CPU originals for audited exact, versioned native placement."""
from weakref import WeakKeyDictionary, ref

import torch

GIB = 1024**3
_POOLS = WeakKeyDictionary()


def shadow_capacity(total, available, commit=None, pressure=0):
    if total < 24 * GIB or pressure:
        return 0
    headroom = min(available, commit) if commit is not None else available
    return max(0, min(6 * GIB, total // 8, headroom - max(4 * GIB, total // 5)))


def tensor_stamp(value):
    try:
        return (id(value), value._version, value.data_ptr(), value.device, value.dtype,
                tuple(value.shape), tuple(value.stride()), value.storage_offset())
    except (RuntimeError, TypeError, NotImplementedError):
        return None


def weight_stamp(weight):
    """Stamp dense or admitted packed weights on either placement device."""
    try:
        if type(weight) is torch.nn.Parameter:
            stamp = tensor_stamp(weight)
            if stamp is None:
                return None
            return ((stamp,), type(weight), weight.dtype, tuple(weight.shape),
                    tuple(weight.stride()), weight.requires_grad)
        if weight._layout_cls != "TensorWiseINT8Layout":
            from backend.memory.residency.native_resident_storage import packed_stamp
            return packed_stamp(weight, tensor_stamp)
        p = weight._params
        # Wrapper tensors need not expose data_ptr/storage. Track their
        # identity and version plus both actual backing tensors.
        stamps = ((id(weight), weight._version), tensor_stamp(weight._qdata), tensor_stamp(p.scale))
        if any(s is None for s in stamps):
            return None
        return (stamps, type(weight), weight._layout_cls, type(p), p.orig_dtype,
                tuple(p.orig_shape), p.is_weight, p.convrot, p.convrot_groupsize, p.transposed,
                getattr(p, "tiled", False))
    except (AttributeError, RuntimeError, TypeError, NotImplementedError):
        return None


class ShadowPool:
    def __init__(self):
        self.entries = {}
        self.bytes = 0
        self.revision = None

    def drop(self, name):
        entry = self.entries.pop(name, None)
        if entry is not None:
            self.bytes -= entry[-1]

    def clear(self):
        self.entries.clear()
        self.bytes = 0

    def prune(self):
        # Called at placement boundaries, not during a copy or denoiser step.
        # A shadow without its exact live destination has no reuse value.
        for name, entry in tuple(self.entries.items()):
            destination = entry[3]()
            if destination is None or not self.matches(name, destination):
                self.drop(name)

    def trim(self, capacity):
        for name in tuple(self.entries):
            if self.bytes <= max(0, capacity):
                break
            self.drop(name)

    def put(self, name, source, destination, size, capacity):
        self.drop(name)
        a, b = weight_stamp(source), weight_stamp(destination)
        if (a is None or b is None or size <= 0 or self.bytes + size > capacity
                or source.device.type != "cpu" or destination.device.type != "cuda"
                or a[1:] != b[1:]):
            return False
        self.entries[name] = (source, a, b, ref(destination), size)
        self.bytes += size
        return True

    def matches(self, name, weight):
        entry = self.entries.get(name)
        return (entry is not None and entry[3]() is weight
                and weight_stamp(entry[0]) == entry[1] and weight_stamp(weight) == entry[2])

    def take(self, name, weight):
        entry = self.entries.get(name)
        source = entry[0] if self.matches(name, weight) else None
        self.drop(name)
        return source


def existing_pool(root):
    return _POOLS.get(root)


def trim_shadow_pools(capacity):
    """Enforce the global cap on live originals; oldest placement first."""
    pools = tuple(_POOLS.values())
    for pool in pools:
        pool.prune()
    excess = max(0, sum(pool.bytes for pool in pools) - max(0, capacity))
    for pool in pools:
        if not excess:
            break
        before = pool.bytes
        pool.trim(before - excess)
        excess = max(0, excess - (before - pool.bytes))


def pool_for(root, capacity, revision=None):
    # Keep weak ownership; insertion order is last placement, not every
    # lookup. Never evict another owner just to make room for a new shadow.
    pool = _POOLS.pop(root, None)
    if pool is None:
        pool = ShadowPool()
    _POOLS[root] = pool
    if pool.revision != revision:
        pool.clear()
        pool.revision = revision
    trim_shadow_pools(capacity)
    other = sum(p.bytes for owner, p in list(_POOLS.items()) if owner is not root)
    return pool, max(0, capacity - other)


def has_shadows():
    return any(pool.bytes for pool in list(_POOLS.values()))


def reclaim_shadows():
    for pool in list(_POOLS.values()):
        pool.clear()
