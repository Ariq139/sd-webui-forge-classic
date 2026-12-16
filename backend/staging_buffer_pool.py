"""Scope-local cache of completed, exclusively owned staging allocations."""
from collections import OrderedDict

import torch


class StagingBufferPool:
    def __init__(self, budget):
        self.budget = max(0, int(budget))
        self.bytes = 0
        self.entries = OrderedDict()
        # Optional content identity, not additional tensor storage.
        self.contents = {}

    @staticmethod
    def key(parts):
        # Equal capacity and dtype can reuse the complete allocation.
        # Larger/sliced buffers remain deliberately excluded.
        return tuple((t.numel(), t.dtype) for t in parts)

    def take(self, parts, device, *, max_bytes=None):
        key = (device, self.key(parts))
        if max_bytes is not None and key in self.entries and self.entries[key][1] > max_bytes:
            return None
        entry = self.entries.pop(key, None)
        self.contents.pop(key, None)
        if entry is None:
            return None
        values, size = entry
        self.bytes -= size
        if all(value.shape == part.shape for value, part in zip(values, parts)):
            return values
        return tuple(value.view(part.shape) for value, part in zip(values, parts))

    def take_cached(self, parts, device, source, *, max_bytes=None):
        key = (device, self.key(parts))
        tag = self.contents.get(key)
        if tag is None:
            return None
        version, ready = tag
        if not version.matches(source):
            self.contents.pop(key, None)
            return None
        values = self.take(parts, device, max_bytes=max_bytes)
        return (values, ready) if values is not None else None

    def trim(self, available):
        limit = min(self.budget, max(0, available))
        while self.entries and self.bytes > limit:
            key, (_, size) = self.entries.popitem(last=False)
            self.contents.pop(key, None)
            self.bytes -= size

    def offer(self, values, available, *, content=None, allow_arena=False):
        # Only independent full storages or an explicitly admitted, complete
        # arena can be written by a later copy. All consumers must be finished.
        if not values or any(type(t) is not torch.Tensor or not t.is_contiguous()
                             or not t.numel() or t.device != values[0].device for t in values):
            return False
        independent = (all(t.storage_offset() == 0 and
                           t.untyped_storage().nbytes() == t.numel() * t.element_size() for t in values)
                       and len({t.untyped_storage().data_ptr() for t in values}) == len(values))
        if not independent:
            from backend.transfer_arena import exact_arena
            if not allow_arena or not exact_arena(values):
                return False
        from backend.transfer_arena import owned_storage_bytes
        size = owned_storage_bytes(values)
        limit = min(self.budget, max(0, available))
        if size > limit:
            return False
        key = (values[0].device, self.key(values))
        previous = self.entries.pop(key, None)
        self.contents.pop(key, None)
        if previous is not None:
            self.bytes -= previous[1]
        self.trim(limit - size)
        self.entries[key] = (values, size)
        if content is not None:
            self.contents[key] = content
        self.bytes += size
        return True

    def clear(self):
        self.entries.clear()
        self.contents.clear()
        self.bytes = 0
