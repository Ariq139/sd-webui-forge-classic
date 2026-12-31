"""Scope-local cache of completed, exclusively owned staging allocations."""
from collections import OrderedDict

import torch


class StagingBufferPool:
    def __init__(self, budget, *, content_slots=1):
        self.budget = max(0, int(budget))
        self.bytes = 0
        self.content_slots = None if content_slots is None else max(1, int(content_slots))
        self.entries = OrderedDict()
        # Optional content identity, not additional tensor storage.
        self.contents = {}

    @staticmethod
    def key(parts):
        # Equal capacity and dtype can reuse the complete allocation.
        # Larger/sliced buffers remain deliberately excluded.
        return tuple((t.numel(), t.dtype) for t in parts)

    def _compatible(self, geometry):
        if self.content_slots == 1:
            return (geometry,) if geometry in self.entries else ()
        return tuple(key for key in self.entries if key[:2] == geometry)

    def _take(self, key, parts, max_bytes):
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

    def take(self, parts, device, *, max_bytes=None):
        keys = self._compatible((device, self.key(parts)))
        # Overwrite untagged allocations before discarding exact contents.
        for key in sorted(keys, key=lambda key: key in self.contents):
            values = self._take(key, parts, max_bytes)
            if values is not None:
                return values
        return None

    def take_cached(self, parts, device, source, *, max_bytes=None):
        geometry = (device, self.key(parts))
        key = geometry if self.content_slots == 1 else (*geometry, id(source))
        tag = self.contents.get(key)
        if tag is None:
            return None
        version, ready = tag
        if not version.matches(source):
            self.contents.pop(key, None)
            return None
        values = self._take(key, parts, max_bytes)
        return (values, ready) if values is not None else None

    def trim(self, available):
        limit = min(self.budget, max(0, available))
        while self.entries and self.bytes > limit:
            key = next(iter(self.entries))
            if self.content_slots != 1:
                key = next((k for k in self.entries if k not in self.contents), key)
            self._drop(key)

    def _drop(self, key):
        entry = self.entries.pop(key, None)
        self.contents.pop(key, None)
        if entry is not None:
            self.bytes -= entry[1]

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
            from backend.memory.transfer.transfer_arena import exact_arena
            if not allow_arena or not exact_arena(values):
                return False
        from backend.memory.transfer.transfer_arena import owned_storage_bytes
        size = owned_storage_bytes(values)
        limit = min(self.budget, max(0, available))
        if size > limit:
            return False
        geometry = (values[0].device, self.key(values))
        key = geometry
        if self.content_slots != 1:
            key = (*geometry, id(content[0].source) if content is not None else None)
        self._drop(key)
        if self.content_slots != 1:
            keys = self._compatible(geometry)
            slots = self.content_slots if self.content_slots is not None else max(1, limit // max(1, size))
            while len(keys) >= slots:
                self._drop(next((k for k in keys if k not in self.contents), keys[0]))
                keys = self._compatible(geometry)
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
