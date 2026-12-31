"""Exact tensor fingerprints and bounded, independent CPU output storage."""
from collections import OrderedDict
from hashlib import sha256

import torch

MIB = 1024**2


def tensor_key(value, max_bytes=32 * MIB):
    if (type(value) is not torch.Tensor or value.layout != torch.strided
            or value.numel() * value.element_size() > max_bytes):
        return None
    # Include dtype and geometry, not only the payload. BF16 is hashed as bytes.
    raw = value.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy()
    # hashlib consumes the contiguous buffer directly; avoid a second
    # full host payload allocation while retaining the exact digest.
    return (value.dtype, tuple(value.shape), sha256(raw).digest())


class CpuOutputCache:
    def __init__(self, max_bytes, max_entries):
        self.max_bytes, self.max_entries = max_bytes, max_entries
        self.entries = OrderedDict()
        self.used = 0

    def clear(self):
        self.entries.clear()
        self.used = 0

    def get(self, key, device):
        entry = self.entries.get(key)
        if entry is None:
            return None
        self.entries.move_to_end(key)
        return tuple(v.to(device=device, copy=True) for v in entry)

    def put(self, key, values):
        size = sum(v.numel() * v.element_size() for v in values)
        if size <= 0 or size > self.max_bytes or self.max_entries < 1:
            return
        old = self.entries.pop(key, None)
        if old is not None:
            self.used -= sum(v.numel() * v.element_size() for v in old)
        while self.entries and (self.used + size > self.max_bytes or len(self.entries) >= self.max_entries):
            _, old = self.entries.popitem(last=False)
            self.used -= sum(v.numel() * v.element_size() for v in old)
        self.entries[key] = tuple(v.detach().to("cpu", copy=True).contiguous() for v in values)
        self.used += size
