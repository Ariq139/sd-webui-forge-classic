"""A bounded stream-local activation workspace shared by native Krea projections."""
from contextlib import contextmanager
from math import prod

import torch


class ActivationScratch:
    def __init__(self, cap=32 * 1024**2):
        self.cap = cap
        self.buffer = None
        self.stream = None
        self.busy = False

    @property
    def bytes(self):
        return 0 if self.buffer is None else self.buffer.untyped_storage().nbytes()

    def trim(self, cap):
        self.cap = max(0, int(cap))
        if self.bytes > self.cap:
            self.clear()

    @contextmanager
    def borrow(self, like, shape):
        count = prod(shape)
        if self.busy or count * like.element_size() > self.cap:
            yield like.new_empty(shape)
            return
        stream = torch.cuda.current_stream(like.device) if like.is_cuda else None
        if (self.buffer is None or self.buffer.device != like.device or self.buffer.dtype != like.dtype
                or self.buffer.numel() < count or self.stream != stream):
            self.clear()
            self.buffer = like.new_empty(count)
            self.stream = stream
        self.busy = True
        try:
            yield self.buffer[:count].view(shape)
        finally:
            self.busy = False
            if self.bytes > self.cap:
                self.clear()

    def clear(self):
        if not self.busy:
            self.buffer = self.stream = None
