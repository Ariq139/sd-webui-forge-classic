"""Lazy, broadcast-aware accumulation for the native 2D conditioning loop."""
import torch


class ConditioningAccumulator:
    def __init__(self, reference):
        self.reference = reference
        self.value = self.count = None

    def add(self, prediction, weight, area, indices):
        x = self.reference
        height, width, top, left = area
        full = (indices is None and (height, width, top, left) ==
                (x.shape[2], x.shape[3], 0, 0))
        uniform = full and weight.ndim == x.ndim and weight.numel() == 1
        if self.value is None:
            self.value = torch.zeros_like(x)
            self.count = (x.new_full((1,) * x.ndim, 1e-37) if uniform
                          else torch.full_like(x, 1e-37))
        elif not uniform and self.count.numel() == 1 and self.count.shape != x.shape:
            self.count = self.count.expand_as(x).clone()
        if full:
            self.value += prediction * weight
            self.count += weight
        else:
            rows = slice(None) if indices is None else indices
            region = (rows, slice(None), slice(top, top + height), slice(left, left + width))
            self.value[region] += prediction * weight
            self.count[region] += weight

    def finish(self):
        if self.value is None:
            # Preserve the legacy accumulator semantics, including its
            # dtype-specific zero denominator for inactive FP16 conditions.
            self.value = torch.zeros_like(self.reference)
            self.count = self.reference.new_full((1,) * self.reference.ndim, 1e-37)
        self.value /= self.count
        return self.value
