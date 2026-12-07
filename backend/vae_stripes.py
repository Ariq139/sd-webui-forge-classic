"""Raster-order VAE blending with only the live output stripe and divisor."""
from math import isfinite
import torch


def stripe_geometry_supported(scales, positions):
    return all(type(v) in (int, float) and isfinite(v) and v > 0 for v in (*scales, *positions))


class StripeAccumulator:
    def __init__(self, destination, *, add=False):
        self.destination = destination
        self.add = add
        self.start = 0
        self.total = self.divisor = None

    def _flush(self, end):
        rows = end - self.start
        if rows <= 0:
            return
        live = min(rows, self.total.shape[-2]) if self.total is not None else 0
        if live:
            normalized = self.total[..., :live, :].div_(self.divisor[..., :live, :])
            target = self.destination[..., self.start:self.start + live, :]
            if self.add:
                target.add_(normalized)
            else:
                target.copy_(normalized)
        if live < rows:
            # Match zero accumulator / zero divisor on uncovered rows.
            self.destination[..., self.start + live:end, :].fill_(float("nan"))
        if self.total is not None and live < self.total.shape[-2]:
            self.total = self.total[..., live:, :].clone()
            self.divisor = self.divisor[..., live:, :].clone()
        else:
            self.total = self.divisor = None
        self.start = end

    def blend(self, pixels, mask, y, x, *, fused=False):
        height, width = mask.shape[-2:]
        if (y < self.start or x < 0 or y + height > self.destination.shape[-2]
                or x + width > self.destination.shape[-1]):
            raise ValueError("VAE tile exceeds raster stripe geometry")
        self._flush(y)
        if self.total is None or self.total.shape[-2] < height:
            b, c, _, w = self.destination.shape
            total = self.destination.new_zeros((b, c, height, w))
            divisor = self.destination.new_zeros((b, 1, height, w))
            if self.total is not None:
                old = self.total.shape[-2]
                total[..., :old, :].copy_(self.total)
                divisor[..., :old, :].copy_(self.divisor)
            self.total, self.divisor = total, divisor
        target = self.total[..., :height, x:x+width]
        if fused and pixels.dtype == mask.dtype == target.dtype:
            target.addcmul_(pixels, mask)
        else:
            target.add_(pixels * mask)
        self.divisor[..., :height, x:x+width].add_(mask)

    def finish(self):
        self._flush(self.destination.shape[-2])
