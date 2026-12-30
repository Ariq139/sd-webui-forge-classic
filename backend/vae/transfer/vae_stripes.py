"""Raster-order VAE blending using circular live-stripe storage."""
from math import isfinite
import torch


def stripe_geometry_supported(scales, positions):
    return all(type(v) in (int, float) and isfinite(v) and v > 0 for v in (*scales, *positions))


def same_output_device(actual, requested):
    requested = torch.device(requested)
    if actual.type != requested.type:
        return False
    if requested.index is not None:
        return actual.index == requested.index
    if actual.type in ("cuda", "xpu"):
        return actual.index == getattr(torch, actual.type).current_device()
    return True


def stripe_execution_supported(samples, scales, positions):
    from backend.single_gpu_fastpaths import single_gpu_flag
    return (samples.ndim == 4 and single_gpu_flag("memory_safeguards")
            and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and (not samples.is_cuda or not torch.cuda.is_current_stream_capturing())
            and stripe_geometry_supported(scales, positions))


class StripeAccumulator:
    def __init__(self, destination, *, add=False):
        self.destination = destination
        self.add = add
        self.start = 0
        self.head = 0
        self.live = 0
        self.total = self.divisor = None

    def _spans(self, offset, rows):
        """Map consecutive logical rows to at most two physical slices."""
        capacity = self.total.shape[-2]
        index = (self.head + offset) % capacity
        first = min(rows, capacity - index)
        if first:
            yield slice(index, index + first), slice(0, first)
        if first < rows:
            yield slice(0, rows - first), slice(first, rows)

    def _ensure_capacity(self, height):
        if self.total is not None and self.total.shape[-2] >= height:
            return
        b, c, _, w = self.destination.shape
        total = self.destination.new_zeros((b, c, height, w))
        divisor = self.destination.new_zeros((b, 1, height, w))
        if self.total is not None and self.live:
            for physical, logical in self._spans(0, self.live):
                total[..., logical, :].copy_(self.total[..., physical, :])
                divisor[..., logical, :].copy_(self.divisor[..., physical, :])
        self.total, self.divisor = total, divisor
        self.head = 0

    def _flush(self, end):
        rows = end - self.start
        if rows <= 0:
            return
        live = min(rows, self.live)
        if live:
            for physical, logical in self._spans(0, live):
                total = self.total[..., physical, :]
                divisor = self.divisor[..., physical, :]
                target = self.destination[..., self.start + logical.start:self.start + logical.stop, :]
                total.div_(divisor)
                if self.add:
                    target.add_(total)
                else:
                    target.copy_(total)
                total.zero_()
                divisor.zero_()
        if live < rows:
            self.destination[..., self.start + live:end, :].fill_(float("nan"))
        if self.total is not None:
            self.head = (self.head + live) % self.total.shape[-2]
        self.live -= live
        self.start = end

    def blend(self, pixels, mask, y, x, *, fused=False):
        height, width = mask.shape[-2:]
        if (y < self.start or x < 0 or y + height > self.destination.shape[-2]
                or x + width > self.destination.shape[-1]):
            raise ValueError("VAE tile exceeds raster stripe geometry")
        self._flush(y)
        self._ensure_capacity(height)
        self.live = max(self.live, height)
        for physical, logical in self._spans(0, height):
            target = self.total[..., physical, x:x + width]
            part = pixels[..., logical, :]
            feather = mask[..., logical, :]
            if fused and part.dtype == feather.dtype == target.dtype:
                target.addcmul_(part, feather)
            else:
                target.add_(part * feather)
            self.divisor[..., physical, x:x + width].add_(feather)

    def finish(self):
        self._flush(self.destination.shape[-2])
        self.total = self.divisor = None
