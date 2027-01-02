import torch
import torch.nn.functional as F

from backend import memory_management
from backend.operations import ForgeOperations as ops

CACHE_T = 2

STRIP_ELEMS = 2**24


class FeatureHistory(list):
    """Clip-local spare buffers; never overwrite history still read by a strip."""

    def __init__(self, count, device, budget):
        super().__init__([None] * count)
        self.stream = torch.cuda.current_stream(device)
        self.device = device
        self.budget = budget
        self.spares = {}
        self.bytes = 0

    def buffer(self, x, shape):
        if self.budget and (x.device != self.device or torch.cuda.current_stream(x.device) != self.stream):
            self.spares.clear()
            self.bytes = self.budget = 0
        key = (tuple(shape), x.dtype)
        rows = self.spares.get(key)
        if rows:
            value = rows.pop()
            self.bytes -= value.numel() * value.element_size()
            if not rows:
                del self.spares[key]
            return value
        try:
            return x.new_empty(shape)
        except torch.OutOfMemoryError as error:
            from backend.memory_errors import is_device_allocation_oom
            if not self.spares or not is_device_allocation_oom(error, x.device):
                raise
        # Do not let optional idle spares trigger a VAE-wide retry.
        self.spares.clear()
        self.bytes = self.budget = 0
        return x.new_empty(shape)

    def retire(self, values):
        # Only completed native cached_chain allocations are offered. The
        # same compute stream orders their last reads before later writes.
        if not self.budget:
            return
        if torch.cuda.current_stream(self.device) != self.stream:
            self.spares.clear()
            self.bytes = self.budget = 0
            return
        for value in values:
            if (type(value) is not torch.Tensor or value.device != self.device
                    or not value.is_contiguous() or value.storage_offset()):
                continue
            size = value.numel() * value.element_size()
            if (not size or self.bytes + size > self.budget
                    or value.untyped_storage().nbytes() != size):
                continue
            self.spares.setdefault((tuple(value.shape), value.dtype), []).append(value)
            self.bytes += size


def feature_history(owner, count, device):
    """Leave ordinary lists authoritative outside audited CUDA inference."""
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.device_capability import cuda_inference_context
    from backend.sampling.invariant_cache import cache_dependencies_safe
    if (device.type == "cuda" and single_gpu_flag("experimental_memory_optimizations")
            and cuda_inference_context(device) and cache_dependencies_safe(owner)):
        from backend.nn.wan_vae import native_history_owner
        if not native_history_owner(owner):
            return [None] * count
        from backend.physical_vram import cuda_free_bytes
        budget = min(32 * 1024**2, max(0, cuda_free_bytes(device) - 1024**3) // 16)
        if budget:
            return FeatureHistory(count, device, budget)
    return [None] * count


def torch_cat_if_needed(xl, dim):
    xl = [x for x in xl if x is not None and x.shape[dim] > 0]
    if len(xl) > 1:
        return torch.cat(xl, dim)
    elif len(xl) == 1:
        return xl[0]
    else:
        return None


class CausalConv3d(ops.Conv3d):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._padding = 2 * self.padding[0]
        self.padding = (0, self.padding[1], self.padding[2])

    def forward(self, x, cache_x=None):
        if cache_x is None and x.shape[2] == 1:
            if type(self) is CausalConv3d:
                from backend.model_specific.wan.wan_decode_transfer import try_single_frame_conv
                output = try_single_frame_conv(self, x)
                if output is not None:
                    return output
            return super().forward(x, autopad="causal_zero")

        if self._padding > 0:
            padding_needed = self._padding
            if cache_x is not None:
                cache_x = cache_x.to(x.device)
                padding_needed = max(0, padding_needed - cache_x.shape[2])
            padding = None
            if padding_needed:
                padding_shape = list(x.shape)
                padding_shape[2] = padding_needed
                padding = torch.zeros(padding_shape, device=x.device, dtype=x.dtype)
            x = torch_cat_if_needed([padding, cache_x, x], dim=2)
            del cache_x

        return super().forward(x)


_NATIVE_CAUSAL_CONV_FORWARD = CausalConv3d.forward


def strip_apply(fn, x, scale=1, halo=1, out=None, accumulate=False):
    result = _strip_apply(fn, x, scale, halo, out, accumulate)
    retire = getattr(fn, "_forge_retire_history", None)
    if retire is not None:
        retire()
    return result


def _strip_apply(fn, x, scale=1, halo=1, out=None, accumulate=False):
    n = -(-x.numel() * scale * scale // STRIP_ELEMS)
    if n <= 1 and out is None:
        return fn(x, 0)
    size = x.shape[-2]

    step = max(halo, -(-size // n))
    put = torch.Tensor.add_ if accumulate else torch.Tensor.copy_
    held = None
    for a in range(0, size, step):
        b = min(size, a + step)
        lo = max(0, a - halo)
        y = fn(x.narrow(-2, lo, min(size, b + halo) - lo), lo).narrow(-2, (a - lo) * scale, (b - a) * scale)
        if memory_management.is_device_mps(x.device):
            memory_management.synchronize()
        if out is None:
            out = y.new_empty(*y.shape[:-2], size * scale, y.shape[-1])
        if held is not None:
            put(out.narrow(-2, a * scale - held.shape[-2], held.shape[-2]), held)
        keep = min(halo, b - a)
        put(out.narrow(-2, a * scale, (b - a - keep) * scale), y.narrow(-2, 0, (b - a - keep) * scale))
        held = y.narrow(-2, (b - a - keep) * scale, keep * scale).clone() if keep else None
    if held is not None:
        put(out.narrow(-2, size * scale - held.shape[-2], held.shape[-2]), held)

    return out


def cached_chain(layers, x, feat_cache=None, feat_idx=[0]):
    convs = [layer for layer in layers if isinstance(layer, CausalConv3d)]
    old = new = [None] * len(convs)
    if feat_cache is not None:
        i = feat_idx[0]
        feat_idx[0] += len(convs)
        old = feat_cache[i : i + len(convs)]
        shapes = [(x.shape[0], conv.in_channels, min(CACHE_T, x.shape[2]), *x.shape[-2:]) for conv in convs]
        new = ([feat_cache.buffer(x, shape) for shape in shapes] if type(feat_cache) is FeatureHistory
               else [x.new_empty(shape) for shape in shapes])
        feat_cache[i : i + len(convs)] = new

    def fn(s, lo):
        k = 0
        for layer in layers:
            if isinstance(layer, CausalConv3d):
                if new[k] is not None:
                    off = min(lo, k)
                    new[k].narrow(-2, lo + off, s.shape[-2] - off).copy_(s[:, :, -CACHE_T:, off:])
                s = layer(s, None if old[k] is None else old[k].narrow(-2, lo, s.shape[-2]))
                k += 1
            else:
                s = layer(s)
        return s

    if type(feat_cache) is FeatureHistory:
        def retire():
            # Old buffers must survive ALL overlapping spatial strips.
            feat_cache.retire(old)
            old.clear()
        fn._forge_retire_history = retire
    return fn


def strip_residual(block, x, feat_cache=None, feat_idx=[0]):
    fn = cached_chain(block.residual, x, feat_cache, feat_idx)
    if block.in_dim == block.out_dim:
        return strip_apply(fn, x, halo=2, out=x, accumulate=True)
    out = x.narrow(1, 0, block.out_dim) if block.in_dim > block.out_dim else None

    def residual(s, lo):
        return fn(s, lo).add_(block.shortcut(s))
    if hasattr(fn, "_forge_retire_history"):
        residual._forge_retire_history = fn._forge_retire_history
    return strip_apply(residual, x, halo=2, out=out)


def strip_down(resample, x):
    rows = x.shape[-2] // 2
    n = -(-x.numel() // STRIP_ELEMS)
    if n <= 1:
        return resample(x)
    step = -(-rows // n)
    out = None
    for a in range(0, rows, step):
        b = min(rows, a + step)
        hi = min(x.shape[-2], 2 * b + 1)
        y = resample[1](F.pad(x.narrow(-2, 2 * a, hi - 2 * a), (0, 1, 0, int(hi == x.shape[-2]))))
        if out is None:
            out = y.new_empty(*y.shape[:-2], rows, y.shape[-1])
        out.narrow(-2, a, b - a).copy_(y)
    return out


def keep_two_frames(feat_cache, i, old):
    for j, o in enumerate(old):
        if o is not None and feat_cache[i + j].shape[2] < CACHE_T:
            feat_cache[i + j] = torch.cat([o[:, :, -1:], feat_cache[i + j]], 2)
