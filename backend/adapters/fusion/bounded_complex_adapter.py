"""Transactional, row-bounded reconstruction for additive LoHa and LoKr.

Preserve the existing FP32 intermediate, alpha rules, per-delta cast and
base weight addition. Build a private result before committing any row.
CP factors retain their original contraction orientation.
"""
import math

import torch

from backend.adapters.lora.adapter_tile_geometry import kron_row_tiles

MIB = 1024**2


def _factor(t):
    return (type(t) in (torch.Tensor, torch.nn.Parameter) and t.is_floating_point()
            and not t.requires_grad and t.device.type != "meta" and t.numel() > 0)


def _product_shape(up, down, core):
    if not _factor(up) or not _factor(down) or up.ndim != 2 or down.ndim != 2:
        return None
    if core is None:
        return (up.shape[0], down.shape[1]) if up.shape[1] == down.shape[0] else None
    if not _factor(core) or core.ndim != 4 or core.shape[:2] != (up.shape[0], down.shape[0]):
        return None
    return (up.shape[1], down.shape[1], *core.shape[2:])


def plan_adapter(adapter, shape, strength):
    from modules_forge.packages.comfy.weight_adapter.loha import LoHaAdapter
    from modules_forge.packages.comfy.weight_adapter.lokr import LoKrAdapter
    if type(strength) not in (int, float) or not math.isfinite(strength):
        return None
    if type(adapter) is LoHaAdapter:
        a, b, alpha, c, d, t1, t2, dora = adapter.weights
        if dora is not None or (t1 is None) != (t2 is None):
            return None
        if _product_shape(a, b, t1) != shape or _product_shape(c, d, t2) != shape:
            return None
        if alpha is not None and (type(alpha) not in (int, float) or not math.isfinite(alpha)):
            return None
        scale = strength * (alpha / b.shape[0] if alpha is not None else 1.0)
        factors = (a, b, c, d, t1, t2)
        return ("loha", factors, scale, ()) if math.isfinite(scale) else None
    if type(adapter) is not LoKrAdapter:
        return None
    a, b, alpha, a1, a2, b1, b2, t2, dora = adapter.weights
    if dora is not None:
        return None
    dim = None
    if a is None:
        ashape = _product_shape(a1, a2, None)
        if ashape is None:
            return None
        dim = a2.shape[0]
    elif _factor(a) and a.ndim == 2:
        ashape = tuple(a.shape)
        a1 = a2 = None
    else:
        return None
    if b is None:
        bshape = _product_shape(b1, b2, t2)
        if bshape is None:
            return None
        dim = b2.shape[0]
    elif _factor(b) and b.ndim in (2, 4) and t2 is None:
        bshape = tuple(b.shape)
        b1 = b2 = None
    else:
        return None
    expected = (ashape[0] * bshape[0], ashape[1] * bshape[1], *bshape[2:])
    if expected != shape:
        return None
    if alpha is not None and (type(alpha) not in (int, float) or not math.isfinite(alpha)):
        return None
    scale = strength * (alpha / dim if alpha is not None and dim is not None else 1.0)
    return ("lokr", (a, b, a1, a2, b1, b2, t2), scale, (ashape, bshape)) if math.isfinite(scale) else None


def reconstruct(weight, plan, rows):
    from backend import memory_management as mm
    kind, factors, scale, shapes = plan
    factors = tuple(None if t is None else mm.cast_to_device(t, weight.device, torch.float32) for t in factors)
    result = weight.clone()

    def product(a, b, t):
        return a @ b if t is None else torch.einsum("i j k l, j r, i p -> p r k l", t, b, a)

    def add(start, stop, delta):
        # Match the existing merge: scale in FP32, cast the complete delta
        # tile to the weight dtype, then add to the original dtype.
        result[start:stop].add_((scale * delta).to(dtype=weight.dtype))

    if kind == "loha":
        a, b, c, d, t1, t2 = factors
        for start in range(0, weight.shape[0], rows):
            stop = min(weight.shape[0], start + rows)
            left = product(a[start:stop] if t1 is None else a[:, start:stop], b, t1)
            right = product(c[start:stop] if t2 is None else c[:, start:stop], d, t2)
            left.mul_(right)
            del right
            add(start, stop, left)
            del left
    else:
        a, b, a1, a2, b1, b2, t2 = factors
        a = product(a1, a2, None) if a is None else a
        b = product(b1, b2, t2) if b is None else b
        if b.ndim == 4:
            a = a.unsqueeze(2).unsqueeze(2)
        for a0, a1, b0, b1, start, stop in kron_row_tiles(a.shape[0], b.shape[0], rows):
            delta = torch.kron(a[a0:a1].contiguous(), b[b0:b1].contiguous())
            add(start, stop, delta)
            del delta
    return result


def try_bounded_complex_merge(weight, adapter, strength, computation_dtype):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.model_specific.krea.krea_batch_policy import batch_guard_active, try_readonly_optional
    if (not single_gpu_flag("remaining_experiments") or batch_guard_active()
            or type(weight) is not torch.Tensor or not weight.is_cuda
            or weight.ndim not in (2, 4) or not weight.is_contiguous()
            or weight.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or computation_dtype != torch.float32 or weight.requires_grad
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(weight.device.type)):
        return None
    plan = plan_adapter(adapter, tuple(weight.shape), strength)
    if plan is None:
        return None
    kind, factors, _, shapes = plan
    dense = weight.numel() * 4
    if dense < 64 * MIB:
        return None
    from backend import memory_management as mm
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    # Count full factor products and the private destination. CP contractions
    # can use additional intermediate workspace; keep a conservative margin.
    factor_bytes = 4 * sum(t.numel() for t in factors if t is not None)
    products = 4 * sum(math.prod(shape) for shape in shapes)
    original = (3 if kind == "loha" else 2) * dense + factor_bytes + products
    if cuda_free_bytes(weight.device) >= original + 512 * MIB:
        return None
    row_elements = math.prod(weight.shape[1:])
    per_row = row_elements * (4 * 4 + weight.element_size())
    base = weight.numel() * weight.element_size() + factor_bytes + 2 * products
    free = mm.get_free_memory(weight.device)
    rows = min(weight.shape[0], max(0, min(32 * MIB, free - 512 * MIB - base)) // per_row)
    if rows < 1 or rows >= weight.shape[0] or (weight.shape[0] + rows - 1) // rows > 128:
        return None
    if kind == "lokr":
        outer, inner = shapes[0][0], shapes[1][0]
        # A Kronecker row boundary can require more tiles than ceil(N/rows).
        tiles = ((outer + rows // inner - 1) // (rows // inner) if inner <= rows
                 else outer * ((inner + rows - 1) // rows))
        if tiles > 128:
            return None
    if base + rows * per_row >= original:
        return None
    from backend.performance import record_region

    def merge():
        with record_region("forge::bounded_complex_adapter"):
            return reconstruct(weight, plan, rows)
    result = try_readonly_optional(merge, feature="bounded_complex_adapter")
    if result is None:
        return None
    weight.copy_(result)
    return weight
