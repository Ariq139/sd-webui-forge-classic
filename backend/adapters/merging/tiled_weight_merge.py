"""Bound temporary dense and packed INT8 storage during additive LoRA merges.

The patcher owns backups and publishes weights only after success. Packed
INT8 retains the original full-matrix seeded requantizer; unsupported
layouts and adapter types keep the ordinary path.
"""
import math
import torch

MIB = 1024**2
DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def plain_plans(weight, patches):
    if (type(weight) not in (torch.Tensor, torch.nn.Parameter)
            or weight.ndim != 2 or weight.dtype not in DTYPES or not weight.is_contiguous()
            or weight.requires_grad or not weight.numel() or not patches):
        return None
    return additive_plans(tuple(weight.shape), patches)


def additive_plans(shape, patches):
    from modules_forge.packages.comfy.weight_adapter.lora import LoRAAdapter
    if len(shape) != 2 or min(shape) <= 0 or not patches:
        return None
    plans = []
    for patch in patches:
        if type(patch) not in (tuple, list) or len(patch) != 5:
            return None
        strength, adapter, model_strength, offset, function = patch
        if (type(adapter) is not LoRAAdapter or model_strength != 1.0
                or offset is not None or function is not None
                or type(strength) not in (int, float) or not math.isfinite(strength)):
            return None
        if type(adapter.weights) not in (tuple, list) or len(adapter.weights) != 6:
            return None
        up, down, alpha, mid, dora, reshape = adapter.weights
        if (mid is not None or dora is not None or reshape is not None
                or type(up) not in (torch.Tensor, torch.nn.Parameter)
                or type(down) not in (torch.Tensor, torch.nn.Parameter)
                or up.dtype not in DTYPES or down.dtype not in DTYPES
                or up.ndim != 2 or down.ndim != 2 or down.shape[0] <= 0
                or up.shape != (shape[0], down.shape[0]) or down.shape[1] != shape[1]
                or alpha is not None and (type(alpha) not in (int, float) or not math.isfinite(alpha))):
            return None
        scale = strength * (alpha / down.shape[0] if alpha is not None else 1.0)
        if not math.isfinite(scale):
            return None
        plans.append((up, down, scale))
    return plans


def merge_tiles(weight, plans, device, dtype, rows, cast):
    return merge_rows(tuple(weight.shape), plans, device, weight.dtype, rows, cast,
                      lambda start, stop: cast(weight[start:stop], device, dtype, copy=True))


def merge_rows(shape, plans, device, output_dtype, rows, cast, read):
    out = torch.empty(shape, device=device, dtype=output_dtype)
    # Keep the small down factors only. Each base tile receives the same
    # sequential patches in the same compute and final dtype as the original.
    downs = [cast(down, device, torch.float32) for _, down, _ in plans]
    for start in range(0, shape[0], rows):
        stop = min(start + rows, shape[0])
        tile = read(start, stop)
        for (up, _, scale), down in zip(plans, downs):
            up_tile = cast(up[start:stop], device, torch.float32)
            delta = torch.mm(up_tile, down)
            if scale != 1.0:
                delta.mul_(scale)
            tile.add_(delta.to(dtype=tile.dtype))
            del up_tile, delta
        out[start:stop].copy_(tile)
        del tile
    return out


def try_tiled_merge(weight, patches, device, dtype):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (not single_gpu_flag("experimental_memory_optimizations") or dtype not in DTYPES
            or torch.is_grad_enabled() or torch.compiler.is_compiling()):
        return None
    device = torch.device(device) if device is not None else weight.device
    if (device.type not in ("cpu", "cuda") or device.type == "cuda" and
            (torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled("cuda"))):
        return None
    plans = plain_plans(weight, patches)
    if plans is None:
        return None
    from backend import memory_management as mm
    n, k = weight.shape
    size = weight.numel() * weight.element_size()
    if size < 32 * MIB:
        return None
    down_bytes = sum(down.numel() * 4 for _, down, _ in plans)
    rank = max(down.shape[0] for _, down, _ in plans)
    per_row = k * (dtype.itemsize + 8 + weight.element_size()) + 4 * rank
    rows = min(n - 1, 16 * MIB // max(1, per_row)) // 16 * 16
    if rows < 16 or (n + rows - 1) // rows > 256:
        return None
    bounded = size + down_bytes + rows * per_row
    native = weight.numel() * (dtype.itemsize + 8 + weight.element_size()) + down_bytes
    free = mm.get_free_memory(device)
    margin = 256 * MIB
    if bounded + margin > free or (device.type == "cuda" and free >= native + margin
                                  or device.type == "cpu" and not mm.host_pressure_level()):
        return None
    from backend.performance import record_region
    try:
        with record_region("forge::lora_merge_full_tiles"):
            return merge_tiles(weight, plans, device, dtype, rows, mm.cast_to_device)
    except torch.OutOfMemoryError:
        pass
    # No published tensor or partially mutated canonical weight.
    return None


def maybe_back_backup(weight, backup, *, independent):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (not independent or not single_gpu_flag("experimental_memory_optimizations")
            or type(weight) not in (torch.Tensor, torch.nn.Parameter)
            or type(backup) not in (torch.Tensor, torch.nn.Parameter)
            or backup.device.type != "cpu" or backup.requires_grad):
        return backup
    from backend import memory_management as mm
    if mm.host_pressure_level() < 2:
        return backup
    from backend.memory.transfer.file_backed_weights import map_tensor
    mapped = map_tensor(backup)
    return mapped if mapped is not None else backup


def merge_row_plan(n, k, element, rank, down_bytes, free, margin=512 * MIB):
    if min(n, k, element, rank) <= 0:
        return 0
    dense = n * k * element
    per_row = k * (element + 8 + 1) + 4 * rank + 4
    rows = min(n - 1, 16 * MIB // per_row) // 128 * 128
    if rows < 128 or (n + rows - 1) // rows > 128:
        return 0
    # Leave room for the full float output and tile-local code/scale copies.
    bounded = dense + down_bytes + rows * per_row
    ordinary = dense + down_bytes + n * per_row
    return rows if bounded + margin <= free < ordinary + margin else 0


def try_packed_merge(weight, patches, device, dtype, set_func, convert_func):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (not single_gpu_flag("experimental_memory_optimizations") or dtype not in DTYPES
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or device is None or torch.device(device).type != "cuda"):
        return None
    device = torch.device(device)
    if torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled("cuda"):
        return None
    from backend.operations_mixed_precision import is_native_mixed_linear
    layer = getattr(set_func, "__self__", None)
    cls = type(layer)
    if (not is_native_mixed_linear(layer) or layer.weight is not weight
            or getattr(convert_func, "__self__", None) is not layer
            or getattr(set_func, "__func__", None) is not cls.__dict__.get("_forge_native_set_weight")
            or getattr(convert_func, "__func__", None) is not cls.__dict__.get("_forge_native_convert_weight")
            or weight.requires_grad):
        return None
    from backend.quantization.layouts.kitchen_compat import native_abi_enabled
    from backend.quantization.layouts.quantized_storage import int8_storage
    from backend.quant_ops import TensorWiseINT8Layout
    if not native_abi_enabled():
        return None
    storage = int8_storage(weight)
    if storage is None or None in storage.versions:
        return None
    p = weight._params
    # ConvRot and resident reordered layouts have separate dequant kernels;
    # do not assume row splitting preserves their execution.
    if p.convrot or p.transposed or getattr(p, "tiled", False):
        return None
    q, scale = storage.parts
    n, k = q.shape
    if n * k < 32 * MIB or (scale.numel() != 1 and tuple(scale.shape) not in ((n,), (n, 1))):
        return None
    plans = additive_plans((n, k), patches)
    if plans is None:
        return None
    from backend import memory_management as mm
    down_bytes = sum(down.numel() * 4 for _, down, _ in plans)
    rank = max(down.shape[0] for _, down, _ in plans)
    rows = merge_row_plan(n, k, dtype.itemsize, rank, down_bytes, mm.get_free_memory(device))
    if not rows:
        return None
    from dataclasses import replace
    from backend.performance import record_region

    def read(start, stop):
        codes = q[start:stop].to(device=device, non_blocking=False)
        scales = (scale if scale.numel() == 1 else scale[start:stop]).to(device=device, non_blocking=False)
        params = replace(p, scale=scales, orig_dtype=dtype, orig_shape=(stop - start, k))
        return TensorWiseINT8Layout.dequantize(codes, params)

    try:
        with record_region("forge::packed_lora_merge_rows"):
            result = merge_rows((n, k), plans, device, dtype, rows, mm.cast_to_device, read)
        return result if storage.matches(weight) else None
    except torch.cuda.OutOfMemoryError:
        return None
