"""Bound native INT8 dequantization and additive LoRA merge.

The original setter still quantizes the complete merged matrix with the
original seed, scale reduction, device and layout. Never quantize tiles
independently. The full merged float matrix is deliberately retained.
"""
import torch

from backend.tiled_weight_merge import MIB, DTYPES, additive_plans, merge_rows


def merge_row_plan(n,k,element,rank,down_bytes,free,margin=512*MIB):
    if min(n,k,element,rank) <= 0:
        return 0
    dense = n*k*element
    per_row = k*(element+8+1)+4*rank+4
    rows = min(n-1,16*MIB//per_row)//128*128
    if rows < 128 or (n+rows-1)//rows > 128:
        return 0
    # Leave room for the full float output and tile-local code/scale copies.
    bounded = dense+down_bytes+rows*per_row
    ordinary = dense+down_bytes+n*per_row
    return rows if bounded+margin <= free < ordinary+margin else 0


def try_packed_merge(weight,patches,device,dtype,set_func,convert_func):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (not single_gpu_flag("krea_comfy_memory") or dtype not in DTYPES
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or device is None or torch.device(device).type != "cuda"):
        return None
    device = torch.device(device)
    if torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled("cuda"):
        return None
    from backend.operations_mixed_precision import is_native_mixed_linear
    layer = getattr(set_func,"__self__",None)
    cls = type(layer)
    if (not is_native_mixed_linear(layer) or layer.weight is not weight
            or getattr(convert_func,"__self__",None) is not layer
            or getattr(set_func,"__func__",None) is not cls.__dict__.get("_forge_native_set_weight")
            or getattr(convert_func,"__func__",None) is not cls.__dict__.get("_forge_native_convert_weight")
            or weight.requires_grad):
        return None
    from backend.kitchen_compat import native_abi_enabled
    from backend.quantized_storage import int8_storage
    from backend.quant_ops import TensorWiseINT8Layout
    if not native_abi_enabled():
        return None
    storage = int8_storage(weight)
    if storage is None or None in storage.versions:
        return None
    p = weight._params
    # ConvRot and resident reordered layouts have separate dequant kernels;
    # do not assume row splitting preserves their execution.
    if p.convrot or p.transposed or getattr(p,"tiled",False):
        return None
    q,scale = storage.parts
    n,k = q.shape
    if n*k < 32*MIB or (scale.numel()!=1 and tuple(scale.shape) not in ((n,), (n,1))):
        return None
    plans = additive_plans((n,k),patches)
    if plans is None:
        return None
    from backend import memory_management as mm
    down_bytes = sum(down.numel()*4 for _,down,_ in plans)
    rank = max(down.shape[0] for _,down,_ in plans)
    rows = merge_row_plan(n,k,dtype.itemsize,rank,down_bytes,mm.get_free_memory(device))
    if not rows:
        return None
    from dataclasses import replace
    from backend.performance import record_region

    def read(start,stop):
        codes = q[start:stop].to(device=device,non_blocking=False)
        scales = (scale if scale.numel()==1 else scale[start:stop]).to(device=device,non_blocking=False)
        params = replace(p,scale=scales,orig_dtype=dtype,orig_shape=(stop-start,k))
        return TensorWiseINT8Layout.dequantize(codes,params)

    try:
        with record_region("forge::packed_lora_merge_rows"):
            result = merge_rows((n,k),plans,device,dtype,rows,mm.cast_to_device,read)
        return result if storage.matches(weight) else None
    except torch.cuda.OutOfMemoryError:
        return None
