"""Gather canonical W4A8/W6A8 rows directly into a transient combined weight.

Do not change parameter identities, checkpoint bytes or permanent residency.
Only native, unpatched, pinned CPU sources on the same compute contract qualify.
"""
from math import prod

MIB = 1024**2


def group_geometry(rows, widths, k, bits, size, allowance):
    return (rows >= 3 and len(widths) >= 2
            and k > 0 and k % 256 == 0 and bits in (4, 6)
            and all(n > 0 and n % 16 == 0 for n in widths)
            and 0 < size <= allowance)


def try_grouped_projections(x, layers, *, equal_width=False, contiguous_outputs=False):
    import torch
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.execution.workspace.batch_runtime import batch_guard_active
    from backend.quantization.layouts.kitchen_compat import native_abi_enabled, installed_release
    if (not single_gpu_flag("experimental_memory_optimizations") or batch_guard_active()
            or not native_abi_enabled() or installed_release() not in ("0.2.43", "0.2.44")
            or type(x) is not torch.Tensor or not x.is_cuda or x.ndim < 2
            or not x.shape[-1] or x.dtype not in (torch.float16, torch.bfloat16)
            or not x.is_contiguous() or x.requires_grad or torch.is_grad_enabled()
            or torch.compiler.is_compiling() or torch.is_autocast_enabled(x.device.type)
            or torch.cuda.is_current_stream_capturing() or torch.version.hip is not None
            or torch.cuda.get_device_capability(x.device) < (8, 0)
            or len(layers) < 2 or len({id(layer) for layer in layers}) != len(layers)):
        return None
    rows, k = x.numel() // x.shape[-1], x.shape[-1]
    if rows < 3 or k % 256:
        return None
    from backend.memory.transfer.prefetch_runtime import current_prefetch_session, request_workspace_cap, retained_transfer_bytes, remaining_workspace_budget
    from backend.memory.transfer.weight_prefetch import has_prefetched_weights, prefetch_active
    # The gather uses a completion wait for registered CPU source owners.
    # Do not insert that wait into an existing copy/compute pipeline.
    if current_prefetch_session() is None or prefetch_active() or has_prefetched_weights(layers):
        return None
    from backend.memory.residency.native_resident_storage import native_linear_leaf
    from backend.sampling.invariant_cache import cache_dependencies_safe, retained_invariant_bytes
    from backend.quantization.layouts.activation_quantization import retained_activation_bytes
    from backend.operations import _NATIVE_TORCH_LINEAR, _NATIVE_WEIGHTS_MANUAL_CAST, weights_manual_cast
    if (torch.nn.functional.linear is not _NATIVE_TORCH_LINEAR
            or weights_manual_cast is not _NATIVE_WEIGHTS_MANUAL_CAST
            or not cache_dependencies_safe(*layers)):
        return None
    from backend.quantization.layouts.quantized_storage import PackedStorage, packed_storage
    from backend.quant_ops import QUANT_ALGOS, ck
    if (not ck.registry.is_available("cuda")
            or getattr(ck.registry._thread_local, "backend_override", None) is not None):
        return None
    sources, widths = [], []
    bits = None
    for layer in layers:
        if (not native_linear_leaf(layer, generalized=True) or layer._full_precision_mm
                or getattr(layer, "input_scale", None) is not None
                or QUANT_ALGOS.get(getattr(layer, "quant_format", None), {}).get("quantize_input", True)):
            return None
        w = layer.weight
        if getattr(w, "_layout_cls", None) != "AsymW4A8Int8Layout":
            return None
        storage = packed_storage(w)
        if type(storage) is not PackedStorage or storage.orig_dtype != x.dtype:
            return None
        p, q = w._params, w._qdata
        n, width = p.orig_shape
        if (n <= 0 or n % 16 or width != k or n != layer.out_features
                or p.group_size != 16 or p.convrot_groupsize != 256
                or p.correction is not None or p.scale.dtype != torch.float8_e4m3fn
                or any(not t.is_pinned() for t in storage.parts)):
            return None
        b = q.shape[1] * 8 // k
        if (b not in (4, 6) or q.shape[1] * 8 != b * k
                or (None if p.codebook is None else p.codebook.numel()) != (16 if b == 4 else None)
                or storage.field_names != (("scale", "s_channel", "codebook") if b == 4 else ("scale", "s_channel"))):
            return None
        if sources:
            first = sources[0]
            if (b != bits or any(t.dtype != a.dtype for t, a in zip(storage.parts, first.parts))
                    or b == 4 and not torch.equal(storage.parts[3], first.parts[3])):
                return None
        bits = b
        sources.append(storage)
        widths.append(n)
    if equal_width and len(set(widths)) != 1:
        return None
    first, n = sources[0], sum(widths)
    shapes = tuple((n, *t.shape[1:]) for t in first.parts[:3])
    if bits == 4:
        shapes += (first.parts[3].shape,)
    from backend.memory.transfer.transfer_arena import arena_offsets
    sizes = tuple(prod(shape) * t.element_size() for shape, t in zip(shapes, first.parts))
    offsets, size = arena_offsets(sizes)
    allowance = remaining_workspace_budget(request_workspace_cap(), retained_transfer_bytes(),
                                           retained_activation_bytes(), retained_invariant_bytes())
    from backend.execution.workspace.compute_capacity import device_compute_capacity
    if not group_geometry(rows, widths, k, bits, size,
                          min(allowance, device_compute_capacity(x.device, 64 * MIB))):
        return None
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    # Native grouped GEMM may unpack weights, so charge more than compact bytes.
    need = size + 2 * n * k + rows * n * x.element_size() * (2 if contiguous_outputs else 1)
    if cuda_free_bytes(x.device) < 512 * MIB + need:
        return None
    from comfy_kitchen.exceptions import NoCapableBackendError
    from comfy_kitchen.tensor.w4a8_int8 import w4a8_int8_linear
    try:
        arena = torch.empty(size, dtype=torch.uint8, device=x.device)
        views = tuple(arena[start:start + length].view(part.dtype).view(shape)
                      for start, length, part, shape in zip(offsets, sizes, first.parts, shapes))
        offset = 0
        try:
            for width, storage in zip(widths, sources):
                for dst, src in zip(views[:3], storage.transfer_parts[:3]):
                    dst[offset:offset + width].copy_(src, non_blocking=True)
                offset += width
            if bits == 4:
                views[3].copy_(first.transfer_parts[3], non_blocking=True)
        finally:
            # The CPU source owners must remain valid through submitted H2D.
            torch.cuda.current_stream(x.device).synchronize()
        if any(not storage.matches(storage.source) for storage in sources):
            return None
        kwargs = dict(x=x, qdata=views[0], s_rel=views[1], s_channel=views[2],
                      codebook = views[3] if bits == 4 else None, correction=None, bias=None,
                      group_size = 16, convrot_groupsize=256, out_dtype=x.dtype,
                      input_act = None, input_act_weight=None, input_act_eps=0.0,
                      residual = None, residual_scale=None)
        # Preserve the backend selected for every individual projection as
        # well as the combined shape. No silent eager/dequantized fallback.
        offset = 0
        for width in widths:
            individual = dict(kwargs, qdata=views[0][offset:offset + width],
                              s_rel = views[1][offset:offset + width],
                              s_channel = views[2][offset:offset + width])
            if ck.registry.get_capable_backend("w4a8_int8_linear", individual) != "cuda":
                return None
            offset += width
        if ck.registry.get_capable_backend("w4a8_int8_linear", kwargs) != "cuda":
            return None
        from backend.performance import record_region
        with record_region("forge::grouped_combined"):
            output = w4a8_int8_linear(**kwargs)
        parts = output.split(widths, dim=-1)
        return tuple(part.contiguous() for part in parts) if contiguous_outputs else parts
    except NoCapableBackendError:
        return None
    except torch.cuda.OutOfMemoryError as error:
        from backend.memory.recovery.memory_errors import is_device_allocation_oom
        if not is_device_allocation_oom(error, x.device):
            raise
        return None
