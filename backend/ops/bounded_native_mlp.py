"""Memory-pressure-only whole-chain token tiling for native linear MLPs.

Each participating weight is prepared once, not once per token tile. This
path is deliberately rejected if simultaneous offloaded weights cost more
than the activation memory saved. No parameter rebinding or requantization.
"""
from contextlib import ExitStack

import torch

MIB = 1024**2
_NATIVE_LINEAR = torch.nn.Linear.forward
_FEATURE = "bounded_native_mlp"


def tile_plan(tokens, result_width, temporary_width, element, offload, native_transfer, free, margin=512 * MIB):
    if min(tokens, result_width, temporary_width, element) <= 0:
        return 0
    result = tokens * result_width * element
    native = result + tokens * temporary_width * element + native_transfer
    available = free - margin - result - offload
    per_row = (temporary_width + result_width) * element
    rows = min(tokens - 1, min(32 * MIB, available) // per_row) // 128 * 128
    if rows < 128 or (tokens + rows - 1) // rows > 16 or tokens % rows and tokens % rows < 128:
        return 0
    bounded = result + offload + rows * per_row
    return rows if bounded + margin <= free < native + margin and native - bounded >= 16 * MIB else 0


def safe_input(x):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.model_specific.krea.krea_batch_policy import batch_guard_active, optional_failed
    return (single_gpu_flag("krea_comfy_memory") and not batch_guard_active() and not optional_failed(_FEATURE)
            and type(x) is torch.Tensor and x.is_cuda and x.is_contiguous() and x.ndim >= 2
            and x.numel() > 0 and x.shape[-1] > 0
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32) and not x.requires_grad
            and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and not torch.is_autocast_enabled(x.device.type) and not torch.cuda.is_current_stream_capturing())


def linear_plan(layer, x, *, allow_convrot=False):
    from backend.operations import ForgeOperations, weights_manual_cast, _NATIVE_WEIGHTS_MANUAL_CAST, _NATIVE_TORCH_LINEAR
    from backend.operations_mixed_precision import is_native_mixed_linear
    from backend.ops.lora import native_weight_only_int8, native_mixed_activation_lora, linear_activation_lora
    from backend.sampling.invariant_cache import cache_dependencies_safe
    from backend.quant_ops import QuantizedTensor, TensorWiseINT8Layout
    from backend.quantization.layouts.kitchen_compat import canonical_int8_params

    w, b = getattr(layer, "weight", None), getattr(layer, "bias", None)
    if (not isinstance(w, torch.Tensor) or not isinstance(layer, torch.nn.Module)
            or type(getattr(layer, "out_features", None)) is not int
            or type(getattr(layer, "in_features", None)) is not int
            or min(layer.out_features, layer.in_features) <= 0 or not cache_dependencies_safe(layer)
            or torch.nn.functional.linear is not _NATIVE_TORCH_LINEAR
            or weights_manual_cast is not _NATIVE_WEIGHTS_MANUAL_CAST
            or getattr(layer, "bias_function", None) or getattr(layer, "weight_scale", None) is not None
            or getattr(layer, "forge_force_cast_weights", False)
            or w.requires_grad or w.dtype != x.dtype or w.device.type not in ("cpu", "cuda")
            or w.is_cuda and w.device != x.device
            or tuple(w.shape) != (layer.out_features, layer.in_features)):
        return None
    native_dense = (type(layer) is torch.nn.Linear and getattr(layer.forward, "__func__", None) is _NATIVE_LINEAR
                    or type(layer) is ForgeOperations.Linear
                    and getattr(layer.forward, "__func__", None) is ForgeOperations.Linear._forge_native_forward)
    manual = bool(getattr(layer, "parameters_manual_cast", False))
    mixed = is_native_mixed_linear(layer)
    packed = mixed and native_weight_only_int8(layer)
    if native_dense:
        if (type(w) is not torch.nn.Parameter or not w.is_contiguous()
                or w.device != x.device and not manual):
            return None
        parts = (w,)
    elif packed:
        p = w._params
        if (type(w) is not QuantizedTensor or type(p) is not TensorWiseINT8Layout.Params
                or not canonical_int8_params(p) or p.convrot_groupsize != 256
                or p.convrot and not allow_convrot or x.dtype == torch.float32):
            return None
        q, scale = w._qdata, p.scale
        if (type(q) is not torch.Tensor or type(scale) is not torch.Tensor
                or q.dtype != torch.int8 or scale.dtype != torch.float32
                or q.device != w.device or scale.device != w.device
                or q.shape != w.shape or not q.is_contiguous() or not scale.is_contiguous()
                or scale.numel() not in (1, layer.out_features)):
            return None
        parts = (q, scale)
        manual = True
    else:
        return None
    if b is not None:
        if (type(b) is not torch.nn.Parameter or b.requires_grad or b.dtype != x.dtype
                or not b.is_contiguous() or b.shape != (layer.out_features,)
                or b.device != x.device and (b.device.type != "cpu" or not manual)):
            return None
        parts = (*parts, b)
    loras = None
    if getattr(layer, "weight_function", None):
        from backend.args import args
        if not args.activation_space_lora or not manual or type(layer) is torch.nn.Linear:
            return None
        loras = native_mixed_activation_lora(layer) if packed else linear_activation_lora(layer, allow_low_vram=True)
        if loras is None:
            return None
    transfer = sum(t.untyped_storage().nbytes() for t in parts if t.device != x.device)
    # Charge additive adapter casts conservatively even when the sampler
    # cache already contains an identical conversion.
    adapter = sum((up.numel() + down.numel()) * x.element_size() for up, down, _ in loras or ())
    rank = max((down.shape[0] for _, down, _ in loras or ()), default=0)
    return (layer, packed, manual, loras, transfer + adapter, rank)


def prepare(plan, x, count, rows, stack):
    from backend.operations import weights_manual_cast, main_stream_worker, _NATIVE_TORCH_LINEAR
    from backend.ops.lora import apply_activation_space_lora
    layer, packed, manual, loras, _, _ = plan
    if manual:
        weight, bias, signal = weights_manual_cast(layer, x=None, dtype=layer.weight.dtype,
            device=x.device, bias_dtype=x.dtype, skip_weight_functions=loras is not None)
        stack.enter_context(main_stream_worker(weight, bias, signal))
    else:
        weight, bias = layer.weight, layer.bias
    if not packed:
        if (type(weight) not in (torch.Tensor, torch.nn.Parameter)
                or weight.dtype != x.dtype or weight.device != x.device
                or (bias is not None and (bias.dtype != x.dtype or bias.device != x.device))):
            return None

        def project(value):
            result = _NATIVE_TORCH_LINEAR(value, weight, bias)
            return apply_activation_space_lora(result, value, loras, owned_output=True)
        return project
    from backend.quant_ops import QuantizedTensor, TensorWiseINT8Layout, ck
    from backend.quantization.packing.native_int8_rows import _cuda_backend, cutlass_eligible
    if (type(weight) is not QuantizedTensor or weight.device != x.device or weight.dtype != x.dtype
            or weight._layout_cls != "TensorWiseINT8Layout"):
        return None
    from backend.quantization.layouts.kitchen_compat import canonical_int8_params
    p = weight._params
    if type(p) is not TensorWiseINT8Layout.Params or not canonical_int8_params(p) or p.convrot_groupsize != 256:
        return None
    raw, scale = TensorWiseINT8Layout.get_plain_tensors(weight)
    n, k = layer.out_features, layer.in_features
    cuda = _cuda_backend()
    if (cuda is None or raw.shape != (n, k) or raw.device != x.device or scale.device != x.device
            or raw.dtype != torch.int8 or scale.dtype != torch.float32 or scale.numel() not in (1, n)
            or (bias is not None and (bias.dtype != x.dtype or bias.device != x.device))
            or raw.data_ptr() % 16 or scale.data_ptr() % 16
            or not raw.is_contiguous() or not scale.is_contiguous()):
        return None
    from comfy_kitchen import registry
    from comfy_kitchen.exceptions import NoCapableBackendError

    def arguments(value):
        return dict(x=value, weight=raw, weight_scale=scale, bias=bias, out_dtype=x.dtype,
                    convrot = p.convrot, convrot_groupsize=256, input_act=None,
                    input_act_weight = None, input_act_eps=0.0, residual=None, residual_scale=None)
    # Shape-only probes avoid allocating the full intermediate just to
    # establish that both original and tiled GEMMs choose the native backend.
    probe = x.reshape(-1, x.shape[-1])[:1, :1]
    try:
        if registry.get_capable_backend("int8_linear", arguments(probe.expand(*x.shape[:-1], k))) != "cuda":
            return None
        for m in {count, rows, count % rows or rows}:
            value = probe.expand(m, k)
            if (not cutlass_eligible(value, m, n, k, cuda)
                    or p.convrot and (k < 256 or k % 256 or k > cuda._CONVROT_FUSED_MAX_K
                                      or not cuda._convrot_fused_shared_memory_fits(value, k, 256))
                    or registry.get_capable_backend("int8_linear", arguments(value)) != "cuda"):
                return None
    except NoCapableBackendError:
        return None

    def project(value):
        result = ck.int8_linear(**arguments(value))
        return apply_activation_space_lora(result, value, loras, owned_output=True)
    return project


def run_chain(flat, rows, width, first, last, activation):
    output = flat.new_empty((flat.shape[0], width))
    for start in range(0, flat.shape[0], rows):
        stop = min(start + rows, flat.shape[0])
        parts = tuple(project(flat[start:stop]) for project in first)
        hidden = activation(*parts)
        del parts
        value = last(hidden)
        output[start:stop].copy_(value)
        del hidden, value
    return output


def _rows(x, plans, result_width, temporary_width):
    from backend import memory_management as mm
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    count = x.numel() // x.shape[-1]
    transfer = sum(p[4] for p in plans)
    native_transfer = max(p[4] for p in plans)
    temporary_width += max(p[5] for p in plans)
    native = count * (result_width + temporary_width) * x.element_size() + native_transfer
    if cuda_free_bytes(x.device) >= native + 512 * MIB:
        return 0
    return tile_plan(count, result_width, temporary_width, x.element_size(),
                     transfer, native_transfer, mm.get_free_memory(x.device))


def try_mlp(module, x, first, last, activation, temporary_width, *, allow_last_convrot=False, allow_packed_last=True):
    if not safe_input(x) or temporary_width <= 0:
        return None
    from backend.sampling.invariant_cache import cache_dependencies_safe
    if not cache_dependencies_safe(module):
        return None
    layers = (*first, last)
    plans = tuple(linear_plan(layer, x, allow_convrot=(layer is not last or allow_last_convrot)) for layer in layers)
    if any(plan is None for plan in plans):
        return None
    # The linear_input_act contract can select fused activation/FP16 math.
    # Do not replace it with a separate activation and plain projection.
    if not allow_packed_last and (plans[-1][1] or (x.dtype == torch.float16
            and getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False))):
        return None
    if any(layer.in_features != x.shape[-1] for layer in first):
        return None
    count = x.numel() // x.shape[-1]
    rows = _rows(x, plans, last.out_features, temporary_width)
    if not rows:
        return None
    from backend.model_specific.krea.krea_batch_policy import try_readonly_optional
    from backend.performance import record_region
    from backend import memory_management as mm

    def run():
        with ExitStack() as stack, record_region("forge::bounded_native_mlp"):
            projections = tuple(prepare(plan, x, count, rows, stack) for plan in plans)
            if any(project is None for project in projections):
                return None
            result = run_chain(x.reshape(count, -1), rows, last.out_features,
                               projections[:-1], projections[-1], activation)
            return result.reshape(*x.shape[:-1], last.out_features)
    return try_readonly_optional(run, feature=_FEATURE, cleanup=lambda: mm.soft_empty_cache(force=True))


def try_packed_modulated_projection(x, norm, scale, shift, linear, widths):
    """Split FLUX QKV/MLP ownership while preparing the packed matrix once."""
    if (not safe_input(x) or x.ndim != 3 or x.shape[0] != 1
            or type(widths) is not tuple or len(widths) != 2 or min(widths) <= 0
            or sum(widths) != getattr(linear, "out_features", None)
            or linear.in_features != x.shape[-1]):
        return None
    from backend.execution.workspace.tokenwise_workspace import resident_plain, run_chunks
    from backend.nn.flux import apply_norm_scale_shift
    if not resident_plain(norm, x):
        return None
    plan = linear_plan(linear, x, allow_convrot=True)
    if plan is None or not plan[1]:
        return None
    count = x.shape[1]
    # One output tile, normalized activations and quantization scratch.
    rows = _rows(x, (plan,), linear.out_features, 3 * x.shape[-1] + linear.out_features)
    if not rows:
        return None
    from backend.model_specific.krea.krea_batch_policy import try_readonly_optional
    from backend.performance import record_region
    from backend import memory_management as mm

    def run():
        with ExitStack() as stack, record_region("forge::packed_split_modulated_projection"):
            project = prepare(plan, x, count, rows, stack)
            if project is None:
                return None
            return run_chunks(x, linear.out_features, rows,
                lambda piece: project(apply_norm_scale_shift(norm, piece, scale, shift)),
                split_widths = widths)
    return try_readonly_optional(run, feature="packed_split_modulated_projection",
                                 cleanup = lambda: mm.soft_empty_cache(force=True))


def try_segmented_projection(layer, a, b):
    """Bound a concatenation without changing the weight's K dimension."""
    if (not safe_input(a) or type(b) is not torch.Tensor or b.device != a.device or b.dtype != a.dtype
            or not b.is_contiguous() or a.shape[:-1] != b.shape[:-1]
            or a.shape[-1] + b.shape[-1] != getattr(layer, "in_features", None)):
        return None
    plan = linear_plan(layer, a, allow_convrot=True)
    if plan is None:
        return None
    count = a.numel() // a.shape[-1]
    rows = _rows(a, (plan,), layer.out_features, 2 * layer.in_features)
    if not rows:
        return None
    from backend.model_specific.krea.krea_batch_policy import try_readonly_optional
    from backend.performance import record_region
    from backend import memory_management as mm

    def run():
        with ExitStack() as stack, record_region("forge::bounded_segmented_projection"):
            project = prepare(plan, a, count, rows, stack)
            if project is None:
                return None
            left, right = a.reshape(count, -1), b.reshape(count, -1)
            output = a.new_empty((count, layer.out_features))
            for start in range(0, count, rows):
                stop = min(start + rows, count)
                value = project(torch.cat((left[start:stop], right[start:stop]), dim=-1))
                output[start:stop].copy_(value)
                del value
            return output.reshape(*a.shape[:-1], layer.out_features)
    return try_readonly_optional(run, feature="bounded_segmented_projection",
                                 cleanup = lambda: mm.soft_empty_cache(force=True))
