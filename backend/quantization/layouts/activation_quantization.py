"""Short-lived, opt-in reuse of deterministic unscaled INT8 quantization."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from importlib.metadata import version

import torch

from backend.args import args
from backend.performance import record_region
from backend.performance.performance_profile import feature_value

_ACTIVE = ContextVar("forge_shared_activation_quantization", default=None)
_NATIVE_CACHE = object()
_DESTINATIONS = object()
_FP8_ALLOWED = object()
_FP8_LAYOUTS = ("TensorCoreFP8Layout", "TensorCoreFP8E4M3Layout", "TensorCoreFP8E5M2Layout")
MAX_SHARED_BYTES = 32 * 1024**2
_MIN_HEADROOM = 384 * 1024**2


def _storage_bytes(value):
    if type(value) is torch.Tensor:
        return value.untyped_storage().nbytes()
    if type(value) is tuple:
        sizes = [_storage_bytes(part) for part in value]
        return sum(sizes) if all(size is not None for size in sizes) else None
    if (type(value).__name__ == "QuantizedTensor"
            and getattr(value, "_layout_cls", None) in ("TensorWiseINT8Layout", *_FP8_LAYOUTS)):
        return _storage_bytes((value._qdata, value._params.scale))
    return None


_LORA_PLANS = object()
_LORA_REPEATED_DOWN = object()


def _retained_bytes(cache, *, include_native=True):
    values = [value for key, value in cache.items()
              if key not in (_NATIVE_CACHE, _DESTINATIONS, _FP8_ALLOWED, _LORA_PLANS, _LORA_REPEATED_DOWN)]
    if include_native:
        values.extend(cache.get(_NATIVE_CACHE, {}).values())
    sizes = [_storage_bytes(value) for value in values]
    return sum(sizes) if all(size is not None for size in sizes) else 1 << 62


def _destination_bytes(cache):
    destinations = cache.get(_DESTINATIONS)
    return 0 if destinations is None or destinations.buffer is None else destinations.buffer.untyped_storage().nbytes()


def retained_activation_bytes():
    from backend.model_specific.krea.krea_txt2img import retained_txt2img_scratch_bytes
    scratch = retained_txt2img_scratch_bytes()
    active = _ACTIVE.get()
    if active is None:
        return scratch
    return scratch + _retained_bytes(active[1]) + _destination_bytes(active[1])


def _activation_budget(source):
    from backend.model_specific.krea.krea_txt2img import retained_txt2img_scratch_bytes
    scratch = retained_txt2img_scratch_bytes()
    from backend.execution.workspace.batch_runtime import batch_guard_active, batch_workspace_ready
    from backend.execution.workspace.compute_capacity import device_compute_capacity
    if batch_guard_active():
        if not batch_workspace_ready(source.device):
            return 0
        from backend.memory.transfer.prefetch_runtime import request_workspace_cap, retained_transfer_bytes, remaining_workspace_budget
        from backend.sampling.invariant_cache import retained_invariant_bytes
        return min(device_compute_capacity(source.device, 64 * 1024**2),
                   remaining_workspace_budget(request_workspace_cap(), retained_transfer_bytes(),
                                                            retained_invariant_bytes(), scratch))
    if source.is_cuda and (feature_value(args, "remaining_experiments") or feature_value(args, "shared_activation_quantization")):
        from backend.memory.transfer.prefetch_runtime import request_workspace_cap, retained_transfer_bytes, remaining_workspace_budget
        from backend.sampling.invariant_cache import retained_invariant_bytes
        # Default native rows share the same live cap as transfer buffers.
        # Charge all retained invariants, including non-adaptive caches.
        return min(device_compute_capacity(source.device, MAX_SHARED_BYTES),
                   remaining_workspace_budget(request_workspace_cap(), retained_transfer_bytes(),
                                                                 retained_invariant_bytes(), scratch))
    return max(0, MAX_SHARED_BYTES - scratch)


def _can_retain(cache, source, size):
    return (size is not None and size > 0 and _retained_bytes(cache) + _destination_bytes(cache) + size <= _activation_budget(source)
            and (not source.is_cuda or torch.cuda.mem_get_info(source.device)[0] >= _MIN_HEADROOM + size))


def _retain(cache, source, key, value):
    if _can_retain(cache, source, _storage_bytes(value)):
        cache[key] = value
    return value


@contextmanager
def shared_activation_scope(source, modules=(), *, allow_lora=False):
    from backend.performance.performance_profile import single_component_execution
    enabled = (single_component_execution(args) and feature_value(args, "shared_activation_quantization")
               and type(source) is torch.Tensor and source.is_cuda
               and not torch.is_grad_enabled()
               and not torch.is_autocast_enabled(source.device.type)
               and not torch.compiler.is_compiling()
               and not torch.cuda.is_current_stream_capturing()
               and not torch.nn.modules.module._global_forward_hooks
               and not torch.nn.modules.module._global_forward_pre_hooks
               and not any(m.training or m._forward_hooks or m._forward_pre_hooks
                           or any(name in vars(m) for name in ("forward", "_forward", "_call_impl"))
                           or getattr(m, "bias_function", None)
                           for m in modules))
    from backend.execution.workspace.batch_runtime import batch_guard_active, batch_workspace_ready
    guarded = batch_guard_active()
    if enabled and guarded:
        from backend.operations_mixed_precision import is_native_mixed_linear
        from backend.ops.lora import native_weight_only_int8
        enabled = (allow_lora and batch_workspace_ready(source.device) and bool(modules)
                   and feature_value(args, "native_shared_int8_rows")
                   and all(is_native_mixed_linear(m) and native_weight_only_int8(m) for m in modules))
    patched = tuple(m for m in modules if getattr(m, "weight_function", None))
    plans = {}
    if enabled and patched:
        from modules.generation.conditioning.lora_schedule import blocks_parallel
        # Scheduled strengths are mutable without a patcher UUID change.
        # Ordinary activation-space LoRA reads the current factors/strength.
        if blocks_parallel():
            enabled = False
    if enabled and patched:
        from backend.operations_mixed_precision import is_native_mixed_linear
        from backend.ops.lora import mixed_int8_activation_lora
        if allow_lora and all(is_native_mixed_linear(m) for m in patched):
            plans = {m: mixed_int8_activation_lora(m) for m in patched}
            enabled = all(plan is not None for plan in plans.values())
        else:
            enabled = False
    # Native row reuse is narrower than the original eager experiment: every
    # projection must be the audited mixed-precision Linear implementation.
    cache = {}
    if enabled and plans:
        counts = {}
        for plan in plans.values():
            for _, down, scale in plan:
                if scale != 0:
                    counts[id(down)] = counts.get(id(down), 0) + 1
        cache[_LORA_PLANS] = plans
        cache[_LORA_REPEATED_DOWN] = {key for key, count in counts.items() if count > 1}
    if (enabled and feature_value(args, "native_shared_int8_rows") and modules
            and all(type(m).__module__ == "backend.operations_mixed_precision"
                    and type(m).__qualname__ == "mixed_precision_ops.<locals>.MixedPrecisionOps.Linear"
                    and "forward" not in vars(m) and "_forward" not in vars(m)
                    for m in modules)):
        cache[_NATIVE_CACHE] = {}
        # Adapter residuals own new outputs; do not retain packed output
        # destinations in addition to those outputs.
        if (not guarded and not patched and feature_value(args, "shared_qkv_output") and len(modules) >= 3
                and source.ndim >= 2 and source.shape[-1] and source.is_contiguous()):
            from backend.quantization.packing.projection_packing import ProjectionDestinations
            cache[_DESTINATIONS] = ProjectionDestinations(source, [(m, m.out_features) for m in modules],
                                                          budget = _activation_budget(source))
    if enabled and modules and feature_value(args, "remaining_experiments"):
        from backend.operations_mixed_precision import is_native_mixed_linear
        if all(is_native_mixed_linear(m) and getattr(m, "layout_type", None) in _FP8_LAYOUTS
               and getattr(m, "input_scale", None) is None
               and not getattr(m, "forge_force_cast_weights", False) for m in modules):
            cache[_FP8_ALLOWED] = True
    # Only retain a single activation within an explicitly read-only group.
    token = _ACTIVE.set((source, cache) if enabled else None)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def active_lora_plan(layer):
    active = _ACTIVE.get()
    plans = active[1].get(_LORA_PLANS, {}) if active is not None else {}
    if layer not in plans:
        return False, None
    from modules.generation.conditioning.lora_schedule import blocks_parallel
    return (False, None) if blocks_parallel() else (True, plans[layer])


def lora_down_is_shared(inputs, down):
    active = _ACTIVE.get()
    return active is not None and active[0] is inputs and id(down) in active[1].get(_LORA_REPEATED_DOWN, ())


def shared_lora_hidden(inputs, down, compute):
    """Only reuse an identical down factor on the same read-only group input."""
    active = _ACTIVE.get()
    if (active is None or active[0] is not inputs or id(down) not in active[1].get(_LORA_REPEATED_DOWN, ())
            or type(down) not in (torch.Tensor, torch.nn.Parameter)):
        return compute()
    try:
        version = down._version
    except RuntimeError:
        return compute()
    key = ("lora_hidden", down, version, tuple(down.shape), tuple(down.stride()),
           down.data_ptr(), down.dtype, down.device)
    cache = active[1]
    if key in cache:
        from backend.performance import record_region
        with record_region("forge::lora_shared_down_hit"):
            return cache[key]
    value = compute()
    # Cache only genuinely repeated factors, with the same shared workspace
    # accounting as quantized activation rows; never across a denoising step.
    return _retain(cache, inputs, key, value)


def _source_version(source):
    try:
        return source._version
    except RuntimeError:
        return None


def quantize_shared_activation(source, reshaped, layout, scale, quantize):
    active = _ACTIVE.get()
    if active is None or active[0] is not source or scale is not None:
        return quantize(reshaped, layout, scale=scale)
    if layout != "TensorWiseINT8Layout":
        if layout not in _FP8_LAYOUTS or not active[1].get(_FP8_ALLOWED):
            return quantize(reshaped, layout, scale=scale)
        # Forge registers deterministic scale=1, non-stochastic FP8
        # quantizers. Reject a replaced registry or dependency version.
        from backend.quant_ops import (QuantizedTensor, get_layout_class,
                                        TensorCoreFP8E4M3Layout, TensorCoreFP8E5M2Layout)
        from importlib.metadata import PackageNotFoundError
        try:
            expected = TensorCoreFP8E5M2Layout if layout.endswith("E5M2Layout") else TensorCoreFP8E4M3Layout
            if (version("comfy-kitchen") != "0.2.40" or get_layout_class(layout) is not expected
                    or getattr(quantize, "__self__", None) is not QuantizedTensor):
                return quantize(reshaped, layout, scale=scale)
        except (PackageNotFoundError, KeyError):
            return quantize(reshaped, layout, scale=scale)
    stream = torch.cuda.current_stream(source.device).cuda_stream if source.is_cuda else None
    key = (layout, stream, source.data_ptr(), source.dtype, source.device,
           tuple(reshaped.shape), tuple(reshaped.stride()), _source_version(source))
    if key in active[1]:
        with record_region("forge::shared_activation_quantization_hit"):
            return active[1][key]
    value = quantize(reshaped, layout, scale=scale)
    return _retain(active[1], source, key, value)


@lru_cache(maxsize=1)
def _eager_int8_backend():
    # Audited: int8_linear, quantize_int8_rowwise, _int8_matmul_accumulate
    # and _int8_mm_n_alignment retain the audited bodies in .40, .43-.45.
    # Native shared rows also pass through this discovery gate.
    from backend.quantization.layouts.kitchen_compat import native_abi_enabled
    if not native_abi_enabled():
        return None
    try:
        from comfy_kitchen.backends.eager import quantization
        if not all(callable(getattr(quantization, name, None))
                   for name in ("quantize_int8_rowwise", "_int8_matmul_accumulate")):
            return None
        return quantization
    except ImportError:
        return None


def _eager_linear_from_shared_rows(source, weight, weight_scale, bias, cache, quantize, matmul, *, stream_key=None):
    """Reuse the row quantization, retaining the pinned eager INT8 epilogue.

    Matches comfy-kitchen 0.2.40 eager int8_linear (Apache-2.0).
    The native/triton implementations are deliberately not replaced.
    """
    flat = source.reshape(-1, source.shape[-1])
    key = ("eager_int8_rows", stream_key, _source_version(source), source.data_ptr(), source.dtype,
           source.device, tuple(source.shape), tuple(source.stride()))
    rows = cache.get(key)
    if rows is None:
        estimated = flat.numel() + flat.shape[0] * 4
        if not _can_retain(cache, source, estimated):
            return None  # Ordinary INT8 dispatch remains authoritative under pressure.
        rows = quantize(flat)
        _retain(cache, source, key, rows)
    else:
        with record_region("forge::shared_int8_rowwise_hit"):
            pass
    q, row_scale = rows
    from backend.performance.remaining_performance import bounded_int8_row_chunks, eager_int8_epilogue
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (single_gpu_flag("remaining_experiments") and source.is_cuda
            and not torch.cuda.is_current_stream_capturing()):
        from backend.kernels.fusion.fused_pointwise import _run
        from backend.quantization.packing.packed_linear_kernels import try_int8_gemm
        # Operate on the existing native [N,K] storage and write the final
        # floating output directly. Ordinary eager GEMM remains the fallback.
        scales = weight_scale.to(device=source.device, dtype=torch.float32).reshape(-1)
        cast_bias = None if bias is None else bias.to(device=source.device, dtype=source.dtype)
        with record_region("forge::shared_int8_packed_gemm"):
            fused = try_int8_gemm(source, q, weight, row_scale, scales, cast_bias)
        if fused is not None:
            return fused
        m, n = q.shape[0], weight.shape[0]
        from backend.execution.workspace.compute_capacity import device_compute_capacity
        from backend.memory.pressure.physical_vram import cuda_free_bytes
        baseline = device_compute_capacity(source.device, 32 * 1024**2)
        free = cuda_free_bytes(source.device)
        # Charge the transpose and full FP output before choosing accumulator
        # tiles. Keep the original full GEMM when its workspace fits.
        spare = max(0, free - 512 * 1024**2 - weight.numel()*weight.element_size()
                    - m*n*source.element_size())
        chunk_budget = min(baseline, spare // 3)
        chunks = (bounded_int8_row_chunks(m, n, max_bytes=chunk_budget)
                  if free < 512 * 1024**2 + weight.numel()*weight.element_size()
                     + m*n*(8+source.element_size()) else None)
        transposed = weight.T.contiguous()
        scales = weight_scale.to(device=source.device, dtype=torch.float32).reshape(1, -1)
        if chunks is not None:
            output = torch.empty((m, n), device=source.device, dtype=source.dtype)
            for start, end in chunks:
                acc = matmul(q[start:end], transposed)
                output[start:end].copy_(_run(eager_int8_epilogue, acc, row_scale[start:end], scales, bias, source.dtype))
                del acc
        else:
            acc = matmul(q, transposed)
            # Keep the baseline's bounded conversion for a shape whose GEMM
            # cannot be partitioned with the required row alignment.
            conversion_budget = min(baseline, max(0, cuda_free_bytes(source.device)
                                    - 384 * 1024**2 - m*n*source.element_size()) // 3)
            if m * n * 4 > max(n*4, conversion_budget):
                output = torch.empty((m, n), device=source.device, dtype=source.dtype)
                conversion_rows = max(1, conversion_budget // (n * 4))
                for start in range(0, m, conversion_rows):
                    end = min(m, start + conversion_rows)
                    output[start:end].copy_(_run(eager_int8_epilogue, acc[start:end], row_scale[start:end], scales, bias, source.dtype))
            else:
                output = _run(eager_int8_epilogue, acc, row_scale, scales, bias, source.dtype)
        return output.reshape(*source.shape[:-1], n)
    acc = matmul(q, weight.T.contiguous())
    m, n = acc.shape
    chunk_size = max(1, min(m, 256 * 1024 * 1024 // (n * 4)))
    scales = weight_scale.to(device=source.device, dtype=torch.float32).reshape(1, -1)
    parts = []
    for i in range(0, m, chunk_size):
        end = min(i + chunk_size, m)
        chunk = acc[i:end].float()
        combined = row_scale[i:end].to(device=chunk.device, dtype=torch.float32) * scales
        parts.append((chunk * combined).to(source.dtype))
    output = torch.cat(parts, dim=0)
    if bias is not None:
        output = output + bias.to(device=output.device, dtype=output.dtype).reshape(1, -1)
    return output.reshape(*source.shape[:-1], weight.shape[0])


def streamed_native_rows(source, convrot, cuda, stream, *, reserved=0):
    """Reuse exactly the native CUTLASS producer within the existing group.

    The caller has already admitted the original geometry and every streamed
    tile. No new cache scope, persistent activation, or backend substitution.
    """
    active = _ACTIVE.get()
    cache = active[1].get(_NATIVE_CACHE) if active is not None else None
    if active is not None and active[0] is source and cache is not None:
        from backend.quantization.packing.native_int8_rows import _native_rows, shared_rows
        from backend.memory.transfer.prefetch_runtime import request_workspace_cap, retained_transfer_bytes, remaining_workspace_budget
        from backend.sampling.invariant_cache import retained_invariant_bytes
        budget = min(_activation_budget(source), remaining_workspace_budget(
            request_workspace_cap(), retained_transfer_bytes(), retained_invariant_bytes(), reserved))
        budget = max(0, budget - _retained_bytes(active[1], include_native=False)
                     - _destination_bytes(active[1]))
        value = shared_rows(source, convrot, stream, cache,
                            lambda flat, rotated: _native_rows(cuda, flat, rotated, stream), budget=budget)
        if value is not None:
            return value
    from backend.quantization.packing.native_int8_rows import _native_rows
    return _native_rows(cuda, source.reshape(-1, source.shape[-1]), convrot, stream)


def clear_streamed_native_rows(source):
    active = _ACTIVE.get()
    if active is not None and active[0] is source:
        active[1].get(_NATIVE_CACHE, {}).clear()


def try_shared_int8_linear(source, weight, weight_scale, bias, *, convrot=False, transposed=False, module=None):
    """Reuse rows only when the ordinary linear selects an audited backend."""
    active = _ACTIVE.get()
    native_cache = active[1].get(_NATIVE_CACHE) if active is not None else None
    if (active is None or active[0] is not source or not source.is_cuda
            or (convrot and native_cache is None) or transposed or source.ndim < 2 or not source.is_contiguous()
            or source.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or weight.dtype != torch.int8 or weight.ndim != 2 or not weight.is_contiguous()
            or weight.device != source.device or weight_scale.device != source.device
            or source.shape[-1] != weight.shape[-1] or not source.numel() or not weight.numel()
            or weight_scale.numel() not in (1, weight.shape[0])
            or (bias is not None and (bias.ndim != 1 or bias.numel() != weight.shape[0]))):
        return None
    eager = _eager_int8_backend()
    if eager is None:
        return None
    from comfy_kitchen import registry
    from comfy_kitchen.exceptions import NoCapableBackendError

    kwargs = dict(x=source, weight=weight, weight_scale=weight_scale, bias=bias,
                  out_dtype = source.dtype, convrot=convrot, convrot_groupsize=256,
                  input_act = None, input_act_weight=None, input_act_eps=0.0,
                  residual = None, residual_scale=None)
    try:
        selected = registry.get_capable_backend("int8_linear", kwargs)
        if selected != "eager" and (selected != "cuda" or native_cache is None):
            return None
        kwargs["x"] = source.reshape(-1, source.shape[-1])
        if registry.get_capable_backend("int8_linear", kwargs) != selected:
            return None
    except NoCapableBackendError:
        return None
    from backend.execution.workspace.batch_runtime import batch_guard_active, batch_optional_allowance, try_batch_optional
    guarded = batch_guard_active()
    if guarded and selected != "cuda":
        return None
    if selected == "cuda" and native_cache is not None:
        from backend.quantization.packing.native_int8_rows import _cuda_backend, try_native_cutlass
        cuda = _cuda_backend()
        if (cuda is None or weight_scale.dtype != torch.float32
                or not weight_scale.is_contiguous() or weight_scale.data_ptr() % 16):
            return None
        with record_region("forge::shared_int8_cuda_linear"):
            destinations = active[1].get(_DESTINATIONS)
            def destination():
                if destinations.buffer is None and not _can_retain(active[1], source, destinations.total * source.element_size()):
                    return None
                return destinations.take(module)
            budget = max(0, _activation_budget(source) - _retained_bytes(active[1], include_native=False)
                         - _destination_bytes(active[1]))
            if guarded:
                rows = source.numel() // source.shape[-1]
                # A new row buffer plus the native output must fit even
                # when the allocator's reusable cache is fragmented.
                row_bytes = source.numel() + 4 * rows
                needed = row_bytes + rows * weight.shape[0] * source.element_size() + weight.shape[0] * 8
                if row_bytes > budget or batch_optional_allowance(source.device, needed) < needed:
                    native_cache.clear()
                    return None
            output = try_batch_optional(
                lambda: try_native_cutlass(source, weight, weight_scale, bias, convrot, native_cache, cuda,
                                           destination_factory = None if destinations is None else destination, budget=budget),
                cleanup = native_cache.clear)
            if output is not None and feature_value(args, "reuse_prefetch_buffers"):
                from backend.memory.transfer.weight_prefetch import mark_native_int8_prefetch_consumed
                mark_native_int8_prefetch_consumed(module, weight, weight_scale, torch.cuda.current_stream(source.device))
            return output
    if selected != "eager" or convrot:
        return None
    with record_region("forge::shared_int8_eager_linear"):
        return _eager_linear_from_shared_rows(source, weight, weight_scale, bias, active[1],
                                              eager.quantize_int8_rowwise, eager.mm_int8,
                                              stream_key = torch.cuda.current_stream(source.device).cuda_stream)
