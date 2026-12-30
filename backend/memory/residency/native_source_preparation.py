"""Make audited offloaded weights versioned before pin registration.

Never invent a version for an inference tensor. Preserve exact bytes and
parameter semantics; decline aliases, callbacks, opaque formats and pressure.
"""
import torch
from backend.memory.transfer.storage_identity import root_storage_counts, storage_keys


def _candidate(module, parameter, role):
    if (getattr(module, role, None) is not parameter
            or getattr(parameter, "device", None) != torch.device("cpu")
            or parameter.grad is not None):
        return None
    if type(parameter) is torch.nn.Parameter:
        if (not parameter.is_inference() or vars(parameter)
                or parameter.layout != torch.strided or not parameter.is_contiguous()
                or parameter.storage_offset() or parameter.is_neg() or parameter.is_conj()
                or parameter.numel() * parameter.element_size() != parameter.untyped_storage().nbytes()):
            return None
        return (parameter,), None
    if role != "weight" or type(parameter).__name__ != "QuantizedTensor":
        return None
    from backend.quantization.layouts.quantized_storage import packed_storage
    storage = packed_storage(parameter, require_versions=False)
    if storage is None or None not in storage.versions:
        return None
    # Unknown wrapper-owned attributes can carry external format semantics.
    if set(vars(parameter)) - {"_qdata", "_params", "_layout_cls", "_is_param"}:
        return None
    return storage.parts, storage


def _headroom():
    import psutil
    from backend import memory_management as mm
    from backend.memory.pressure.memory_pressure import windows_commit_headroom
    try:
        if mm.host_pressure_level(force=True):
            return 0
        memory = psutil.virtual_memory()
        commit = windows_commit_headroom()
        available = min(memory.available, commit) if commit is not None else memory.available
        return max(0, available - max(2 * 1024**3, memory.total // 20))
    except (OSError, RuntimeError, ValueError) as error:
        from backend.memory.recovery.memory_errors import fatal_cuda_error
        if fatal_cuda_error(error):
            raise
        # Optional preparation must decline when host headroom is unknown.
        return 0


def prepare_versioned_sources(patcher, offloaded):
    from backend import memory_management as mm
    from backend.operations import native_aimdo_consumer
    from backend.memory.recovery.cuda_oom_recovery import plain_placement
    from backend.sampling.invariant_cache import cache_dependencies_safe
    from backend.memory.recovery.memory_errors import memory_error_kind
    from modules.generation.conditioning.lora_schedule import blocks_parallel
    if (not plain_placement(patcher) or blocks_parallel()
            or not cache_dependencies_safe(patcher.model)):
        return 0
    counts = None
    converted = 0
    for _, name, module, params in offloaded:
        if (not native_aimdo_consumer(module) or module.weight_function or module.bias_function
                or getattr(module, "weight_scale", None) is not None
                or not module.parameters_manual_cast):
            continue
        for role in ("weight", "bias"):
            parameter = params.get(role)
            if parameter is None or (f"{name}.{role}" if name else role) in patcher.pinned:
                continue
            candidate = _candidate(module, parameter, role)
            if candidate is None:
                continue
            parts, storage = candidate
            if counts is None:
                counts = root_storage_counts(patcher.model)
                if counts is None:
                    return converted
            keys = storage_keys(parameter)
            if not keys or any(counts[key] != 1 for key in keys):
                continue
            size = sum(part.numel() * part.element_size() for part in parts if part.is_inference())
            try:
                if size > _headroom():
                    return converted
                with torch.inference_mode(False), torch.no_grad():
                    values = tuple(part.detach().clone() if part.is_inference() else part for part in parts)
                    value = values[0] if storage is None else storage.rebuild(values)
                    replacement = torch.nn.Parameter(value, requires_grad=parameter.requires_grad)
                if replacement.is_inference():
                    continue
                if storage is not None:
                    from backend.quantization.layouts.quantized_storage import packed_storage
                    validated = packed_storage(replacement)
                    if validated is None or None in validated.versions:
                        continue
            except (MemoryError, RuntimeError) as error:
                if memory_error_kind(error) != "host":
                    raise
                # An optional CPU conversion must never break ordinary loading.
                return converted
            module._parameters[role] = replacement
            params[role] = replacement  # release the old placement-list owner
            converted += size
    if converted:
        mm.logger.info("Native versioned CPU sources: %.0f MiB prepared", converted / 1024**2)
    return converted
