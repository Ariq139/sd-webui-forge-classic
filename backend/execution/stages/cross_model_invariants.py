"""Narrow native condition-cache contracts for additional transformer models.

Condition identity and model revision are provided by the existing sampler.
No hashing of device tensors, approximation or cross-request retention.
"""
from contextlib import contextmanager
from contextvars import ContextVar

import torch

_WAN_CONTEXT = ContextVar("forge_wan_text_context", default=None)


def native_text_cache(model, latent, context, options, extra):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.sampling.invariant_cache import invariants_enabled, cache_dependencies_safe
    if (not single_gpu_flag("remaining_experiments")
            or type(latent) is not torch.Tensor or not latent.is_cuda
            or type(context) is not torch.Tensor or context.ndim != 3
            or context.shape[0] != latent.shape[0] or not context.shape[1]
            or context.device != latent.device
            or latent.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or context.dtype != latent.dtype
            or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()
            or getattr(model, "_multi_gpu_shard_devices", None)
            or set(extra) - {"control"} or extra.get("control") is not None
            or not invariants_enabled(model, context, options)):
        return False
    # Online or custom transforms and observable hooks retain the original
    # module calls. The sampler already excludes object patches/callbacks.
    return (cache_dependencies_safe(model)
            and not any(getattr(m, "weight_function", None) or getattr(m, "bias_function", None)
                        or getattr(m, "forge_force_cast_weights", False) for m in model.modules()))


@contextmanager
def wan_context_scope(context, options, vision_stamp=None):
    token = _WAN_CONTEXT.set((context, options, vision_stamp))
    try:
        yield
    finally:
        _WAN_CONTEXT.reset(token)


def wan_context_options(context):
    state = _WAN_CONTEXT.get()
    return state[1] if state is not None and state[0] is context else None


def wan_vision_options(context):
    state = _WAN_CONTEXT.get()
    return (state[1], state[2]) if state is not None and state[0] is context and state[2] is not None else (None, None)


def inactive_native_context(model, x):
    """Admit PiD only when its original window handler will not split x."""
    from backend.args import dynamic_args
    from backend.single_gpu_fastpaths import single_gpu_flag
    handler = dynamic_args.context_handler
    if handler is None:
        return True
    if (not single_gpu_flag("experimental_memory_optimizations") or type(x) is not torch.Tensor
            or x.ndim != 4 or type(model).__module__ != "backend.nn.pixeldit.pid"):
        return False
    from backend.nn.pixeldit.pid import PidNet
    from backend.misc.context_windows import IndexListContextHandler, _NATIVE_SHOULD_USE_CONTEXT
    return (type(model) is PidNet and type(handler) is IndexListContextHandler
            and getattr(handler.should_use_context, "__func__", None) is _NATIVE_SHOULD_USE_CONTEXT
            and type(handler.dim) is int and 0 <= handler.dim < x.ndim
            and type(handler.context_length) is int and handler.context_length > 0
            and x.shape[handler.dim] <= handler.context_length)
