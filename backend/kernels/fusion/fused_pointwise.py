"""Optional compilation of pure tensor expressions, never weight loading."""
import logging
from functools import lru_cache

import torch
import torch.nn.functional as F

from backend.args import args
from backend.performance.performance_profile import feature_value
from backend.performance.preparation_timing import phase

logger = logging.getLogger(__name__)
_FAILED = set()


@lru_cache(maxsize=8)
def _compile(fn):
    return torch.compile(fn, fullgraph=True, dynamic=True)


def fusion_enabled(x):
    return (feature_value(args, "fused_denoiser_pointwise")
            and x.device.type == "cuda" and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch.is_autocast_enabled(x.device.type)
            and not any(getattr(args, key, None) is not None
                        for key in ("multi_gpu_anima", "parallel_cfg", "parallel_batch")))


def can_fuse_silu(module, x):
    from backend.single_gpu_fastpaths import single_gpu_flag
    admitted = fusion_enabled(x) or (single_gpu_flag("memory_safeguards")
                                     and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
                                     and not torch.is_autocast_enabled(x.device.type))
    return (admitted and type(module) is torch.nn.SiLU and not module.inplace
            and not module._forward_hooks and not module._forward_pre_hooks
            and not any(name in vars(module) for name in ("forward", "_forward", "_call_impl"))
            and not torch.nn.modules.module._global_forward_hooks
            and not torch.nn.modules.module._global_forward_pre_hooks)


def _device_failure(error):
    # Compiler wrappers can hide asynchronous device failures or OOM in an
    # inner exception. Do not convert those into an eager retry.
    pending = [error]
    seen = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        message = str(current).lower()
        if (isinstance(current, torch.OutOfMemoryError)
                or any(marker in message for marker in ("out of memory", "cuda error",
                       "device-side assert", "illegal memory access", "cublas_status", "cudnn_status"))):
            return True
        if isinstance(current, BaseException):
            pending.extend((current.__cause__, current.__context__, getattr(current, "inner_exception", None)))
    return False


def _run(fn, x, *others):
    if not fusion_enabled(x) or fn in _FAILED:
        return fn(x, *others)
    from torch._dynamo.exc import TorchDynamoException
    try:
        with phase("kernel/pointwise first call/" + fn.__name__, first=True):
            return _compile(fn)(x, *others)
    except (TorchDynamoException, ImportError) as error:
        # A missing/unsupported compiler is not a reason to change the
        # numerical expression or intercept an actual device-memory error.
        if _device_failure(error):
            raise
        _FAILED.add(fn)
        logger.warning("Pointwise compilation unavailable for %s; using eager: %s",
                       fn.__name__, error)
        return fn(x, *others)


def _silu_gate(x, y):
    return F.silu(x) * y


def _silu_gate_fp16_fix(x, y):
    result = F.silu(x) * y
    if result.dtype == torch.float16:
        return torch.nan_to_num(result, nan=0.0, posinf=65504, neginf=-65504)
    return result


def _cast_gated_residual(residual, gate, update, cast_dtype):
    # Keep the original block-entry cast dtype, broadcast and out-of-place ownership.
    return torch.addcmul(residual, gate.to(cast_dtype), update.to(cast_dtype))


def cast_gated_residual(residual, gate, update, cast_dtype):
    return _run(_cast_gated_residual, residual, gate, update, cast_dtype)


def _affine_modulation(x, scale, shift):
    return torch.addcmul(shift, x, 1 + scale)


def _scale_modulation(x, scale):
    return x * (1 + scale.unsqueeze(1))


def disposable_silu_gate(x, y, *, fix_fp16=False):
    # SiLU produces a fresh tensor. Multiplication can consume that storage
    # without changing either input or the dtype/rounding of the result.
    result = F.silu(x)
    result.mul_(y)
    if fix_fp16 and result.dtype == torch.float16:
        result.nan_to_num_(nan=0.0, posinf=65504, neginf=-65504)
    return result


def silu_gate(x, y, *, fix_fp16=False):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (single_gpu_flag("memory_safeguards") and not fusion_enabled(x)
            and type(x) is type(y) is torch.Tensor and x.device == y.device
            and x.dtype == y.dtype and x.shape == y.shape
            and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and not torch.is_autocast_enabled(x.device.type)):
        return disposable_silu_gate(x, y, fix_fp16=fix_fp16)
    return _run(_silu_gate_fp16_fix if fix_fp16 else _silu_gate, x, y)


def affine_modulation(x, scale, shift):
    return _run(_affine_modulation, x, scale, shift)


def scale_modulation(x, scale):
    return _run(_scale_modulation, x, scale)


def _layer_norm_affine(x, scale, shift, shape, weight, bias, eps):
    normalized = F.layer_norm(x, shape, weight, bias, eps)
    return torch.addcmul(shift, normalized, 1 + scale)


def _rms_norm_scale(x, scale, shape, weight, eps):
    normalized = F.rms_norm(x, shape, weight, eps)
    return normalized * (1 + scale.unsqueeze(1))


def _resident_native_norm(norm, x, rms):
    if not fusion_enabled(x):
        return False
    from backend.operations import ForgeOperations
    supported = (torch.nn.RMSNorm, ForgeOperations.RMSNorm) if rms else (torch.nn.LayerNorm, ForgeOperations.LayerNorm)
    if (type(norm) not in supported or getattr(norm, "add", False)
            or getattr(norm, "weight_function", None) or getattr(norm, "bias_function", None)
            or norm._forward_hooks or norm._forward_pre_hooks
            or any(name in vars(norm) for name in ("forward", "_forward", "_call_impl"))
            or torch.nn.modules.module._global_forward_hooks
            or torch.nn.modules.module._global_forward_pre_hooks):
        return False
    return all(p is None or (type(p) in (torch.Tensor, torch.nn.Parameter)
                             and p.device == x.device and p.dtype == x.dtype)
               for p in (getattr(norm, "weight", None), getattr(norm, "bias", None)))


def norm_affine(norm, x, scale, shift):
    if _resident_native_norm(norm, x, rms=False):
        return _run(_layer_norm_affine, x, scale, shift, norm.normalized_shape, norm.weight, norm.bias, norm.eps)
    return affine_modulation(norm(x), scale, shift)



def _layer_norm_affine_cast(x, scale, shift, shape, weight, bias, eps, dtype):
    # Compile the final conversion with the FP32 LayerNorm+AdaLN expression.
    # A result is still rounded once, after the ordinary affine expression.
    return _layer_norm_affine(x, scale, shift, shape, weight, bias, eps).to(dtype)


def norm_affine_to_compute(norm, x, scale, shift, dtype):
    """Optional Anima-style FP32 residual -> half compute output fusion."""
    if (x.dtype == torch.float32 and dtype in (torch.float16, torch.bfloat16)
            and type(x) is torch.Tensor and x.is_cuda
            and not torch.is_grad_enabled() and not norm.training
            and _resident_native_norm(norm, x, rms=False)):
        return _run(_layer_norm_affine_cast, x, scale, shift,
                    norm.normalized_shape, norm.weight, norm.bias, norm.eps, dtype)
    return norm_affine(norm, x, scale, shift).to(dtype)

def norm_scale(norm, x, scale):
    if _resident_native_norm(norm, x, rms=True):
        return _run(_rms_norm_scale, x, scale, norm.normalized_shape, norm.weight, norm.eps)
    return scale_modulation(norm(x), scale)


def _post_norm_gated_residual(residual, gate, update, shape, weight, eps):
    if update.dtype == torch.float16:
        update = torch.nan_to_num(update, nan=0.0, posinf=65504, neginf=-65504)
    normalized = F.rms_norm(update, shape, weight, eps)
    return residual + gate * normalized


def post_norm_gated_residual(residual, gate, norm, update):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.utils import fp16_fix
    if (single_gpu_flag("remaining_experiments") and not norm.training
            and _resident_native_norm(norm, update, rms=True)):
        return _run(_post_norm_gated_residual, residual, gate, update,
                    norm.normalized_shape, norm.weight, norm.eps)
    normalized = norm(fp16_fix(update))
    if single_gpu_flag("memory_safeguards"):
        from backend.operations import ForgeOperations
        # Consume only a native fresh norm result. Preserve the original
        # separate multiply/add rounding and observable hook semantics.
        if (type(norm) in (torch.nn.RMSNorm, ForgeOperations.RMSNorm)
                and type(normalized) is type(gate) is type(residual) is type(update) is torch.Tensor
                and normalized.dtype == gate.dtype == residual.dtype
                and normalized.device == gate.device == residual.device
                and normalized.shape == residual.shape
                and torch.broadcast_shapes(normalized.shape, gate.shape) == normalized.shape
                and not norm.training and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
                and not torch.is_autocast_enabled(normalized.device.type)
                and not norm._forward_hooks and not norm._forward_pre_hooks
                and not getattr(norm, "weight_function", None) and not getattr(norm, "bias_function", None)
                and not any(name in vars(norm) for name in ("forward", "_forward", "_call_impl"))
                and not torch.nn.modules.module._global_forward_hooks
                and not torch.nn.modules.module._global_forward_pre_hooks
                and all(normalized.untyped_storage().data_ptr() != value.untyped_storage().data_ptr()
                        for value in (residual, gate, update))):
            return residual + normalized.mul_(gate)
    return residual + gate * normalized


def _sigmoid_gate(x, gate):
    return x * torch.sigmoid(gate)


def sigmoid_gate(x, gate):
    return _run(_sigmoid_gate, x, gate)
