"""Krea text-only dispatch gates; no mutation of shared layer flags."""
from contextlib import contextmanager
from contextvars import ContextVar

import torch

_ACTIVE = ContextVar("forge_krea_text_execution", default=None)


@contextmanager
def text_experiments(engine, *, enabled, experiments=True):
    from backend.args import args
    from backend.single_gpu_fastpaths import single_gpu_flag
    state = None
    if enabled and single_gpu_flag("memory_safeguards"):
        language = engine.text_encoder.transformer.model
        native = experiments and getattr(args, "experimental_performance", False) and not getattr(args, "deterministic", False)
        # Only the last eight executed MLP down projections are eligible
        # for the separately opted-in, precision-changing activation path.
        late = frozenset(id(layer.mlp.down_proj) for layer in language.layers[27:35])
        state = (frozenset(id(m) for m in language.modules()), late,
                 bool(native and single_gpu_flag("krea_text_weight_only_triton")),
                 bool(native and single_gpu_flag("krea_text_int8_activations")),
                 bool(native and single_gpu_flag("krea_text_pairs")))
    token = _ACTIVE.set(state)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def active_text_linear(module):
    state = _ACTIVE.get()
    return state is not None and id(module) in state[0]


def pairs_enabled():
    state = _ACTIVE.get()
    return state is not None and state[4] and not state[3]


def _safe_input(x):
    return (type(x) is torch.Tensor and x.is_cuda and x.ndim >= 2 and x.is_contiguous()
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and torch.version.cuda is not None and not torch.version.hip
            and torch.cuda.get_device_capability(x.device) >= (8, 0)
            and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()
            and not torch.is_autocast_enabled(x.device.type))


def try_fused_convrot(module, x, qdata, scale, bias):
    state = _ACTIVE.get()
    if (state is None or not state[2] or id(module) not in state[0] or not _safe_input(x)
            or x.dtype != torch.float32 or qdata.dtype != torch.int8
            or qdata.ndim != 2 or not qdata.is_contiguous() or qdata.device != x.device
            or qdata.shape[1] != x.shape[-1] or qdata.numel() < 1024**2
            or scale.dtype != torch.float32 or not scale.is_contiguous() or scale.device != x.device
            or scale.numel() not in (1, qdata.shape[0])
            or bias is not None and (bias.dtype != x.dtype or bias.device != x.device
                                     or not bias.is_contiguous() or bias.shape != (qdata.shape[0],))):
        return None
    try:
        from backend.model_specific.krea.krea_weight_only_kernel import launch
    except ImportError:
        return None
    from backend import memory_management
    if torch.cuda.mem_get_info(x.device)[0] < 256 * 1024**2 + x.numel() // x.shape[-1] * qdata.shape[0] * 4:
        return None
    try:
        return launch(x, qdata, scale, bias)
    except torch.OutOfMemoryError as error:
        from backend.memory.recovery.memory_errors import is_device_allocation_oom
        if not is_device_allocation_oom(error, x.device):
            raise
        pass
    memory_management.soft_empty_cache(force=True)
    return None


def try_int8_activations(module, x):
    state = _ACTIVE.get()
    if (state is None or not state[3] or id(module) not in state[1] or not _safe_input(x)
            or not getattr(module, "_full_precision_mm", False)
            or module.weight_function or module.bias_function
            or getattr(module, "forge_force_cast_weights", False)
            or module.bias is not None):
        return None
    from backend.quant_ops import QuantizedTensor, TensorWiseINT8Layout
    from backend.operations_mixed_precision import is_native_mixed_linear
    from backend.quantization.packing.native_int8_rows import _cuda_backend, try_native_cutlass, cutlass_eligible
    from backend.operations import weights_manual_cast, main_stream_worker
    from backend import memory_management
    from backend.performance import record_region

    weight = module.weight
    if (not is_native_mixed_linear(module) or not isinstance(weight, QuantizedTensor)
            or weight._layout_cls != "TensorWiseINT8Layout"
            or not getattr(weight._params, "is_weight", False)
            or getattr(weight._params, "transposed", False)
            or getattr(weight._params, "convrot_groupsize", 256) != 256):
        return None
    cuda = _cuda_backend()
    if cuda is None:
        return None
    n, k = weight.shape
    m = x.numel() // k
    # Include packed transfer, BF16 input/output, INT8 rows and FP32 output.
    need = 384 * 1024**2 + n * k + 3 * m * k + 6 * m * n + 4 * n
    if torch.cuda.mem_get_info(x.device)[0] < need:
        return None

    def run():
        source = x.to(torch.bfloat16).contiguous()
        if not cutlass_eligible(source, m, n, k, cuda):
            return None
        w, b, signal = weights_manual_cast(module, x=source, dtype=weight.dtype)
        with main_stream_worker(w, b, signal):
            if not isinstance(w, QuantizedTensor) or w._layout_cls != "TensorWiseINT8Layout":
                return None
            raw, scale = TensorWiseINT8Layout.get_plain_tensors(w)
            if (raw.dtype != torch.int8 or raw.shape != (n, k) or not raw.is_contiguous()
                    or scale.dtype != torch.float32 or not scale.is_contiguous()
                    or scale.numel() not in (1, n) or raw.device != source.device
                    or scale.device != source.device):
                return None
            with record_region("forge::krea_text_experimental_int8_activation"):
                out = try_native_cutlass(source, raw, scale, b, bool(w._params.convrot), {}, cuda)
            return None if out is None else out.to(x.dtype)

    try:
        return run()
    except torch.OutOfMemoryError as error:
        from backend.memory.recovery.memory_errors import is_device_allocation_oom
        if not is_device_allocation_oom(error, x.device):
            raise
        pass
    memory_management.soft_empty_cache(force=True)
    return None
