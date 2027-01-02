import logging
import os
from collections import OrderedDict
from threading import RLock

import torch
import gguf
from gguf import GGMLQuantizationType

from backend import memory_management
from backend.device_capability import cuda_capture_active, cuda_inference_context, cuda_capability
from backend.memory_errors import fatal_cuda_error, memory_error_kind
from backend.performance import record_region
from modules_forge.packages.gguf import quants

QUANTS_MAPPING: dict[GGMLQuantizationType, type[quants.TorchQuant]] = {
    GGMLQuantizationType.Q2_K: quants.Q2_K,
    GGMLQuantizationType.Q3_K: quants.Q3_K,
    GGMLQuantizationType.Q4_0: quants.Q4_0,
    GGMLQuantizationType.Q4_1: quants.Q4_1,
    GGMLQuantizationType.Q4_K: quants.Q4_K,
    GGMLQuantizationType.Q5_0: quants.Q5_0,
    GGMLQuantizationType.Q5_1: quants.Q5_1,
    GGMLQuantizationType.Q5_K: quants.Q5_K,
    GGMLQuantizationType.Q6_K: quants.Q6_K,
    GGMLQuantizationType.Q8_0: quants.Q8_0,
    GGMLQuantizationType.BF16: quants.BF16,
    GGMLQuantizationType.IQ1_S: quants.IQ1_S,
    GGMLQuantizationType.IQ1_M: quants.IQ1_M,
    GGMLQuantizationType.IQ2_XXS: quants.IQ2_XXS,
    GGMLQuantizationType.IQ2_XS: quants.IQ2_XS,
    GGMLQuantizationType.IQ2_S: quants.IQ2_S,
    GGMLQuantizationType.IQ3_XXS: quants.IQ3_XXS,
    GGMLQuantizationType.IQ3_S: quants.IQ3_S,
    GGMLQuantizationType.IQ4_NL: quants.IQ4_NL,
    GGMLQuantizationType.IQ4_XS: quants.IQ4_XS,
    GGMLQuantizationType.NVFP4: quants.NVFP4,
}

_TORCH_COMPATIBLE_QTYPES = {None, gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16}


class _FallbackGGUFQuant:
    """Reference dequantizer for GGUF types not known to the fast mapping."""

    def __init__(self, tensor_type):
        self.tensor_type = tensor_type

    def bake(self, tensor):
        tensor.baked = True

    def dequantize_pytorch(self, tensor):
        data = gguf.quants.dequantize(tensor.detach().cpu().numpy(), self.tensor_type)
        return torch.from_numpy(data).to(device=tensor.device, dtype=tensor.computation_dtype)

logger = logging.getLogger("operations_gguf")
_CUDA_MODULE = None
_CUDA_PROBED = False
_CUDA_LINEAR_QTYPE_SUPPORT = {}
_CUDA_LINEAR_FAILURES = OrderedDict()
_CUDA_LINEAR_FAILURE_LIMIT = 128
_CUDA_LINEAR_CACHE_LOCK = RLock()


def _llamacpp_cuda_module():
    global _CUDA_MODULE, _CUDA_PROBED

    # Serialize the first import, not CUDA execution. A concurrent caller
    # must not observe a half-published capability probe.
    if _CUDA_PROBED:
        return _CUDA_MODULE
    with _CUDA_LINEAR_CACHE_LOCK:
        if _CUDA_PROBED:
            return _CUDA_MODULE
        if os.environ.get("FORGE_GGUF_CUDA", "1").strip().lower() in {"1", "true", "yes", "on"}:
            try:
                import llamacpp_gguf_cuda

                if torch.cuda.is_available() and hasattr(llamacpp_gguf_cuda, "linear"):
                    _CUDA_MODULE = llamacpp_gguf_cuda
                    logger.info("GGUF CUDA linear kernels are available")
            except Exception as error:
                if memory_error_kind(error) is not None:
                    raise
                logger.debug("GGUF CUDA kernels are unavailable; using dequantization", exc_info=True)
        _CUDA_PROBED = True
        return _CUDA_MODULE


def gguf_cuda_linear_layout_compatible(weight) -> bool:
    """Only pass original packed GGUF bytes to kernels expecting GGUF blocks."""
    raw_weight = getattr(weight, "data", None)
    return (
        getattr(weight, "gguf_cls", None) is not None
        and not getattr(weight, "baked", False)
        and raw_weight is not None
        and raw_weight.dtype == torch.uint8
        and raw_weight.is_contiguous()
    )


def gguf_cuda_qtype_supported(qtype_name, device):
    """One immutable format probe per CUDA binding and physical device."""
    if device.type != "cuda" or not qtype_name:
        return False
    module = _llamacpp_cuda_module()
    support_check = getattr(module, "may_support_linear_qtype_name", None) if module is not None else None
    if module is None or not callable(getattr(module, "linear", None)) or not callable(support_check):
        return False
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    support_key = (id(module), device, qtype_name)
    with _CUDA_LINEAR_CACHE_LOCK:
        if support_key not in _CUDA_LINEAR_QTYPE_SUPPORT:
            try:
                with torch.cuda.device(device):
                    _CUDA_LINEAR_QTYPE_SUPPORT[support_key] = bool(support_check(qtype_name))
            except Exception as error:
                if memory_error_kind(error) is not None:
                    raise
                _CUDA_LINEAR_QTYPE_SUPPORT[support_key] = False
                logger.debug("Could not check GGUF CUDA linear support for %s", qtype_name, exc_info=True)
            if len(_CUDA_LINEAR_QTYPE_SUPPORT) > 128:
                _CUDA_LINEAR_QTYPE_SUPPORT.pop(next(iter(_CUDA_LINEAR_QTYPE_SUPPORT)))
        return _CUDA_LINEAR_QTYPE_SUPPORT[support_key]


def _gguf_cuda_linear_candidate(weight, input_tensor, bias=None):
    if input_tensor.device.type != "cuda" or not gguf_cuda_linear_layout_compatible(weight):
        return None
    qtype_name = getattr(getattr(weight, "tensor_type", None), "name", None)
    if not gguf_cuda_qtype_supported(qtype_name, input_tensor.device):
        return None
    module = _llamacpp_cuda_module()

    raw_weight = weight.data
    signature = (
        str(input_tensor.device), qtype_name, type(getattr(weight, "gguf_cls", None)),
        tuple(getattr(weight, "real_shape", ())), raw_weight.dtype,
        tuple(raw_weight.shape), tuple(raw_weight.stride()),
        input_tensor.dtype, tuple(input_tensor.shape), tuple(input_tensor.stride()),
        None if bias is None else (bias.dtype, tuple(bias.shape)),
    )
    with _CUDA_LINEAR_CACHE_LOCK:
        if signature in _CUDA_LINEAR_FAILURES:
            _CUDA_LINEAR_FAILURES.move_to_end(signature)
            return None
    return module, qtype_name, signature


def can_use_llamacpp_cuda_linear(weight, input_tensor, bias=None) -> bool:
    """Check kernel availability before copying a packed weight to the GPU."""
    return _gguf_cuda_linear_candidate(weight, input_tensor, bias) is not None


def _remember_linear_failure(signature, reason):
    with _CUDA_LINEAR_CACHE_LOCK:
        _CUDA_LINEAR_FAILURES[signature] = str(reason)
        _CUDA_LINEAR_FAILURES.move_to_end(signature)
        while len(_CUDA_LINEAR_FAILURES) > _CUDA_LINEAR_FAILURE_LIMIT:
            _CUDA_LINEAR_FAILURES.popitem(last=False)


def _cache_linear_failure(signature, error):
    message = str(error).lower()
    stable_rejection = any(
        marker in message
        for marker in ("unsupported", "not supported", "not implemented", "invalid argument", "invalid shape", "alignment", "dtype", "shape")
    )
    if not stable_rejection:
        return
    _remember_linear_failure(signature, error)


def try_llamacpp_cuda_linear(weight, input_tensor, bias):
    candidate = _gguf_cuda_linear_candidate(weight, input_tensor, bias)
    if candidate is None:
        return None
    module, qtype_name, signature = candidate
    raw_weight = weight.data

    try:
        with torch.cuda.device(input_tensor.device), record_region("forge::gguf_cuda_linear"):
            output = module.linear(raw_weight, qtype_name, tuple(weight.real_shape), input_tensor, bias, input_tensor.dtype)
        if output is None:
            _remember_linear_failure(signature, "kernel returned no output")
            return None
        return output
    except Exception as error:
        if memory_error_kind(error) is not None:
            raise
        _cache_linear_failure(signature, error)
        logger.debug("GGUF CUDA linear failed for %s; using dequantization", qtype_name, exc_info=True)
        return None


def try_llamacpp_cuda_embedding(weight, input_tensor, dtype):
    if input_tensor.device.type != "cuda" or not gguf_cuda_linear_layout_compatible(weight):
        return None

    module = _llamacpp_cuda_module()
    tensor_type = getattr(weight, "tensor_type", None)
    qtype_name = getattr(tensor_type, "name", None)
    raw_weight = getattr(weight, "data", None)
    if module is None or not qtype_name or raw_weight is None or not raw_weight.is_contiguous():
        return None

    try:
        with torch.cuda.device(input_tensor.device):
            if not hasattr(module, "embedding") or not module.may_support_embedding_qtype_name(qtype_name):
                return None
            return module.embedding(raw_weight, qtype_name, tuple(weight.real_shape), input_tensor, dtype)
    except Exception as error:
        if memory_error_kind(error) is not None:
            raise
        logger.debug("GGUF CUDA embedding failed for %s; using dequantization", qtype_name, exc_info=True)
        return None


class ParameterGGUF(torch.nn.Parameter):
    def __init__(self, torch_tensor, *, tensor_type=None, tensor_shape=None, no_init=False):
        super().__init__()
        if no_init:
            return

        if tensor_type in _TORCH_COMPATIBLE_QTYPES:
            self.gguf_cls = None
        else:
            self.gguf_cls = QUANTS_MAPPING.get(tensor_type, _FallbackGGUFQuant(tensor_type))
        self.tensor_type = tensor_type
        self.real_shape: torch.Size = tensor_shape
        self.computation_dtype = torch.float16
        self.baked = False

    @property
    def shape(self):
        return self.real_shape

    def __new__(cls, torch_tensor, *, tensor_type=None, tensor_shape=None, no_init=False):
        return super().__new__(cls, torch_tensor, requires_grad=False)

    def dequantize_as_pytorch_parameter(self):
        data = dequantize_tensor(self)
        if isinstance(data, ParameterGGUF):
            data = torch.Tensor(data)
        return torch.nn.Parameter(data, requires_grad=False)

    def copy_with_data(self, data):
        new = ParameterGGUF(data, no_init=True)
        new.tensor_type = self.tensor_type
        new.gguf_cls = self.gguf_cls
        new.real_shape = self.real_shape
        new.computation_dtype = self.computation_dtype
        new.baked = self.baked
        new.is_largest_weight = getattr(self, "is_largest_weight", False)
        if getattr(self, "_forge_preserved_embedding_fp16", False):
            new._forge_preserved_embedding_fp16 = True
        return new

    def to(self, *args, **kwargs):
        return self.copy_with_data(self.data.to(*args, **kwargs))

    def pin_memory(self, device=None):
        return self.copy_with_data(self.data.pin_memory(device=device))


def bake_gguf_parameter(weight):
    """Limit transient CPU bake allocations without changing packed bytes."""
    quant = weight.gguf_cls
    if quant is None or weight.baked:
        return
    from backend.single_gpu_fastpaths import single_gpu_flag
    raw = weight.data
    if (single_gpu_flag("remaining_experiments") and type(weight) is ParameterGGUF
            and quant in (quants.Q4_0, quants.Q4_1, quants.Q4_K, quants.Q8_0)
            and raw.device.type == "cpu" and raw.dtype == torch.uint8
            and raw.is_contiguous() and raw.numel() % quant.type_size == 0
            and raw.numel() >= 32 * 1024**2
            and weight.computation_dtype in (torch.float16, torch.bfloat16)):
        from backend.loading.gguf.gguf_remap_tiles import bake_block_tiles
        def bake(blocks):
            selected = weight.copy_with_data(blocks)
            quant.bake(selected)
            return selected.data
        blocks_per_tile = max(1, 16 * 1024**2 // (quant.block_size * 16 + quant.type_size * 4))
        baked = bake_block_tiles(raw, quant.type_size, bake, blocks_per_tile)
        weight.data = baked
        weight.baked = True
        return
    quant.bake(weight)


def dequantize_tensor(tensor: "ParameterGGUF", *, input: torch.Tensor = None) -> torch.Tensor:
    if tensor is None:
        return None

    if not hasattr(tensor, "gguf_cls"):
        return tensor

    if (gguf_cls := tensor.gguf_cls) is not None:
        with record_region("forge::gguf_dequantize"):
            if not getattr(tensor, "baked", False):
                bake_gguf_parameter(tensor)
            if input is not None and input.is_cuda and gguf_cls in (quants.Q2_K, quants.Q3_K, quants.Q4_K, quants.Q5_K, quants.Q6_K):
                from modules_forge.packages.gguf.kquant_triton import try_dequantize

                if (weight := try_dequantize(tensor, input)) is not None:
                    return weight
            return gguf_cls.dequantize_pytorch(tensor)

    return tensor


# Only formats whose row boundaries and baking operations are audited here.
_ROW_QUANTS = (quants.Q2_K, quants.Q3_K, quants.Q4_K, quants.Q5_K, quants.Q6_K)


def _packed_k_rows(weight):
    from backend.performance.remaining_performance import packed_row_view
    # Q8_0 and Q4_0 preserve independent block rows and the packed row
    # width through baking. Keep the fused kernel allowlist separate.
    if type(weight) is not ParameterGGUF or weight.gguf_cls not in (*_ROW_QUANTS, quants.Q8_0, quants.Q4_0) or len(weight.shape) != 2:
        return None
    quant = weight.gguf_cls
    block_bytes = 160 if weight.baked and quant is quants.Q4_K else quant.type_size
    data = weight.data
    if data.dtype == torch.int8 and weight.baked and quant is quants.Q8_0:
        data = data.view(torch.uint8)
    return packed_row_view(data, weight.shape[0], weight.shape[1], quant.block_size, block_bytes)


# Additional independent CPU block decoders. Do not broaden native GEMM
# admission: the runtime K-quant allowlist above remains separate.
_CHECKPOINT_EXTRA_QUANTS = (quants.Q4_1, quants.Q5_0, quants.Q5_1, quants.IQ4_NL, quants.IQ4_XS,
                            quants.BF16, quants.NVFP4)


def _checkpoint_packed_rows(weight):
    rows = _packed_k_rows(weight)
    if rows is not None:
        return rows
    if (type(weight) is not ParameterGGUF or weight.gguf_cls not in _CHECKPOINT_EXTRA_QUANTS
            or len(weight.shape) != 2 or weight.computation_dtype not in (torch.float16, torch.bfloat16)):
        return None
    from backend.performance.remaining_performance import packed_row_view
    quant = weight.gguf_cls
    return packed_row_view(weight.data, weight.shape[0], weight.shape[1], quant.block_size, quant.type_size)


def try_bounded_checkpoint_decode(weight):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (not single_gpu_flag("remaining_experiments") or weight.device.type != "cpu"
            or len(weight.shape) != 2 or weight.shape[0] * weight.shape[1] * 2 < 32 * 1024**2):
        return None
    rows = _checkpoint_packed_rows(weight)
    if rows is None:
        return None
    from backend.loading.gguf.gguf_remap_tiles import decode_checkpoint_rows
    def decode(start, stop):
        selected = _row_subset(weight, rows[start:stop].clone())
        return dequantize_tensor(selected)
    return decode_checkpoint_rows(*weight.shape, decode)


def _row_subset(weight, rows):
    quant = weight.gguf_cls
    block_bytes = 160 if weight.baked and quant is quants.Q4_K else quant.type_size
    selected = weight.copy_with_data(rows.reshape(-1, block_bytes).contiguous().view(weight.data.dtype))
    selected.real_shape = torch.Size((rows.shape[0], weight.shape[1]))
    return selected


def try_preserved_gguf_embedding(layer, indices):
    """Decode selected rows on their source device in the legacy FP16 dtype."""
    from backend.sampling.invariant_cache import cache_dependencies_safe
    weight = layer.weight
    if (not getattr(weight, "_forge_preserved_embedding_fp16", False)
            or type(indices) is not torch.Tensor or indices.dtype not in (torch.int32, torch.int64)
            or not indices.numel() or weight.computation_dtype != torch.float16
            or weight.device.type not in ("cpu", "cuda")
            or indices.device.type not in ("cpu", "cuda")
            or weight.device.type == "cuda" and indices.device != weight.device
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or indices.is_cuda and torch.cuda.is_current_stream_capturing()
            or layer.max_norm is not None or layer.scale_grad_by_freq or layer.sparse
            or layer.weight_function or layer.bias_function or not cache_dependencies_safe(layer)
            or getattr(layer, "forge_force_cast_weights", False)):
        return None
    rows = _checkpoint_packed_rows(weight)
    if rows is None:
        return None
    ids = indices.detach().to(device=rows.device, dtype=torch.long).flatten()
    if ids.min().item() < 0 or ids.max().item() >= rows.shape[0]:
        return None
    width = weight.shape[1]
    # Bound decoded rows, gather indices and conversion work to a small group.
    per_row = max(1, width * 12 + rows.shape[1])
    step = max(1, min(2048, 16 * 1024**2 // per_row))
    out = torch.empty((ids.numel(), width), device=indices.device, dtype=layer._dtype)
    for start in range(0, ids.numel(), step):
        stop = min(start + step, ids.numel())
        unique, inverse = torch.unique(ids[start:stop], sorted=True, return_inverse=True)
        selected = _row_subset(weight, rows.index_select(0, unique))
        decoded = dequantize_tensor(selected)
        out[start:stop].copy_(decoded.index_select(0, inverse).to(device=indices.device, dtype=layer._dtype))
        del selected, decoded, unique, inverse
    return out.reshape(*indices.shape, width)


def try_cpu_gguf_embedding(layer, indices):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.sampling.invariant_cache import cache_dependencies_safe
    from backend.performance.remaining_performance import gather_packed_rows
    weight = layer.weight
    if getattr(weight, "_forge_preserved_embedding_fp16", False):
        # Do not silently switch a retained table to the native CUDA decoder:
        # the old remapper dequantized it on the CPU in FP16.
        return try_preserved_gguf_embedding(layer, indices)
    if (not (single_gpu_flag("memory_safeguards") or single_gpu_flag("remaining_experiments")) or torch.is_grad_enabled()
            or torch.compiler.is_compiling() or indices.device.type not in ("cpu", "cuda")
            or indices.is_cuda and torch.cuda.is_current_stream_capturing()
            or type(weight) is not ParameterGGUF or weight.device.type != "cpu" or layer.padding_idx is not None
            or layer.max_norm is not None or layer.scale_grad_by_freq or layer.sparse
            or layer.weight_function or layer.bias_function or not cache_dependencies_safe(layer)
            or getattr(layer, "forge_force_cast_weights", False)
            or type(indices) is not torch.Tensor or not 0 < indices.numel() <= 2048
            or weight.computation_dtype not in (torch.float16, torch.bfloat16)):
        return None
    rows = _packed_k_rows(weight)
    if rows is None or indices.numel() * 4 >= rows.shape[0]:
        return None
    gathered = gather_packed_rows(rows, indices)
    if gathered is None:
        return None
    packed, inverse = gathered
    selected = _row_subset(weight, packed.to(indices.device))
    inverse = inverse.to(indices.device)
    with record_region("forge::gguf_embedding_row_gather"):
        result = try_llamacpp_cuda_embedding(selected, inverse, layer._dtype)
        if result is None:
            result = torch.nn.functional.embedding(inverse, dequantize_tensor(selected)).to(layer._dtype)
    return result


def gguf_allocation_oom(error):
    """Only allocation failures at a known GGUF CUDA operation may retry."""
    kind = memory_error_kind(error)
    if kind in ("fatal", "host", "accelerator") or kind is None:
        return False
    if isinstance(error, torch.OutOfMemoryError):
        return kind in ("cuda", "unknown")
    if type(error) is not RuntimeError:
        return False
    message = str(error).strip().lower()
    return (message == "out of memory" or message.startswith("cuda out of memory")
            or message.startswith("cuda error: out of memory"))


def _linear_packed_rows(weight):
    rows = _packed_k_rows(weight)
    if rows is not None:
        return rows
    from backend.single_gpu_fastpaths import single_gpu_flag
    # These independent codecs decode to the layer's computation dtype.
    # BF16/NVFP4 decoders may return FP32; keep their original dispatch.
    if (single_gpu_flag("remaining_experiments") and type(weight) is ParameterGGUF
            and weight.gguf_cls in (quants.Q4_1, quants.Q5_0, quants.Q5_1, quants.IQ4_NL, quants.IQ4_XS)):
        return _checkpoint_packed_rows(weight)
    return None


def chunked_gguf_linear_eligible(weight, x, bias=None):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (not (single_gpu_flag("memory_safeguards") or single_gpu_flag("remaining_experiments")) or not x.is_cuda
            or type(x) is not torch.Tensor or x.ndim < 2
            or not x.is_contiguous() or not cuda_inference_context(x.device)
            or x.dtype not in (torch.float16, torch.bfloat16)
            or getattr(weight, "computation_dtype", None) != x.dtype
            or len(weight.shape) != 2 or weight.shape[1] != x.shape[-1]
            or weight.device.type not in ("cpu", "cuda")
            or weight.device.type == "cuda" and weight.device != x.device
            or bias is not None and (
                not (type(bias) in (torch.Tensor, torch.nn.Parameter)
                     or type(bias) is ParameterGGUF and bias.gguf_cls is None
                     and tuple(bias.data.shape) == (weight.shape[0],))
                or bias.dtype != x.dtype or tuple(bias.shape) != (weight.shape[0],)
                                      or bias.device.type != "cpu" and bias.device != x.device)):
        return False
    return _linear_packed_rows(weight) is not None


def chunked_gguf_linear_candidate(weight, x, bias=None, *, after_oom=False):
    if not chunked_gguf_linear_eligible(weight, x, bias):
        return False
    # A bounded fallback, not a substitute for a working native quantized GEMM.
    dense_bytes = weight.shape[0] * weight.shape[1] * x.element_size()
    if not after_oom and dense_bytes < 64 * 1024**2:
        return False
    output_bytes = x.numel() // weight.shape[1] * weight.shape[0] * x.element_size()
    # A real allocation failure overrides the speculative pressure estimate.
    packed_bytes = weight.data.numel() * weight.data.element_size() if weight.device != x.device else 0
    return after_oom or memory_management.get_free_memory(x.device) < 512 * 1024**2 + packed_bytes + dense_bytes + output_bytes


def packed_transfer_pressure(weight, x):
    """Test whether copying all packed bytes would crowd out the output."""
    if weight.device == x.device:
        return False
    packed_bytes = weight.data.numel() * weight.data.element_size()
    output_bytes = x.numel() // weight.shape[1] * weight.shape[0] * x.element_size()
    return memory_management.get_free_memory(x.device) < packed_bytes + output_bytes + 128 * 1024**2


def _chunked_linear_once(weight, x, bias, rows, tile_rows, *, overlap=False):
    n, k = weight.shape
    if type(bias) is ParameterGGUF:
        bias = bias.data
    out = torch.empty((*x.shape[:-1], n), device=x.device, dtype=x.dtype)
    from backend.loading.gguf.gguf_tile_transfer import packed_tiles
    from backend.single_gpu_fastpaths import single_gpu_flag
    with record_region("forge::gguf_chunked_linear"), packed_tiles(rows, x.device, tile_rows, overlap=overlap) as tiles:
        for start, end, packed in tiles:
            selected = _row_subset(weight, packed)
            tile_bias = None if bias is None else bias[start:end].to(device=x.device)
            part = None
            # Small native packed tiles remain experimental until CUDA
            # kernel equivalence and throughput are established.
            if single_gpu_flag("remaining_experiments"):
                part = try_fused_gguf_linear(selected, x, tile_bias, tile=True)
            if part is None:
                dense = dequantize_tensor(selected)
                part = torch.nn.functional.linear(x, dense, tile_bias)
                del dense
            out[..., start:end].copy_(part)
            del part, selected, packed, tile_bias
    return out


def try_chunked_gguf_linear(weight, x, bias=None, *, after_oom=False):
    if not chunked_gguf_linear_candidate(weight, x, bias, after_oom=after_oom):
        return None
    rows = _linear_packed_rows(weight)
    if rows is None:
        return None
    n, k = weight.shape
    # Account for packed/baked data, decoder intermediates and tile output.
    # The IQ decoders additionally use int32 indices and FP32 grids.
    out_bytes = x.numel() // k * n * x.element_size()
    decoded_work = 24 * k if weight.gguf_cls in (quants.IQ4_NL, quants.IQ4_XS) else 3 * k * x.element_size()
    per_row = max(1, 3 * rows.shape[1] + decoded_work + out_bytes // n)
    budget = (4 if after_oom else 16) * 1024**2
    from backend.loading.gguf.gguf_tile_transfer import bounded_tile_rows, retry_packed_tiles
    tile_rows = bounded_tile_rows(n, per_row, out_bytes, memory_management.get_free_memory(x.device),
                                  max(per_row, budget))
    if not tile_rows:
        return None
    if after_oom and tile_rows == n and n > 1:
        tile_rows = max(1, n // 2)
    from backend.single_gpu_fastpaths import single_gpu_flag
    overlap = (not after_oom and single_gpu_flag("remaining_experiments")
               and memory_management.host_pressure_level() == 0
               and rows.device.type == "cpu" and rows.is_pinned()
               and tile_rows < n)
    if overlap:
        from backend.memory.transfer.prefetch_runtime import (remaining_workspace_budget,
                                               retained_transfer_bytes, transfer_budget_with_activations)
        spare = remaining_workspace_budget(transfer_budget_with_activations(16 * 1024**2),
                                           retained_transfer_bytes())
        overlap = 2 * tile_rows * rows.shape[1] <= spare
    return retry_packed_tiles(lambda count, *, overlap: _chunked_linear_once(
        weight, x, bias, rows, count, overlap = overlap), tile_rows, gguf_allocation_oom,
        lambda: memory_management.soft_empty_cache(force=True), overlap=overlap)


def fused_gguf_linear_candidate(weight, x, bias=None, *, tile=False):
    from backend.single_gpu_fastpaths import single_gpu_flag
    # CUDA numerical and throughput validation is still pending. Do not
    # promote an unverified Triton route into the normal allocation policy.
    if (not single_gpu_flag("remaining_experiments") or type(weight) is not ParameterGGUF
            or type(x) is not torch.Tensor or not x.is_cuda
            or weight.gguf_cls not in (*_ROW_QUANTS, quants.Q4_0, quants.Q8_0)
            or len(weight.shape) != 2
            or x.dtype != weight.computation_dtype or x.ndim < 2):
        return False
    from backend.quantization.packing.packed_linear_kernels import launch_allowed, packed_geometry
    if not launch_allowed(x) or x.dtype not in (torch.float16, torch.bfloat16):
        return False
    n, k = weight.shape
    raw = weight.data
    if raw.dtype == torch.int8 and weight.baked and weight.gguf_cls is quants.Q8_0:
        raw = raw.view(torch.uint8)
    if (x.shape[-1] != k or raw.dtype != torch.uint8 or not raw.is_contiguous()
            or raw.data_ptr() % 2 or not packed_geometry(weight.gguf_cls.qtype.name, weight.baked, n, k, raw.numel())
            or bias is not None and (bias.dtype != x.dtype or tuple(bias.shape) != (n,))):
        return False
    m = x.numel() // k
    dense_bytes = n * k * x.element_size()
    if not 0 < m <= 8192 or m * n >= 2**31 or dense_bytes < (1 if tile else 16) * 1024**2:
        return False
    if tile:
        return m <= 128
    # Prefer existing native packed kernels or dense cuBLAS when memory
    # permits. The experimental fused route remains pressure-aware.
    packed_bytes = raw.numel() if weight.device != x.device else 0
    pressure = memory_management.get_free_memory(x.device) < (
        512 * 1024**2 + packed_bytes + dense_bytes + m * n * x.element_size())
    return pressure or m <= 128


def try_fused_gguf_linear(weight, x, bias=None, *, tile=False):
    if not fused_gguf_linear_candidate(weight, x, bias, tile=tile) or weight.device != x.device:
        return None
    from backend.quantization.packing.packed_linear_kernels import try_gguf_gemm
    raw = weight.data
    if raw.dtype == torch.int8 and weight.baked and weight.gguf_cls is quants.Q8_0:
        raw = raw.view(torch.uint8)
    with record_region("forge::gguf_fused_packed_gemm"):
        return try_gguf_gemm(x, raw, weight.shape, weight.gguf_cls.qtype.name, weight.baked, bias)


def prefer_fused_gguf(weight, x):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if not single_gpu_flag("remaining_experiments") or not x.is_cuda:
        return False
    from backend.gguf_dispatch_calibration import calibration_active, should_skip_llamacpp
    qtype = getattr(getattr(weight, "tensor_type", None), "name", None)
    return bool(qtype and calibration_active() and should_skip_llamacpp(
        torch.__version__, cuda_capability(x.device), qtype, x, weight.shape,
        bool(getattr(weight, "baked", False))))


def try_packed_linear_with_recovery(weight, x, bias, *, allow_chunked=True, on_native=None):
    """Retry only explicit allocation OOMs, never generic CUDA/device errors."""
    from backend.single_gpu_fastpaths import single_gpu_flag
    recover = ((single_gpu_flag("memory_safeguards") or single_gpu_flag("remaining_experiments")) and _linear_packed_rows(weight) is not None
               and x.is_cuda and not cuda_capture_active(x.device))
    oom = False
    routes = (try_llamacpp_cuda_linear, try_fused_gguf_linear)
    if prefer_fused_gguf(weight, x):
        routes = (try_fused_gguf_linear, try_llamacpp_cuda_linear)
    for route in routes:
        try:
            value = route(weight, x, bias)
        except RuntimeError as error:
            if not recover or not gguf_allocation_oom(error):
                raise
            oom = True
            value = None
        if value is not None:
            if on_native is not None:
                on_native(weight)
            return value
        if oom:
            # The exception frame has unwound; retained weight is immutable.
            memory_management.soft_empty_cache(force=True)
    # The caller can retry directly from the original source after the
    # complete transferred matrix and its failed temporaries are released.
    value = try_chunked_gguf_linear(weight, x, bias, after_oom=oom) if allow_chunked else None
    if value is None and oom:
        raise torch.OutOfMemoryError("Packed GGUF allocation failed and bounded retry could not be admitted")
    return value


def _gguf_projection_group(x, layers, *, equal_width=False, contiguous_outputs=False):
    """Join independent packed output rows without changing their quantization.

    Use the same admitted packed GEMM family for every member. No dense
    expansion, weight mutation, or permanent combined parameter is created.
    """
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.batch_runtime import batch_guard_active
    if (not single_gpu_flag("remaining_experiments") or batch_guard_active()
            or type(x) is not torch.Tensor or x.ndim < 2 or not x.is_contiguous()
            or x.dtype not in (torch.float16, torch.bfloat16) or not x.shape[-1]
            or not cuda_inference_context(x.device) or not 2 <= len(layers) <= 4):
        return None
    from backend.operations import native_gguf_linear
    from backend.weight_prefetch import has_prefetched_weights
    if has_prefetched_weights(layers) or any(getattr(layer, "_aimdo_entry", None) is not None for layer in layers):
        return None
    from backend.gguf_stage_storage import gguf_stage_storage
    from backend.packed_weight_identity import TransferSource
    group = []
    for layer in layers:
        if not native_gguf_linear(layer):
            return None
        weight = layer.weight
        if (type(weight) is not ParameterGGUF or weight.device.type != "cpu"
                or weight.baked or weight.computation_dtype != x.dtype):
            return None
        rows = _packed_k_rows(weight)
        storage = gguf_stage_storage(weight)
        if rows is None or storage is None or weight.shape[1] != x.shape[-1]:
            return None
        bias = layer.bias
        bias_stamp = None
        if bias is not None:
            if (type(bias) not in (torch.Tensor, torch.nn.Parameter, ParameterGGUF)
                    or getattr(bias, "gguf_cls", None) is not None
                    or bias.device.type != "cpu" or bias.dtype != x.dtype
                    or tuple(bias.shape) != (weight.shape[0],)):
                return None
            raw_bias = bias.data if type(bias) is ParameterGGUF else bias
            if not raw_bias.is_contiguous() or tuple(raw_bias.shape) != (weight.shape[0],):
                return None
            try:
                bias_stamp = TransferSource(bias, raw_bias)
            except RuntimeError as error:
                if fatal_cuda_error(error):
                    raise
                return None
        group.append((weight, rows, storage, bias, bias_stamp))
    first = group[0][0]
    widths = tuple(weight.shape[0] for weight, *_ in group)
    if (equal_width and len(set(widths)) != 1
            or any(weight.gguf_cls is not first.gguf_cls or weight.tensor_type != first.tensor_type
                   or rows.shape[1] != group[0][1].shape[1]
                   or (bias is None) != (group[0][3] is None)
                   for weight, rows, _, bias, _ in group)):
        return None
    # Preserve the per-layer preferred kernel family. If an individual
    # member would use ordinary dense fallback, do not fuse it speculatively.
    routes = []
    for weight, _, _, bias, _ in group:
        fused_first = prefer_fused_gguf(weight, x)
        if fused_first and fused_gguf_linear_candidate(weight, x, bias):
            routes.append("fused")
        elif can_use_llamacpp_cuda_linear(weight, x, bias):
            routes.append("llamacpp")
        elif fused_gguf_linear_candidate(weight, x, bias):
            routes.append("fused")
        else:
            return None
    if len(set(routes)) != 1:
        return None
    from backend.device_capability import gemm_index_geometry
    n, k = sum(widths), first.shape[1]
    m = x.numel() // k
    if not gemm_index_geometry(m, n, k):
        return None
    packed_bytes = sum(rows.numel() for _, rows, _, _, _ in group)
    bias_bytes = n * x.element_size() if group[0][3] is not None else 0
    size = packed_bytes + bias_bytes
    output_bytes = m * n * x.element_size() * (2 if contiguous_outputs else 1)

    from backend.prefetch_runtime import (
        current_prefetch_session, remaining_workspace_budget, request_workspace_cap,
        retained_transfer_bytes,
    )
    from backend.quantization.layouts.activation_quantization import retained_activation_bytes
    from backend.sampling.invariant_cache import retained_invariant_bytes
    from backend.physical_vram import cuda_free_bytes

    def stamp_group():
        return tuple((id(layer), id(weight), storage.stamp.version, storage.stamp.signature, storage.metadata,
                      None if bias_stamp is None else (id(bias), bias_stamp.version, bias_stamp.signature))
                     for layer, (weight, _, storage, bias, bias_stamp) in zip(layers, group))

    def unchanged():
        return all(layer.weight is weight and storage.matches(weight)
                   and layer.bias is bias and (bias_stamp is None or bias_stamp.matches(
                       bias, bias.data if type(bias) is ParameterGGUF else bias))
                   for layer, (weight, _, storage, bias, bias_stamp) in zip(layers, group))

    session = current_prefetch_session()
    cache = session.packed_projections if session is not None else None
    key = ("gguf", tuple(id(layer) for layer in layers), x.device, x.dtype,
           torch.cuda.current_stream(x.device).cuda_stream)
    stamp = stamp_group()
    cached = cache.get(key, stamp) if cache is not None and not cache.blocked else None
    capacity = request_workspace_cap()
    allowance = remaining_workspace_budget(capacity, retained_transfer_bytes(),
                                           retained_activation_bytes(), retained_invariant_bytes())
    free = cuda_free_bytes(x.device)
    # Native bindings may need activation scratch. Charge that as well as
    # both output representations and the packed destination.
    scratch = max(64 * 1024**2, x.numel() * x.element_size() * 2)
    if (free < output_bytes + scratch + (0 if cached is not None else size) + 384 * 1024**2
            or cached is None and size > allowance):
        return None
    if cached is not None:
        raw, bias = cached
    else:
        raw = torch.empty((n, group[0][1].shape[1]), device=x.device, dtype=torch.uint8)
        bias = None if group[0][3] is None else torch.empty(n, device=x.device, dtype=x.dtype)
        offset = 0
        for width, (_, rows, _, _, bias_stamp) in zip(widths, group):
            # Blocking copies keep original mmap/pin ownership unchanged.
            raw[offset:offset + width].copy_(rows)
            if bias is not None:
                bias[offset:offset + width].copy_(bias_stamp.raw)
            offset += width
    weight = first.copy_with_data(raw)
    weight.real_shape = torch.Size((n, k))
    weight.is_largest_weight = False
    with record_region("forge::gguf_packed_projection_group"):
        result = (try_llamacpp_cuda_linear(weight, x, bias) if routes[0] == "llamacpp"
                  else try_fused_gguf_linear(weight, x, bias))
    if result is None:
        return None
    if tuple(result.shape) != (*x.shape[:-1], n) or result.dtype != x.dtype:
        raise RuntimeError("Unexpected GGUF packed projection output contract")
    if (cache is not None and cached is None and not cache.blocked and unchanged()
            and cache.bytes + size <= capacity // 4):
        cache.remember(key, stamp, (tuple(layers), group), (raw, bias), size, allowance)
    parts = result.split(widths, dim=-1)
    return tuple(part.contiguous() for part in parts) if contiguous_outputs else parts


def try_gguf_projection_group(x, layers, *, equal_width=False, contiguous_outputs=False):
    from backend.batch_runtime import optional_failed
    if optional_failed("gguf_projection_group"):
        return None
    try:
        return _gguf_projection_group(x, layers, equal_width=equal_width,
                                      contiguous_outputs=contiguous_outputs)
    except RuntimeError as error:
        if not gguf_allocation_oom(error):
            raise
    # All partial allocations are unwound before the ordinary projection.
    from backend.prefetch_runtime import current_prefetch_session
    session = current_prefetch_session()
    if session is not None:
        session.failed_optional_features.add("gguf_projection_group")
    memory_management.soft_empty_cache(force=True)
    return None


def _reused_gguf_dense(layer, x):
    """Keep only small successful dense fallbacks in the existing request pool."""
    from backend.prefetch_runtime import current_prefetch_session, request_workspace_cap
    session = current_prefetch_session()
    if session is None or session.packed_projections.blocked:
        return None
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (not single_gpu_flag("experimental_memory_optimizations")
            or type(x) is not torch.Tensor or not x.is_cuda
            or x.dtype not in (torch.float16, torch.bfloat16) or x.ndim < 2):
        return None
    source = layer.weight
    if (type(source) is not ParameterGGUF or source.device.type != "cpu"
            or source.baked or source.computation_dtype != x.dtype
            or len(source.shape) != 2 or source.shape[1] != x.shape[-1]
            or not cuda_inference_context(x.device)):
        return None
    n, k = source.shape
    size = n * k * x.element_size()
    if layer.bias is not None:
        size += n * x.element_size()
    capacity = request_workspace_cap()
    if size <= 0 or size > min(32 * 1024**2, capacity // 4):
        return None
    from backend.operations import native_gguf_linear, weights_manual_cast, main_stream_worker
    from backend.weight_prefetch import has_prefetched_weights
    if (not native_gguf_linear(layer) or getattr(layer, "_aimdo_entry", None) is not None
            or has_prefetched_weights((layer,)) or _packed_k_rows(source) is None):
        return None
    from backend.gguf_stage_storage import gguf_stage_storage
    from backend.packed_weight_identity import TransferSource
    storage = gguf_stage_storage(source)
    if storage is None:
        return None
    bias = layer.bias
    bias_stamp = None
    if bias is not None:
        if (type(bias) not in (torch.Tensor, torch.nn.Parameter, ParameterGGUF)
                or getattr(bias, "gguf_cls", None) is not None or bias.device.type != "cpu"
                or bias.dtype != x.dtype or tuple(bias.shape) != (n,)):
            return None
        raw_bias = bias.data if type(bias) is ParameterGGUF else bias
        if not raw_bias.is_contiguous() or tuple(raw_bias.shape) != (n,):
            return None
        try:
            bias_stamp = TransferSource(bias, raw_bias)
        except RuntimeError as error:
            if fatal_cuda_error(error):
                raise
            return None
    stamp = (id(source), storage.stamp.version, storage.stamp.signature, storage.metadata,
             None if bias_stamp is None else (id(bias), bias_stamp.version, bias_stamp.signature))
    cache = session.packed_projections
    key = ("gguf_dense", id(layer), x.device, x.dtype,
           torch.cuda.current_stream(x.device).cuda_stream)
    cached = cache.get(key, stamp)
    from backend.physical_vram import cuda_free_bytes
    output_bytes = x.numel() // k * n * x.element_size()
    free = cuda_free_bytes(x.device)
    if cached is not None:
        if free >= output_bytes + 384 * 1024**2:
            with record_region("forge::gguf_dense_content_hit"):
                return torch.nn.functional.linear(x, *cached)
        return None
    from backend.prefetch_runtime import remaining_workspace_budget, retained_transfer_bytes
    from backend.quantization.layouts.activation_quantization import retained_activation_bytes
    from backend.sampling.invariant_cache import retained_invariant_bytes
    allowance = remaining_workspace_budget(capacity, retained_transfer_bytes(),
                                           retained_activation_bytes(), retained_invariant_bytes())
    if (cache.bytes + size > capacity // 4 or size > allowance // 2
            or free < 4 * size + output_bytes + 384 * 1024**2
            or memory_management.host_pressure_level()):
        return None
    from backend.args import args
    decode = (lambda weight: dequantize_tensor(weight, input=x)) if args.enable_triton_backend else dequantize_tensor
    weight, cast_bias, signal = weights_manual_cast(layer, x, weight_fn=decode, skip_bias_dtype=True)
    with main_stream_worker(weight, cast_bias, signal):
        if (type(weight) is not torch.Tensor or tuple(weight.shape) != (n, k)
                or weight.device != x.device or weight.dtype != x.dtype or not weight.is_contiguous()):
            return None
        raw_cast_bias = cast_bias.data if type(cast_bias) is ParameterGGUF else cast_bias
        if raw_cast_bias is not None and (
                type(raw_cast_bias) not in (torch.Tensor, torch.nn.Parameter)
                or raw_cast_bias.dtype != x.dtype or raw_cast_bias.device != x.device
                or tuple(raw_cast_bias.shape) != (n,) or not raw_cast_bias.is_contiguous()):
            return None
        output = torch.nn.functional.linear(x, weight, cast_bias)
        if (layer.weight is source and storage.matches(source) and layer.bias is bias
                and (bias_stamp is None or bias_stamp.matches(
                    bias, bias.data if type(bias) is ParameterGGUF else bias))):
            # The bias may have been allocated on an offload stream.
            # Later cache hits consume both operands on this same stream.
            consumer = torch.cuda.current_stream(x.device)
            try:
                weight.record_stream(consumer)
                if raw_cast_bias is not None:
                    raw_cast_bias.record_stream(consumer)
            except BaseException as error:
                from backend.transfer_ownership import quarantine
                quarantine((weight, raw_cast_bias, signal, consumer), error,
                           "GGUF dense reuse consumer ownership")
            cache.remember(key, stamp, (layer, storage, bias_stamp),
                           (weight, raw_cast_bias), size, allowance)
        return output


def try_reused_gguf_dense(layer, x):
    from backend.batch_runtime import optional_failed, batch_guard_active
    if batch_guard_active() or optional_failed("gguf_dense_reuse"):
        return None
    try:
        return _reused_gguf_dense(layer, x)
    except RuntimeError as error:
        if not gguf_allocation_oom(error):
            raise
    from backend.prefetch_runtime import current_prefetch_session
    session = current_prefetch_session()
    if session is not None:
        session.packed_projections.clear()
        session.failed_optional_features.add("gguf_dense_reuse")
    memory_management.soft_empty_cache(force=True)
    return None
