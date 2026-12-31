"""Opt-in FP32-activation INT8-weight ConvRot matmul, no activation quantization.

The caller has already applied the original rotation. TF32x3 accumulation is
experimental; sampled output columns must agree with the ordinary FP32 path
before a geometry is admitted. Unsupported Triton versions fall back.
"""
from collections import OrderedDict
from weakref import ref

import torch
import triton
import triton.language as tl
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources

from backend.model_specific.krea.krea_weight_validation import sampled_weight_matches
from backend.quantization.packing.sm86_int8_policy import weight_only_tile
from backend.performance.preparation_timing import phase


@triton.jit(do_not_specialize=["M"])
def _weight_only(A, Q, S, B, Y, M, N: tl.constexpr, K: tl.constexpr,
                 SCALAR: tl.constexpr, HAS_BIAS: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for block in range(tl.cdiv(K, BK)):
        kk = block * BK + inner
        a = tl.load(A + row[:, None] * K + kk[None, :],
                    (row[:, None] < M) & (kk[None, :] < K), other=0)
        b = tl.load(Q + col[None, :] * K + kk[:, None],
                    (col[None, :] < N) & (kk[:, None] < K), other=0).to(tl.float32)
        acc = tl.dot(a, b, acc, input_precision="tf32x3")
    if SCALAR:
        s = tl.load(S)
    else:
        s = tl.load(S + col, col < N, other=0)[None, :]
    acc = acc * s
    if HAS_BIAS:
        acc = acc + tl.load(B + col, col < N, other=0)[None, :]
    tl.store(Y + row[:, None] * N + col[None, :], acc,
             (row[:, None] < M) & (col[None, :] < N))


# Successful numerical admission belongs to a specific versioned weight, not
# just a GEMM shape. Store weak references so no model or GPU tensor is kept
# alive across generations. Bounded metadata only; no extra weight copies.
_VALIDATED = OrderedDict()
_FAILED = OrderedDict()
_MAX_VALIDATIONS = 64


def _validated_key(kernel_key, qdata, scale, bias):
    tensors = (qdata, scale) if bias is None else (qdata, scale, bias)
    try:
        # Tensor.data replacement can change storage without incrementing
        # _version. Cover rebinding as well as genuine in-place edits.
        identities = tuple((id(t), t._version, t.untyped_storage().data_ptr(),
                            t.storage_offset(), tuple(t.shape), tuple(t.stride()),
                            t.dtype, t.device) for t in tensors)
    except (RuntimeError, AttributeError, TypeError):
        return None, tensors
    return (kernel_key, identities), tensors


def _validated_hit(stamp, tensors):
    if stamp is None:
        return False
    owners = _VALIDATED.get(stamp)
    if owners is None:
        return False
    if all(owner() is tensor for owner, tensor in zip(owners, tensors)):
        _VALIDATED.move_to_end(stamp)
        return True
    _VALIDATED.pop(stamp, None)
    return False


def _remember_failure(key):
    _FAILED[key] = None
    _FAILED.move_to_end(key)
    while len(_FAILED) > _MAX_VALIDATIONS:
        _FAILED.popitem(last=False)


def launch(x, qdata, scale, bias):
    if (type(x) is not torch.Tensor or not x.is_cuda or x.dtype != torch.float32
            or x.ndim < 2 or not x.is_contiguous() or x.requires_grad
            or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()):
        return None
    from backend.kernels.device_capability import triton_cuda_supported, gemm_index_geometry
    if (not triton_cuda_supported(x.device) or torch.is_grad_enabled()
            or torch.is_autocast_enabled(x.device.type)
            or type(qdata) is not torch.Tensor or qdata.ndim != 2
            or qdata.dtype != torch.int8 or qdata.device != x.device or not qdata.is_contiguous()
            or type(scale) is not torch.Tensor or scale.dtype != torch.float32
            or scale.device != x.device or not scale.is_contiguous()):
        return None
    n, k = qdata.shape
    if k <= 0 or k % 32 or n < 64 or x.shape[-1] != k or scale.numel() not in (1, n):
        return None
    if bias is not None and (bias.shape != (n,) or bias.device != x.device
                             or bias.dtype != x.dtype or not bias.is_contiguous()):
        return None
    m = x.numel() // k
    capability = torch.cuda.get_device_capability(x.device)
    tile = weight_only_tile(m, n, k, capability)
    if not gemm_index_geometry(m, n, k, bm=tile[0], bn=tile[1], masked_n=True):
        return None
    from backend.memory.pressure.physical_vram import cuda_free_bytes
    # Numerical validation reads two sampled output regions and all rows.
    if cuda_free_bytes(x.device) < 256 * 1024**2 + 4 * (m*n + 128*m + 32*k):
        return None
    key = (x.device, capability, m, n, k, scale.numel() == 1, bias is not None,
           torch.get_float32_matmul_precision(), bool(torch.backends.cuda.matmul.allow_tf32), tile)
    if key in _FAILED:
        return None
    stamp, tensors = _validated_key(key, qdata, scale, bias)
    if stamp is not None and ("validation", stamp) in _FAILED:
        return None
    try:
        out = x.new_empty((m, n))
        with phase("kernel/Krea weight-only dispatch"):
            bm, bn, bk = tile
            with torch.cuda.device(x.device):
                _weight_only[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
                    x, qdata, scale, bias if bias is not None else scale, out,
                    m, n, k, scale.numel() == 1, bias is not None,
                    bm, bn, bk, num_warps = 4, enable_fp_fusion=False)
    except (CompilationError, OutOfResources):
        _remember_failure(key)
        return None
    except torch.cuda.OutOfMemoryError as error:
        from backend.memory.recovery.memory_errors import is_device_allocation_oom
        if not is_device_allocation_oom(error, x.device):
            raise
        # Allocation pressure is transient, not a permanent kernel failure.
        return None
    if not _validated_hit(stamp, tensors):
        # New weight owners/versions must requalify even with identical shape.
        with phase("kernel/Krea weight-only validation"):
            valid = sampled_weight_matches(out, x, qdata, scale, bias)
        if not valid:
            if stamp is not None:
                _remember_failure(("validation", stamp))
            return None
        if stamp is not None:
            _VALIDATED[stamp] = tuple(ref(t) for t in tensors)
            _VALIDATED.move_to_end(stamp)
            while len(_VALIDATED) > _MAX_VALIDATIONS:
                _VALIDATED.popitem(last=False)
    return out.reshape(*x.shape[:-1], n)
