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
_FAILED = set()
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


def launch(x, qdata, scale, bias):
    if (type(x) is not torch.Tensor or not x.is_cuda or x.dtype != torch.float32
            or not x.is_contiguous() or x.requires_grad
            or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()):
        return None
    n, k = qdata.shape
    m = x.numel() // k
    if not (0 < m <= 2048 and k % 32 == 0 and n >= 64):
        return None
    capability = torch.cuda.get_device_capability(x.device)
    tile = weight_only_tile(m, n, k, capability)
    key = (x.device, capability, m, n, k, scale.numel() == 1, bias is not None,
           torch.get_float32_matmul_precision(), bool(torch.backends.cuda.matmul.allow_tf32), tile)
    if key in _FAILED:
        return None
    stamp, tensors = _validated_key(key, qdata, scale, bias)
    try:
        out = x.new_empty((m, n))
        with phase("kernel/Krea weight-only dispatch"):
            bm, bn, bk = tile
            _weight_only[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
                x, qdata, scale, bias if bias is not None else scale, out,
                m, n, k, scale.numel() == 1, bias is not None,
                bm, bn, bk, num_warps = 4, enable_fp_fusion=False)
    except (CompilationError, OutOfResources, torch.cuda.OutOfMemoryError):
        # Optional kernel must never turn its own allocation failure into a
        # failed generation; the caller can run its ordinary native path.
        _FAILED.add(key)
        return None
    if not _validated_hit(stamp, tensors):
        # New weight owners/versions must requalify even with identical shape.
        with phase("kernel/Krea weight-only validation"):
            valid = sampled_weight_matches(out, x, qdata, scale, bias)
        if not valid:
            _FAILED.add(key)
            return None
        if stamp is not None:
            _VALIDATED[stamp] = tuple(ref(t) for t in tensors)
            _VALIDATED.move_to_end(stamp)
            while len(_VALIDATED) > _MAX_VALIDATIONS:
                _VALIDATED.popitem(last=False)
    return out.reshape(*x.shape[:-1], n)
