"""Opt-in FP32-activation INT8-weight ConvRot matmul, no activation quantization.

The caller has already applied the original rotation. TF32x3 accumulation is
experimental; sampled output columns must agree with the ordinary FP32 path
before a geometry is admitted. Unsupported Triton versions fall back.
"""
import torch
import triton
import triton.language as tl
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources


@triton.jit
def _weight_only(A, Q, S, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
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


_VALIDATED = set()
_FAILED = set()


def launch(x, qdata, scale, bias):
    n, k = qdata.shape
    m = x.numel() // k
    if not (0 < m <= 2048 and k % 32 == 0 and n >= 64):
        return None
    key = (x.device, m, n, k, scale.numel() == 1, bias is not None,
           torch.get_float32_matmul_precision(), bool(torch.backends.cuda.matmul.allow_tf32))
    if key in _FAILED:
        return None
    out = x.new_empty((m, n))
    try:
        _weight_only[(triton.cdiv(m, 16), triton.cdiv(n, 64))](
            x, qdata, scale, bias if bias is not None else scale, out,
            m, n, k, scale.numel() == 1, bias is not None,
            16, 64, 32, num_warps=4, enable_fp_fusion=False)
    except (CompilationError, OutOfResources):
        _FAILED.add(key)
        return None
    if key not in _VALIDATED:
        # Sample the first and last output-column tiles for this geometry;
        # avoid reconstructing the full dense weight just for the check.
        for start in (0, n - 32):
            local = scale if scale.numel() == 1 else scale[start:start + 32]
            reference = torch.nn.functional.linear(x.reshape(m, k), qdata[start:start + 32].float()) * local
            if bias is not None:
                reference = reference + bias[start:start + 32]
            if not torch.allclose(out[:, start:start + 32], reference, rtol=3e-3, atol=3e-4):
                _FAILED.add(key)
                return None
        _VALIDATED.add(key)
    return out.reshape(*x.shape[:-1], n)
