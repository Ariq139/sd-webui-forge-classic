"""Optional SM86 tiled row kernel: norm/rotation directly into joint QKV."""
import torch
import triton
import triton.language as tl
from triton.compiler.errors import CompilationError


@triton.jit
def _load_pair(T, I, b, h, t, d, valid, LT: tl.constexpr, TS: tl.constexpr, IS: tl.constexpr):
    a = tl.load(T + b * TS[0] + h * TS[1] + t * TS[2] + d * TS[3],
                mask = valid & (t < LT), other=0)
    z = tl.load(I + b * IS[0] + h * IS[1] + (t - LT) * IS[2] + d * IS[3],
                mask = valid & (t >= LT), other=0)
    return tl.where(t < LT, a, z)


@triton.jit
def _norm_rope(T, I, TW, IW, P, OUT, row, b, h, t, valid,
               LT: tl.constexpr, D: tl.constexpr, TS: tl.constexpr, IS: tl.constexpr,
               PS: tl.constexpr, TE: tl.constexpr, IE: tl.constexpr):
    p = tl.arange(0, D // 2)[None, :]
    d0, d1 = 2 * p, 2 * p + 1
    a = _load_pair(T, I, b, h, t, d0, valid, LT, TS, IS).to(tl.float32)
    z = _load_pair(T, I, b, h, t, d1, valid, LT, TS, IS).to(tl.float32)
    ms = tl.sum(a * a + z * z, axis=1)[:, None] / D
    inv = tl.rsqrt(ms + tl.where(t < LT, TE, IE))
    w0 = tl.where(t < LT, tl.load(TW + d0), tl.load(IW + d0)).to(tl.float32)
    w1 = tl.where(t < LT, tl.load(TW + d1), tl.load(IW + d1)).to(tl.float32)
    # Preserve the intermediate cast of the ordinary per-head RMSNorm.
    a = (a * inv * w0).to(T.dtype.element_ty).to(tl.float32)
    z = (z * inv * w1).to(T.dtype.element_ty).to(tl.float32)
    m = P + b * PS[0] + t * PS[2] + p * PS[3]
    p00 = tl.load(m, mask=valid, other=0)
    p01 = tl.load(m + PS[5], mask=valid, other=0)
    p10 = tl.load(m + PS[4], mask=valid, other=0)
    p11 = tl.load(m + PS[4] + PS[5], mask=valid, other=0)
    tl.store(OUT + row * D + d0, tl.fma(p01, z, p00 * a), mask=valid)
    tl.store(OUT + row * D + d1, tl.fma(p11, z, p10 * a), mask=valid)


@triton.jit
def _assemble(TQ, TK, TV, IQ, IK, IV, TQW, TKW, IQW, IKW, P, OUT,
              B: tl.constexpr, H: tl.constexpr, LT: tl.constexpr, LI: tl.constexpr, D: tl.constexpr,
              TQS: tl.constexpr, TKS: tl.constexpr, TVS: tl.constexpr,
              IQS: tl.constexpr, IKS: tl.constexpr, IVS: tl.constexpr, PS: tl.constexpr,
              TQE: tl.constexpr, TKE: tl.constexpr, IQE: tl.constexpr, IKE: tl.constexpr, R: tl.constexpr):
    L: tl.constexpr = LT + LI
    N: tl.constexpr = B * H * L
    row = (tl.program_id(0) * R + tl.arange(0, R))[:, None]
    t = row % L
    h = (row // L) % H
    b = row // (L * H)
    valid = row < N
    plane = tl.program_id(1)
    dst = OUT + plane * N * D
    if plane == 0:
        _norm_rope(TQ, IQ, TQW, IQW, P, dst, row, b, h, t, valid, LT, D, TQS, IQS, PS, TQE, IQE)
    elif plane == 1:
        _norm_rope(TK, IK, TKW, IKW, P, dst, row, b, h, t, valid, LT, D, TKS, IKS, PS, TKE, IKE)
    else:
        d = tl.arange(0, D)[None, :]
        value = _load_pair(TV, IV, b, h, t, d, valid, LT, TVS, IVS)
        tl.store(dst + row * D + d, value, mask=valid)


_FAILED = set()


def launch(text, image, pe, scales, eps, geometry):
    b, h, lt, li, d = geometry
    x = text[0]
    strides = tuple(tuple(t.stride()) for t in (*text, *image))
    ps = (0 if pe.shape[0] == 1 else pe.stride(0), *pe.stride()[1:])
    key = (x.device, x.dtype, geometry, strides, ps, tuple(eps))
    if key in _FAILED:
        return None
    try:
        out = torch.empty((3, b, h, lt + li, d), dtype=x.dtype, device=x.device)
    except torch.cuda.OutOfMemoryError:
        return None
    rows = 8 if d <= 64 else 4
    try:
        with torch.cuda.device(x.device):
            _assemble[(triton.cdiv(b * h * (lt + li), rows), 3)](
                *text, *image, *scales, pe, out, *geometry, *strides, ps, *eps, rows,
                num_warps = 4, enable_fp_fusion=False)
    except CompilationError:
        if len(_FAILED) >= 32:
            _FAILED.clear()
        _FAILED.add(key)
        return None
    return tuple(out.unbind(0))
