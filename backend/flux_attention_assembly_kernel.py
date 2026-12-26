"""Single Triton launch copies text/image views into disjoint Q/K/V planes."""
import torch
import triton
import triton.language as tl
from triton.compiler.errors import CompilationError


@triton.jit
def _copy_plane(T, I, O, p, valid, b, h, t, d, TS: tl.constexpr, IS: tl.constexpr, LT: tl.constexpr):
    vt = tl.load(T + b * TS[0] + h * TS[1] + t * TS[2] + d * TS[3],
                 mask = valid & (t < LT), other=0)
    vi = tl.load(I + b * IS[0] + h * IS[1] + (t - LT) * IS[2] + d * IS[3],
                 mask = valid & (t >= LT), other=0)
    tl.store(O + p, tl.where(t < LT, vt, vi), mask=valid)


@triton.jit
def _assemble(TQ, TK, TV, IQ, IK, IV, OUT, B: tl.constexpr, H: tl.constexpr,
              LT: tl.constexpr, LI: tl.constexpr, D: tl.constexpr,
              TQS: tl.constexpr, TKS: tl.constexpr, TVS: tl.constexpr,
              IQS: tl.constexpr, IKS: tl.constexpr, IVS: tl.constexpr, BLOCK: tl.constexpr):
    L: tl.constexpr = LT + LI
    N: tl.constexpr = B * H * L * D
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    plane = tl.program_id(1)
    d = p % D
    t = (p // D) % L
    h = (p // (D * L)) % H
    b = p // (D * L * H)
    dst = OUT + plane * N
    if plane == 0:
        _copy_plane(TQ, IQ, dst, p, p < N, b, h, t, d, TQS, IQS, LT)
    elif plane == 1:
        _copy_plane(TK, IK, dst, p, p < N, b, h, t, d, TKS, IKS, LT)
    else:
        _copy_plane(TV, IV, dst, p, p < N, b, h, t, d, TVS, IVS, LT)


_FAILED = set()


def launch(text, image, geometry):
    b, h, lt, li, d = geometry
    x = text[0]
    strides = tuple(tuple(t.stride()) for t in (*text, *image))
    key = (x.device, x.dtype, geometry, strides)
    if key in _FAILED:
        return None
    try:
        out = torch.empty((3, b, h, lt + li, d), dtype=x.dtype, device=x.device)
    except torch.cuda.OutOfMemoryError:
        return None
    block = 1024
    try:
        with torch.cuda.device(x.device):
            _assemble[(triton.cdiv(b * h * (lt + li) * d, block), 3)](
                *text, *image, out, *geometry, *strides, block, num_warps=4)
    except CompilationError:
        if len(_FAILED) >= 32:
            _FAILED.clear()
        _FAILED.add(key)
        return None
    return tuple(out.unbind(0))
