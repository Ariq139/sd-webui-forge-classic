"""Experimental packed GEMMs for SM86/SM89; no dense weight or INT32 output."""
import logging
from collections import OrderedDict
from functools import lru_cache

import torch

logger = logging.getLogger(__name__)
_FAILED = OrderedDict()

try:
    import triton
    import triton.language as tl
except (ImportError, OSError):
    triton = None


def gguf_block_bytes(qtype, baked):
    return {"Q2_K": 84, "Q3_K": 110, "Q4_K": 160 if baked else 144,
            "Q5_K": 176, "Q6_K": 210, "Q4_0": 18, "Q8_0": 34}.get(qtype)


def gguf_block_size(qtype):
    return 32 if qtype in ("Q4_0", "Q8_0") else 256


def packed_geometry(qtype, baked, n, k, packed_bytes):
    size = gguf_block_bytes(qtype, baked)
    block = gguf_block_size(qtype)
    return (size is not None and n > 0 and n % 32 == 0 and 0 < k <= 65536
            and k % max(block, 64) == 0 and n <= 262144 and packed_bytes == n * (k // block) * size)


@lru_cache(maxsize=16)
def supported_device(device):
    return (triton is not None and device.type == "cuda" and torch.version.cuda is not None
            and not torch.version.hip and torch.cuda.get_device_capability(device) in ((8, 6), (8, 9)))


def launch_allowed(x):
    return (type(x) is torch.Tensor and x.is_cuda and supported_device(x.device)
            and x.is_contiguous() and not x.requires_grad and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled(x.device.type) and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing())


def _launch(route, fn):
    if route in _FAILED:
        return None
    try:
        return fn()
    except Exception as error:
        # Only compilation/resource admission failures may decline. Do not
        # hide OOM, asynchronous device faults or unexpected kernel errors.
        from backend.kernels.fusion.fused_pointwise import _device_failure
        if _device_failure(error):
            raise
        name = type(error).__name__
        if not (isinstance(error, (ImportError, OSError))
                or type(error).__module__.startswith("triton.")
                and name in ("CompilationError", "CompileTimeAssertionFailure", "OutOfResources")):
            raise
        _FAILED[route] = str(error)
        if len(_FAILED) > 64:
            _FAILED.popitem(last=False)
        logger.warning("Packed GEMM unavailable for %s: %s", route, error)
        return None


if triton is not None:
    @triton.jit
    def _decode_k_tile(base, local, QTYPE: tl.constexpr, BAKED: tl.constexpr,
                       DTYPE: tl.constexpr):
        # Match the existing Forge K-quant decoder's intermediate rounding.
        if QTYPE == "Q4_0" or QTYPE == "Q8_0":
            if BAKED:
                d = tl.load(base.to(tl.pointer_type(DTYPE))).to(tl.float32)
            else:
                d = tl.load(base.to(tl.pointer_type(tl.float16))).to(DTYPE).to(tl.float32)
            if QTYPE == "Q8_0":
                code = tl.load(base + 2 + local).to(tl.int8).to(tl.float32)
            elif BAKED:
                byte = tl.load(base + 2 + local // 2)
                code = ((byte >> (local % 2 * 4)) & 15).to(tl.float32) - 8
            else:
                byte = tl.load(base + 2 + local % 16)
                code = ((byte >> (local // 16 * 4)) & 15).to(tl.float32) - 8
            w = d * code
        elif QTYPE == "Q2_K":
            group = local // 16
            d = tl.load((base + 80).to(tl.pointer_type(tl.float16))).to(DTYPE).to(tl.float32)
            dm = tl.load((base + 82).to(tl.pointer_type(tl.float16))).to(DTYPE).to(tl.float32)
            scale = tl.load(base + group)
            dl = (d * (scale & 15).to(tl.float32)).to(DTYPE).to(tl.float32)
            ml = (dm * (scale >> 4).to(tl.float32)).to(DTYPE).to(tl.float32)
            q = (tl.load(base + 16 + local // 128 * 32 + local % 32)
                 >> (local // 32 % 4 * 2)) & 3
            w = (dl * q.to(tl.float32)).to(DTYPE).to(tl.float32) - ml
        elif QTYPE == "Q3_K":
            group = local // 16
            d = tl.load((base + 108).to(tl.pointer_type(tl.float16))).to(DTYPE).to(tl.float32)
            lo = (tl.load(base + 96 + group % 8) >> (group // 8 * 4)) & 15
            hi = (tl.load(base + 104 + group % 4) >> (group // 4 * 2)) & 3
            scale = (lo.to(tl.int32) | (hi.to(tl.int32) << 4)) - 32
            scaled = (d * scale.to(tl.float32)).to(DTYPE).to(tl.float32)
            qs = tl.load(base + 32 + local // 128 * 32 + local % 32)
            ql = (qs >> (local // 32 % 4 * 2)) & 3
            qh = ((tl.load(base + local % 32) >> (local // 32)) & 1) ^ 1
            w = scaled * (ql.to(tl.int32) - (qh.to(tl.int32) << 2)).to(tl.float32)
        elif QTYPE == "Q4_K" and BAKED:
            group = local // 32
            d = tl.load((base + group * 2).to(tl.pointer_type(DTYPE))).to(tl.float32)
            dm = tl.load((base + 16 + group * 2).to(tl.pointer_type(DTYPE))).to(tl.float32)
            q = (tl.load(base + 32 + local // 2) >> (local % 2 * 4)) & 15
            w = (d * q.to(tl.float32)).to(DTYPE).to(tl.float32) - dm
        elif QTYPE == "Q4_K" or QTYPE == "Q5_K":
            d = tl.load(base.to(tl.pointer_type(tl.float16))).to(DTYPE).to(tl.float32)
            dm = tl.load((base + 2).to(tl.pointer_type(tl.float16))).to(DTYPE).to(tl.float32)
            group = local // 32
            within = local % 32
            if QTYPE == "Q4_K":
                byte = tl.load(base + 16 + group // 2 * 32 + within)
                q = (byte >> (group % 2 * 4)) & 15
            else:
                byte = tl.load(base + 48 + group // 2 * 32 + within)
                high = tl.load(base + 16 + within)
                q = ((byte >> (group % 2 * 4)) & 15) | (((high >> group) & 1) << 4)
            si = group % 4
            slo = tl.load(base + 4 + si)
            mlo = tl.load(base + 8 + si)
            shi = tl.load(base + 12 + si)
            scale = tl.where(group < 4, slo & 63, (shi & 15) | ((slo >> 2) & 48))
            minimum = tl.where(group < 4, mlo & 63, (shi >> 4) | ((mlo >> 2) & 48))
            scaled = (d * scale.to(tl.float32)).to(DTYPE).to(tl.float32)
            mins = (dm * minimum.to(tl.float32)).to(DTYPE).to(tl.float32)
            w = (scaled * q.to(tl.float32)).to(DTYPE).to(tl.float32) - mins
        else:  # Q6_K, admitted by the Python wrapper
            d = tl.load((base + 208).to(tl.pointer_type(tl.float16))).to(DTYPE).to(tl.float32)
            group = local // 32 % 4
            within = local % 32
            ql = tl.load(base + local // 128 * 64 + group % 2 * 32 + within)
            qh = tl.load(base + 128 + local // 128 * 32 + within)
            q = ((ql >> (group // 2 * 4)) & 15) | (((qh >> (group * 2)) & 3) << 4)
            scale = tl.load(base + 192 + local // 16).to(tl.int8)
            scaled = (d * scale.to(tl.float32)).to(DTYPE).to(tl.float32)
            w = scaled * (q.to(tl.float32) - 32)
        return w.to(DTYPE)


    @triton.jit(do_not_specialize=["M"])
    def _gguf_gemm(X, W, B, Y, M, N: tl.constexpr, K: tl.constexpr,
                   QTYPE: tl.constexpr, BAKED: tl.constexpr, SIZE: tl.constexpr,
                   BLOCK: tl.constexpr, HAS_BIAS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                   BK: tl.constexpr):
        rm = tl.program_id(0) * BM + tl.arange(0, BM)
        rn = tl.program_id(1) * BN + tl.arange(0, BN)
        r = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), tl.float32)
        for block in range(K // BK):
            rk = block * BK + r
            a = tl.load(X + rm[:, None] * K + rk[None, :], rm[:, None] < M, 0)
            offsets = (rn[None, :].to(tl.int64) * (K // BLOCK) + rk[:, None] // BLOCK) * SIZE
            b = _decode_k_tile(W + offsets, rk[:, None] % BLOCK, QTYPE, BAKED, X.dtype.element_ty)
            acc = tl.dot(a, b, acc)
        if HAS_BIAS:
            acc += tl.load(B + rn)[None, :].to(tl.float32)
        tl.store(Y + rm[:, None] * N + rn[None, :], acc.to(Y.dtype.element_ty), rm[:, None] < M)


    @triton.jit(do_not_specialize=["M"])
    def _int8_gemm(Q, W, RS, WS, B, Y, M, N: tl.constexpr, K: tl.constexpr,
                   PER_CHANNEL: tl.constexpr, HAS_BIAS: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        rm = tl.program_id(0) * BM + tl.arange(0, BM)
        rn = tl.program_id(1) * BN + tl.arange(0, BN)
        r = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), tl.int32)
        for block in range(K // BK):
            rk = block * BK + r
            a = tl.load(Q + rm[:, None] * K + rk[None, :], rm[:, None] < M, 0)
            # W remains in native [N,K] row-major storage.
            w = tl.load(W + rn[None, :] * K + rk[:, None])
            acc = tl.dot(a, w, acc, out_dtype=tl.int32)
        row = tl.load(RS + rm, rm < M, 0).to(tl.float32)
        if PER_CHANNEL:
            scale = tl.load(WS + rn).to(tl.float32)
        else:
            scale = tl.full((BN,), 1.0, tl.float32) * tl.load(WS).to(tl.float32)
        y = (acc.to(tl.float32) * (row[:, None] * scale[None, :])).to(Y.dtype.element_ty)
        # The pinned eager path rounds the dequantized product before bias.
        if HAS_BIAS:
            y = (y.to(tl.float32) + tl.load(B + rn)[None, :].to(tl.float32)).to(Y.dtype.element_ty)
        tl.store(Y + rm[:, None] * N + rn[None, :], y, rm[:, None] < M)


def try_gguf_gemm(x, raw, shape, qtype, baked, bias=None):
    if (not launch_allowed(x) or x.ndim < 2 or x.dtype not in (torch.float16, torch.bfloat16)
            or len(shape) != 2 or type(raw) is not torch.Tensor
            or raw.device != x.device or raw.dtype != torch.uint8 or not raw.is_contiguous()
            or raw.data_ptr() % 2 or x.shape[-1] != shape[1]
            or not packed_geometry(qtype, baked, *shape, raw.numel())):
        return None
    n, k = shape
    m = x.numel() // k
    if (not 0 < m <= 8192 or m * n >= 2**31 or bias is not None and
            (type(bias) not in (torch.Tensor, torch.nn.Parameter) or bias.device != x.device
             or bias.dtype != x.dtype or tuple(bias.shape) != (n,) or not bias.is_contiguous())):
        return None
    route = ("gguf", x.device, x.dtype, n, k, qtype, baked, bias is not None)

    def run():
        out = torch.empty((*x.shape[:-1], n), device=x.device, dtype=x.dtype)
        with torch.cuda.device(x.device):
            _gguf_gemm[(triton.cdiv(m, 32), n // 32)](
                x, raw, x if bias is None else bias, out, m, n, k,
                qtype, baked, gguf_block_bytes(qtype, baked), gguf_block_size(qtype), bias is not None,
                32, 32, 64, num_warps=4, num_stages=2, enable_fp_fusion=False)
        return out

    return _launch(route, run)


def try_int8_gemm(source, q, weight, row_scale, weight_scale, bias=None):
    if (not launch_allowed(source) or source.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or source.ndim < 2 or q.ndim != 2 or weight.ndim != 2
            or any(type(t) is not torch.Tensor or t.device != source.device or not t.is_contiguous()
                   for t in (q, weight, row_scale, weight_scale))
            or q.dtype != torch.int8 or weight.dtype != torch.int8
            or row_scale.dtype != torch.float32 or weight_scale.dtype != torch.float32):
        return None
    m, k = q.shape
    n, wk = weight.shape
    if (not 0 < m <= 8192 or not 0 < k <= 65536 or k % 64 or not 0 < n <= 262144 or n % 32
            or m * n >= 2**31 or n * k >= 2**31
            or wk != k or source.shape[-1] != k or source.numel() != m * k
            or row_scale.numel() != m or weight_scale.numel() not in (1, n)
            or bias is not None and (type(bias) not in (torch.Tensor, torch.nn.Parameter)
                or bias.device != source.device or bias.dtype != source.dtype
                or tuple(bias.shape) != (n,) or not bias.is_contiguous())):
        return None
    route = ("int8", source.device, source.dtype, n, k, weight_scale.numel() != 1, bias is not None)

    def run():
        out = torch.empty((*source.shape[:-1], n), device=source.device, dtype=source.dtype)
        with torch.cuda.device(source.device):
            _int8_gemm[(triton.cdiv(m, 32), n // 32)](
                q, weight, row_scale, weight_scale, source if bias is None else bias, out,
                m, n, k, weight_scale.numel() != 1, bias is not None,
                32, 32, 64, num_warps=4, num_stages=3, enable_fp_fusion=False)
        return out

    return _launch(route, run)
