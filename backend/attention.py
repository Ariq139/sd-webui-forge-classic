# https://github.com/Comfy-Org/ComfyUI/blob/v0.7.0/comfy/ldm/modules/attention.py

import logging
import math
from functools import lru_cache, wraps

import torch
from einops import rearrange, repeat
from torch import einsum

from backend import memory_management, operations
from backend.args import args
from backend.logging import setup_logger
from backend.memory.recovery.memory_errors import memory_error_kind, is_device_allocation_oom

logger = logging.getLogger("attention")
setup_logger(logger)

SAGE2_ATTN = None
SAGE_VARLEN_ATTN = None
SAGE3_ATTN = None
FLASH_ATTN_VARLEN = None
FLASH_ATTN3_VARLEN = None
RADIAL_ATTN = None
IS_SAGE_1 = False
IS_SAGE_3 = False
_RADIAL_WARNING_EMITTED = False
_SAGE2_MASK_WARNING_EMITTED = False
_SAGE2_ACCEPTS_MASK = None

# Small attention workloads are dispatch-bound on the tested RTX 3060 Ti. Keep
# PyTorch SDPA eligible only when its fallback score matrix remains bounded.
_CK_INT8_SDPA_MAX_MACS = 1_500_000_000
_CK_INT8_SDPA_MAX_SCORE_ELEMENTS = 32_000_000


@lru_cache(maxsize=16)
def _cuda_compute_capability(device: torch.device) -> tuple[int, int]:
    """CUDA capability is fixed for a device during this process."""
    return torch.cuda.get_device_capability(device)


def _should_use_pytorch_for_ck_int8_attention(q, k, v, heads, mask, skip_reshape, kwargs):
    if (
        torch.version.cuda is None
        or not q.is_cuda
        or q.dtype not in (torch.float16, torch.bfloat16)
        or q.dtype != k.dtype
        or q.dtype != v.dtype
        or q.device != k.device
        or q.device != v.device
        or mask is not None
        or kwargs.get("enable_gqa", False)
        or not getattr(torch.backends.cuda, "flash_sdp_enabled", lambda: False)()
        or _cuda_compute_capability(q.device)[0] < 8
    ):
        return False

    if skip_reshape:
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            return False
        batch, query_heads, query_length, head_dim = q.shape
        if heads != query_heads or k.shape[0] != batch or k.shape[1] != query_heads or v.shape != k.shape:
            return False
        key_length = k.shape[2]
        if k.shape[-1] != head_dim:
            return False
    else:
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3 or heads <= 0:
            return False
        batch, query_length, query_width = q.shape
        if query_width % heads != 0 or k.shape[0] != batch or v.shape != k.shape or k.shape[-1] != query_width:
            return False
        query_heads = heads
        head_dim = query_width // heads
        key_length = k.shape[1]

    if query_length == 0 or key_length == 0:
        return False
    if head_dim > 256 or head_dim % 8 != 0:
        return False

    score_elements = batch * query_heads * query_length * key_length
    estimated_macs = score_elements * head_dim
    safe = (score_elements <= _CK_INT8_SDPA_MAX_SCORE_ELEMENTS
            and estimated_macs <= _CK_INT8_SDPA_MAX_MACS)
    if safe:
        # This decision is reached only from the selected CK attention
        # wrapper. The previous --use-ck-attention check made every offline
        # calibration rule unreachable.
        from backend.kernels.attention.attention_calibration import calibrated_sdpa
        selected = calibrated_sdpa(
            torch.__version__, _cuda_compute_capability(q.device), batch,
            query_heads, query_length, key_length, head_dim,
            str(q.dtype).removeprefix("torch."), skip_reshape,
            baseline_safe = safe)
        if selected is not None:
            return selected
    return safe


# region Wrap


def wrap_attn(func):

    @wraps(func)
    def wrapper(*args, **kwargs):
        transformer_options: dict = kwargs.get("transformer_options", {})
        if "optimized_attention_override" in transformer_options:
            optimized_attention_override = transformer_options["optimized_attention_override"]
            return optimized_attention_override(func, *args, **kwargs)
        return func(*args, **kwargs)

    return wrapper


# region Packages


if memory_management.xformers_enabled() or memory_management.xformers_enabled_vae():
    try:
        import mslk
        import mslk.attention.fmha

        xmea = mslk.attention.fmha.memory_efficient_attention
    except Exception:
        import xformers
        import xformers.ops

        xmea = xformers.ops.memory_efficient_attention

if memory_management.sage_enabled():
    import importlib.metadata

    IS_SAGE_3 = False

    if importlib.metadata.version("sageattention").startswith("1"):
        IS_SAGE_1 = True
        from sageattention import sageattn
    else:
        IS_SAGE_1 = False
        from functools import partial

        import sageattention

        SAGE2_ATTN = getattr(sageattention, "sageattn", None)
        SAGE_VARLEN_ATTN = getattr(sageattention, "sageattn_varlen", None)

        try:
            from spas_sage_attn import block_sparse_sage2_attn_cuda as RADIAL_ATTN
        except ImportError:
            pass

        try:
            from sageattention import sageattn_blackwell as SAGE3_ATTN
        except ImportError:
            try:
                from sageattn3 import sageattn3_blackwell as SAGE3_ATTN
            except ImportError:
                pass

        from backend.args import SageAttentionFuncs

        match args.sage_function:
            case SageAttentionFuncs.auto:
                sageattn = sageattention.sageattn
            case SageAttentionFuncs.fp16_triton:
                sageattn = sageattention.sageattn_qk_int8_pv_fp16_triton
            case SageAttentionFuncs.fp16_cuda:
                sageattn = partial(sageattention.sageattn_qk_int8_pv_fp16_cuda, pv_accum_dtype="fp32")
            case SageAttentionFuncs.fp8_cuda:
                sageattn = partial(sageattention.sageattn_qk_int8_pv_fp8_cuda, pv_accum_dtype="fp32+fp32")
            case SageAttentionFuncs.fp8_cuda_pp:
                sageattn = partial(sageattention.sageattn_qk_int8_pv_fp8_cuda, pv_accum_dtype="fp32+fp16")
            case SageAttentionFuncs.sageattn3:
                from sageattn3 import sageattn3_blackwell

                IS_SAGE_3 = True

                def sageattn(q, k, v, attn_mask=None, is_causal=False, tensor_layout="NHD"):
                    q, k, v = [x.transpose(1, 2) if tensor_layout == "NHD" else x for x in (q, k, v)]
                    out = sageattn3_blackwell(q, k, v, is_causal=is_causal, attn_mask=attn_mask)
                    return out.transpose(1, 2) if tensor_layout == "NHD" else out


if memory_management.flash_enabled():
    from flash_attn import flash_attn_func, flash_attn_varlen_func

    FLASH_ATTN_VARLEN = flash_attn_varlen_func
    try:
        import flash_attn_interface
        FLASH_ATTN3_VARLEN = getattr(flash_attn_interface, "flash_attn_varlen_func", None)
    except ImportError:
        pass

    @torch.library.custom_op("flash_attention::flash_attn", mutates_args=())
    def flash_attn_wrapper(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, dropout_p: float = 0.0, causal: bool = False) -> torch.Tensor:
        return flash_attn_func(q, k, v, dropout_p=dropout_p, causal=causal)

    @flash_attn_wrapper.register_fake
    def flash_attn_fake(q, k, v, dropout_p=0.0, causal=False):
        return q.new_empty(q.shape)


if memory_management.ck_enabled():
    from backend.quant_ops import ck

    def _comfy_kitchen_int8_inputs(q, k, v, heads, mask, skip_reshape, enable_gqa):
        dim_head = q.shape[-1] if skip_reshape else q.shape[-1] // heads
        b = q.shape[0]
        if not skip_reshape:
            q, k, v = _reshape_qkv_to_heads(q, k, v, b, heads, dim_head, enable_gqa, expand_kv=False)
            q, k, v = map(lambda t: t.transpose(1, 2), (q, k, v))

        if mask is not None:
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)

        return q, k, v, mask, b, dim_head

    @wrap_attn
    @torch.compiler.disable
    def attention_comfy_kitchen_int8(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        from backend.kernels.attention.ck_attention_policy import ck_int8_layout_supported, ck_causal_fallback_options
        from backend.performance import record_region
        # CK is approximate noncausal attention. Qwen-Image 2.1 passes a
        # separate causal *hint* together with an explicit segment mask; that
        # mask already encodes causality. Do not re-label it as Forge's strict
        # square/unmasked SDPA causal flag (which would raise on this input).
        causal, kwargs = ck_causal_fallback_options(kwargs, mask)
        if (causal or attn_precision is torch.float32
                or (q.dtype == torch.float32 and kwargs.get("low_precision_attention", True) is False)
                or not ck_int8_layout_supported(
                    q, k, v, heads, mask, skip_reshape, kwargs.get("enable_gqa", False))):
            with record_region("forge::ck_attention_semantic_fallback"):
                return attention_pytorch(
                    q, k, v, heads, mask = mask, attn_precision=attn_precision,
                    skip_reshape = skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
        if _should_use_pytorch_for_ck_int8_attention(q, k, v, heads, mask, skip_reshape, kwargs):
            with record_region("forge::ck_attention_short_sdpa"):
                return attention_pytorch(
                    q, k, v, heads, mask = mask, attn_precision=attn_precision,
                    skip_reshape = skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
        q, k, v, mask, b, dim_head = _comfy_kitchen_int8_inputs(
            q, k, v, heads, mask, skip_reshape, kwargs.get("enable_gqa", False))
        region = "forge::ck_attention_native_gqa" if q.shape[1] != k.shape[1] else "forge::ck_attention_int8"
        with record_region(region):
            out = ck.int8_attention(q, k, v, scale=kwargs.get("scale", None), attn_mask=mask)
        if not skip_output_reshape:
            out = out.transpose(1, 2).reshape(b, -1, heads * dim_head)
        return out


def get_attn_precision(attn_precision: torch.dtype, current_dtype: torch.dtype) -> torch.dtype:
    return memory_management.force_upcast_attention_dtype().get(current_dtype, attn_precision)


def exists(val) -> bool:
    return val is not None


def _heads_from_dim(tensor, dim_head):
    inner_dim = tensor.shape[-1]
    assert inner_dim % dim_head == 0
    return inner_dim // dim_head


def _reshape_qkv_to_heads(q, k, v, b, heads, dim_head, enable_gqa=False, expand_kv=True):
    q = q.unsqueeze(3).reshape(b, -1, heads, dim_head)
    if enable_gqa:
        key_heads = _heads_from_dim(k, dim_head)
        value_heads = _heads_from_dim(v, dim_head)
    else:
        key_heads = heads
        value_heads = heads
    k = k.unsqueeze(3).reshape(b, -1, key_heads, dim_head)
    v = v.unsqueeze(3).reshape(b, -1, value_heads, dim_head)
    if enable_gqa and expand_kv:
        k, v = operations.repeat_kv_for_gqa(k, v, heads, -2)
    return q, k, v


def _reshape_qkv_to_nhd(q, k, v, heads, skip_reshape):
    if skip_reshape:
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            return None
        q, k, v = (t.transpose(1, 2).contiguous() for t in (q, k, v))
    else:
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            return None
        b, _, inner_dim = q.shape
        if inner_dim % heads != 0:
            return None
        dim_head = inner_dim // heads
        q, k, v = (t.view(b, -1, heads, dim_head).contiguous() for t in (q, k, v))

    if q.shape[2] != k.shape[2] or q.shape[2] != v.shape[2] or q.shape[-1] != k.shape[-1] or q.shape[-1] != v.shape[-1]:
        return None
    return q, k, v


def _equal_attention_cu_seqlens(batch, sequence_length, device):
    return torch.arange(0, (batch + 1) * sequence_length, sequence_length, dtype=torch.int32, device=device)


def _attention_lengths(lengths, batch, maximum, device):
    if lengths is None:
        return torch.full((batch,), maximum, dtype=torch.int32, device=device)
    if not torch.is_tensor(lengths):
        lengths = torch.as_tensor(lengths, dtype=torch.int32, device=device)
    else:
        lengths = lengths.to(device=device, dtype=torch.int32)
    if lengths.numel() == 1 and batch != 1:
        lengths = lengths.expand(batch)
    if lengths.numel() != batch:
        raise ValueError(f"attention lengths must contain one value per batch item, got {lengths.numel()} for batch {batch}")
    if torch.any(lengths <= 0) or torch.any(lengths > maximum):
        raise ValueError(f"attention lengths must be in the range 1..{maximum}")
    return lengths.contiguous()


def _pack_attention_inputs(q, k, v, q_lens=None, k_lens=None):
    batch, query_length, _, _ = q.shape
    key_length = k.shape[1]
    q_lens = _attention_lengths(q_lens, batch, query_length, q.device)
    k_lens = _attention_lengths(k_lens, batch, key_length, k.device)
    q_positions = torch.arange(query_length, device=q.device).unsqueeze(0)
    k_positions = torch.arange(key_length, device=k.device).unsqueeze(0)
    q_packed = q[q_positions < q_lens.unsqueeze(1)]
    k_packed = k[k_positions < k_lens.unsqueeze(1)]
    v_packed = v[k_positions < k_lens.unsqueeze(1)]
    cu_q = torch.cat([torch.zeros(1, dtype=torch.int32, device=q.device), q_lens.cumsum(0, dtype=torch.int32)])
    cu_k = torch.cat([torch.zeros(1, dtype=torch.int32, device=k.device), k_lens.cumsum(0, dtype=torch.int32)])
    return q_packed, k_packed, v_packed, cu_q, cu_k, int(q_lens.max()), int(k_lens.max()), q_lens


def _unpack_attention_output(output, q_lens, batch, query_length):
    heads, dim_head = output.shape[-2:]
    result = torch.zeros((batch, query_length, heads, dim_head), dtype=output.dtype, device=output.device)
    positions = torch.arange(query_length, device=result.device).unsqueeze(0)
    result[positions < q_lens.to(device=result.device).unsqueeze(1)] = output
    return result


def _sage2_mask_support_reason(q, mask):
    global _SAGE2_ACCEPTS_MASK

    if mask is None:
        return None
    if not q.is_cuda:
        return "CUDA is unavailable"
    try:
        capability = torch.cuda.get_device_capability(q.device)
        if capability[0] < 8:
            return f"CUDA architecture sm_{capability[0]}{capability[1]} has no masked SageAttention path"
        if q.shape[-1] > 128:
            return f"head_dim {q.shape[-1]} is unsupported"
        if SAGE2_ATTN is None:
            return "SageAttention 2 is unavailable"
        if _SAGE2_ACCEPTS_MASK is None:
            import inspect

            parameters = inspect.signature(SAGE2_ATTN).parameters
            _SAGE2_ACCEPTS_MASK = "attn_mask" in parameters or any(
                parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
            )
        if not _SAGE2_ACCEPTS_MASK:
            return "installed SageAttention does not expose attn_mask"
    except (TypeError, ValueError):
        _SAGE2_ACCEPTS_MASK = False
        return "unable to inspect installed SageAttention mask support"
    return None


if memory_management.is_nvidia():
    SDP_BATCH_LIMIT = 2**15
else:
    SDP_BATCH_LIMIT = 2**31


# region Attentions


@wrap_attn
def attention_basic(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    attn_precision = get_attn_precision(attn_precision, q.dtype)

    if skip_reshape:
        b, _, _, dim_head = q.shape
    else:
        b, _, dim_head = q.shape
        dim_head //= heads

    scale = kwargs.get("scale", dim_head**-0.5)

    h = heads
    if skip_reshape:
        if kwargs.get("enable_gqa", False):
            k, v = operations.repeat_kv_for_gqa(k, v, q.shape[-3], -3)
        q, k, v = map(
            lambda t: t.reshape(b * heads, -1, dim_head),
            (q, k, v),
        )
    else:
        q, k, v = _reshape_qkv_to_heads(q, k, v, b, heads, dim_head, kwargs.get("enable_gqa", False))
        q, k, v = map(lambda t: t.permute(0, 2, 1, 3).reshape(b * heads, -1, dim_head).contiguous(), (q, k, v))

    if attn_precision == torch.float32:
        sim = einsum("b i d, b j d -> b i j", q.float(), k.float()) * scale
    else:
        sim = einsum("b i d, b j d -> b i j", q, k) * scale

    del q, k

    if exists(mask):
        if mask.dtype == torch.bool:
            mask = rearrange(mask, "b ... -> b (...)")
            max_neg_value = -torch.finfo(sim.dtype).max
            mask = repeat(mask, "b j -> (b h) () j", h=h)
            sim.masked_fill_(~mask, max_neg_value)
        else:
            if len(mask.shape) == 2:
                bs = 1
            else:
                bs = mask.shape[0]
            mask = mask.reshape(bs, -1, mask.shape[-2], mask.shape[-1]).expand(b, heads, -1, -1).reshape(-1, mask.shape[-2], mask.shape[-1])
            sim.add_(mask)

    sim = sim.softmax(dim=-1)

    out = einsum("b i j, b j d -> b i d", sim.to(v.dtype), v)

    if skip_output_reshape:
        out = out.unsqueeze(0).reshape(b, heads, -1, dim_head)
    else:
        out = out.unsqueeze(0).reshape(b, heads, -1, dim_head).permute(0, 2, 1, 3).reshape(b, -1, heads * dim_head)

    return out


@wrap_attn
@torch.compiler.disable
def attention_xformers(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    b = q.shape[0]
    dim_head = q.shape[-1]

    if torch.jit.is_tracing() or torch.jit.is_scripting():
        return attention_pytorch(q, k, v, heads, mask, attn_precision=attn_precision,
                                 skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

    original = (q, k, v, mask)
    if skip_reshape:
        q, k, v = map(
            lambda t: t.permute(0, 2, 1, 3),
            (q, k, v),
        )
    else:
        dim_head //= heads
        q, k, v = map(
            lambda t: t.reshape(b, -1, heads, dim_head),
            (q, k, v),
        )

    if mask is not None:
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        pad = 8 - mask.shape[-1] % 8
        mask_out = torch.empty([mask.shape[0], mask.shape[1], q.shape[1], mask.shape[-1] + pad], dtype=q.dtype, device=q.device)
        mask_out[..., : mask.shape[-1]] = mask
        mask = mask_out[..., : mask.shape[-1]]
        mask = mask.expand(b, heads, -1, -1)

    try:
        out = xmea(q, k, v, attn_bias=mask)
        _fallback = False
    except Exception as e:
        if memory_error_kind(e) in ("fatal", "host"):
            raise
        if "(too new)" in str(e):
            logger.warning("xformers does not work on RTX 50s")
        else:
            logger.error(f"Error running xformers: {e}")
        _fallback = True

    if _fallback:
        # The xformers layout/padded mask are not the original SDPA contract.
        q, k, v, mask = original
        return attention_pytorch(q, k, v, heads, mask=mask, attn_precision=attn_precision,
                                 skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

    if skip_output_reshape:
        out = out.permute(0, 2, 1, 3)
    else:
        out = out.reshape(b, -1, heads * dim_head)

    return out


@wrap_attn
def attention_pytorch(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    output_dtype = v.dtype
    q, k, v = operations.match_attention_dtypes(q, k, v)

    if skip_reshape:
        b, _, _, dim_head = q.shape
    else:
        b, _, dim_head = q.shape
        dim_head //= heads
        q, k, v = _reshape_qkv_to_heads(q, k, v, b, heads, dim_head, kwargs.get("enable_gqa", False), expand_kv=False)
        q, k, v = map(lambda t: t.transpose(1, 2), (q, k, v))

    if mask is not None:
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)

    causal = bool(kwargs.get("_forge_causal", False))
    if causal and (mask is not None or q.shape[-2] != k.shape[-2]):
        raise ValueError("Forge causal attention requires square, unmasked attention")
    sdpa_keys = ("scale", "enable_gqa")
    sdpa_extra = {k: v for k, v in kwargs.items() if k in sdpa_keys}

    if SDP_BATCH_LIMIT >= b:
        out = operations.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=causal, **sdpa_extra)
        if not skip_output_reshape:
            out = out.transpose(1, 2).reshape(b, -1, heads * dim_head)
    else:
        shape = (b, heads, q.shape[2], dim_head) if skip_output_reshape else (b, q.shape[2], heads * dim_head)
        out = torch.empty(shape, dtype=q.dtype, layout=q.layout, device=q.device)
        for i in range(0, b, SDP_BATCH_LIMIT):
            m = mask
            if mask is not None:
                if mask.shape[0] > 1:
                    m = mask[i : i + SDP_BATCH_LIMIT]

            part = operations.scaled_dot_product_attention(q[i : i + SDP_BATCH_LIMIT], k[i : i + SDP_BATCH_LIMIT], v[i : i + SDP_BATCH_LIMIT], attn_mask=m, dropout_p=0.0, is_causal=causal, **sdpa_extra)
            out[i : i + SDP_BATCH_LIMIT] = part if skip_output_reshape else part.transpose(1, 2).reshape(-1, q.shape[2], heads * dim_head)
            del part

    return out.to(output_dtype) if out.dtype != output_dtype else out


@wrap_attn
@torch.compiler.disable
def attention_sage(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    in_dtype = v.dtype
    sage_kernel = kwargs.pop("_sage_kernel", sageattn)
    q, k, v = operations.match_attention_dtypes(q, k, v)
    if torch.float32 in (q.dtype, k.dtype, v.dtype):
        q, k, v = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)

    if skip_reshape:
        b, _, _, dim_head = q.shape
        tensor_layout = "HND"
    else:
        b, _, dim_head = q.shape
        dim_head //= heads
        q, k, v = map(
            lambda t: t.view(b, -1, heads, dim_head),
            (q, k, v),
        )
        tensor_layout = "NHD"

    if mask is not None:
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)

    _fallback: bool = ((not IS_SAGE_1) and dim_head > 128) or (IS_SAGE_1 and (dim_head not in (64, 96, 128)))

    try:
        if not _fallback:
            out = sage_kernel(q, k, v, attn_mask=mask, is_causal=False, tensor_layout=tensor_layout).to(in_dtype)
    except Exception as e:
        if memory_error_kind(e) in ("fatal", "host"):
            raise
        logger.error(f"Error running sageattn: {e}")
        _fallback = True

    if _fallback:
        if tensor_layout == "NHD":
            q, k, v = map(
                lambda t: t.transpose(1, 2),
                (q, k, v),
            )
        return attention_pytorch(q, k, v, heads, mask=mask, skip_reshape=True, skip_output_reshape=skip_output_reshape, **kwargs)

    if tensor_layout == "HND":
        if not skip_output_reshape:
            out = out.transpose(1, 2).reshape(b, -1, heads * dim_head)
    else:
        if skip_output_reshape:
            out = out.transpose(1, 2)
        else:
            out = out.reshape(b, -1, heads * dim_head)

    return out


@wrap_attn
@torch.compiler.disable
def attention_sage_varlen(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    if SAGE_VARLEN_ATTN is None or mask is not None:
        return attention_sage(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

    original_q, original_k, original_v = q, k, v
    output_dtype = v.dtype
    q, k, v = operations.match_attention_dtypes(q, k, v)
    if torch.float32 in (q.dtype, k.dtype, v.dtype):
        q, k, v = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)

    qkv = _reshape_qkv_to_nhd(q, k, v, heads, skip_reshape)
    if qkv is None:
        return attention_sage(original_q, original_k, original_v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

    q, k, v = qkv
    batch, query_length, _, _ = q.shape
    key_length = k.shape[1]
    requested_q_lens = kwargs.pop("q_lens", None)
    requested_k_lens = kwargs.pop("k_lens", None)
    fallback_kwargs = dict(kwargs)
    fallback_kwargs.update(q_lens=requested_q_lens, k_lens=requested_k_lens)
    if requested_q_lens is None and requested_k_lens is None:
        q_packed = q.reshape(-1, q.shape[2], q.shape[3])
        k_packed = k.reshape(-1, k.shape[2], k.shape[3])
        v_packed = v.reshape(-1, v.shape[2], v.shape[3])
        cu_seqlens_q = _equal_attention_cu_seqlens(batch, query_length, q.device)
        cu_seqlens_k = _equal_attention_cu_seqlens(batch, key_length, k.device)
        max_query_length = query_length
        max_key_length = key_length
        q_lens = torch.full((batch,), query_length, dtype=torch.int32, device=q.device)
    else:
        q_packed, k_packed, v_packed, cu_seqlens_q, cu_seqlens_k, max_query_length, max_key_length, q_lens = _pack_attention_inputs(q, k, v, requested_q_lens, requested_k_lens)

    try:
        out = SAGE_VARLEN_ATTN(
            q_packed,
            k_packed,
            v_packed,
            cu_seqlens_q,
            cu_seqlens_k,
            max_query_length,
            max_key_length,
            is_causal = False,
            sm_scale = kwargs.get("scale"),
        )
        out = _unpack_attention_output(out, q_lens, batch, query_length)
    except Exception as e:
        if memory_error_kind(e) in ("fatal", "host"):
            raise
        logger.error(f"Error running varlen sageattn: {e}")
        return attention_sage(original_q, original_k, original_v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **fallback_kwargs).to(output_dtype)

    if skip_output_reshape:
        out = out.transpose(1, 2)
    else:
        out = out.reshape(batch, query_length, -1)
    return out.to(output_dtype)


@torch.compiler.disable
def attention_sage2(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    if SAGE2_ATTN is None:
        logger.warning("SageAttention 2 is unavailable; using PyTorch attention")
        return attention_pytorch(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

    if mask is not None:
        q_for_check = q if skip_reshape else q.view(q.shape[0], -1, heads, q.shape[-1] // heads)
        reason = _sage2_mask_support_reason(q_for_check, mask)
        if reason is not None:
            global _SAGE2_MASK_WARNING_EMITTED
            if not _SAGE2_MASK_WARNING_EMITTED:
                logger.warning("SageAttention 2 cannot use this attention mask (%s); using PyTorch attention", reason)
                _SAGE2_MASK_WARNING_EMITTED = True
            return attention_pytorch(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

    return attention_sage(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, _sage_kernel=SAGE2_ATTN, **kwargs)


@torch.compiler.disable
def attention_sage3(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    if SAGE3_ATTN is None or mask is not None:
        return attention_sage(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

    original_q, original_k, original_v = q, k, v
    output_dtype = v.dtype
    q, k, v = operations.match_attention_dtypes(q, k, v)
    if torch.float32 in (q.dtype, k.dtype, v.dtype):
        q, k, v = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)

    qkv = _reshape_qkv_to_nhd(q, k, v, heads, skip_reshape)
    if qkv is None:
        return attention_sage(original_q, original_k, original_v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

    q, k, v = qkv
    batch, query_length = q.shape[:2]
    try:
        out = SAGE3_ATTN(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    except Exception as e:
        if memory_error_kind(e) in ("fatal", "host"):
            raise
        logger.error(f"Error running sageattn3: {e}")
        return attention_sage(original_q, original_k, original_v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs).to(output_dtype)

    if skip_output_reshape:
        out = out.transpose(1, 2)
    else:
        out = out.reshape(batch, query_length, -1)
    return out.to(output_dtype)


@torch.compiler.disable
def attention_flash(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    output_dtype = v.dtype
    q, k, v = operations.match_attention_dtypes(q, k, v)

    if skip_reshape:
        b, _, _, dim_head = q.shape
    else:
        b, _, dim_head = q.shape
        dim_head //= heads
        q, k, v = map(
            lambda t: t.view(b, -1, heads, dim_head).transpose(1, 2),
            (q, k, v),
        )

    if mask is not None:
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)

    try:
        causal = kwargs.get("causal", False)
        assert mask is None or causal
        out = flash_attn_wrapper(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=0.0,
            causal=causal,
        ).transpose(1, 2)
        _fallback = False
    except Exception as e:
        if memory_error_kind(e) in ("fatal", "host"):
            raise
        logger.error(f"Error running flash_attn: {e}")
        _fallback = True

    if _fallback:
        out = operations.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)

    if not skip_output_reshape:
        out = out.transpose(1, 2).reshape(b, -1, heads * dim_head)

    return out.to(output_dtype) if out.dtype != output_dtype else out


@torch.compiler.disable
def attention_flash_varlen(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    if kwargs.get("_flash_kernel", FLASH_ATTN_VARLEN) is None or mask is not None:
        return attention_flash(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

    original_q, original_k, original_v = q, k, v
    output_dtype = v.dtype
    q, k, v = operations.match_attention_dtypes(q, k, v)
    qkv = _reshape_qkv_to_nhd(q, k, v, heads, skip_reshape)
    if qkv is None:
        return attention_flash(original_q, original_k, original_v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

    q, k, v = qkv
    if torch.float32 in (q.dtype, k.dtype, v.dtype):
        q, k, v = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)

    batch, query_length = q.shape[:2]
    key_length = k.shape[1]
    requested_q_lens = kwargs.pop("q_lens", None)
    requested_k_lens = kwargs.pop("k_lens", None)
    fallback_kwargs = dict(kwargs)
    fallback_kwargs.update(q_lens=requested_q_lens, k_lens=requested_k_lens)
    if requested_q_lens is None and requested_k_lens is None:
        q_packed = q.reshape(-1, q.shape[2], q.shape[3])
        k_packed = k.reshape(-1, k.shape[2], k.shape[3])
        v_packed = v.reshape(-1, v.shape[2], v.shape[3])
        cu_seqlens_q = _equal_attention_cu_seqlens(batch, query_length, q.device)
        cu_seqlens_k = _equal_attention_cu_seqlens(batch, key_length, k.device)
        max_query_length = query_length
        max_key_length = key_length
        q_lens = torch.full((batch,), query_length, dtype=torch.int32, device=q.device)
    else:
        q_packed, k_packed, v_packed, cu_seqlens_q, cu_seqlens_k, max_query_length, max_key_length, q_lens = _pack_attention_inputs(q, k, v, requested_q_lens, requested_k_lens)
    flash_kernel = kwargs.pop("_flash_kernel", FLASH_ATTN_VARLEN)

    try:
        flash_kwargs = dict(
            cu_seqlens_q = cu_seqlens_q,
            cu_seqlens_k = cu_seqlens_k,
            max_seqlen_q = max_query_length,
            max_seqlen_k = max_key_length,
            dropout_p=0.0,
            softmax_scale = kwargs.get("scale"),
            causal = False,
        )
        try:
            out = flash_kernel(q_packed, k_packed, v_packed, **flash_kwargs)
        except TypeError:
            # FlashAttention 3 uses the same packed inputs but also accepts
            # explicit sequence-use arguments in some releases.
            flash_kwargs.update(seqused_q=None, seqused_k=None)
            out = flash_kernel(q_packed, k_packed, v_packed, **flash_kwargs)
        if isinstance(out, tuple):
            out = out[0]
        out = _unpack_attention_output(out, q_lens, batch, query_length)
    except Exception as e:
        if memory_error_kind(e) in ("fatal", "host"):
            raise
        logger.error(f"Error running varlen flash_attn: {e}")
        return attention_flash(original_q, original_k, original_v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **fallback_kwargs).to(output_dtype)

    if skip_output_reshape:
        out = out.transpose(1, 2)
    else:
        out = out.reshape(batch, query_length, -1)
    return out.to(output_dtype)


@torch.compiler.disable
def attention_flash3_varlen(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    if FLASH_ATTN3_VARLEN is None:
        return attention_flash_varlen(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
    return attention_flash_varlen(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, _flash_kernel=FLASH_ATTN3_VARLEN, **kwargs)


@torch.compiler.disable
def attention_radial(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    """Use Wan2GP's block-sparse Sage2 kernel only with an explicit radial mask."""
    global _RADIAL_WARNING_EMITTED
    mask_id = kwargs.pop("mask_id", kwargs.pop("radial_mask_id", None))
    if RADIAL_ATTN is None or mask_id is None or mask is not None:
        if mask_id is None and RADIAL_ATTN is not None and not _RADIAL_WARNING_EMITTED:
            logger.warning("Radial attention needs a model-provided mask_id; using SageAttention 2")
            _RADIAL_WARNING_EMITTED = True
        return attention_sage2(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

    original_q, original_k, original_v = q, k, v
    output_dtype = v.dtype
    q, k, v = operations.match_attention_dtypes(q, k, v)
    if torch.float32 in (q.dtype, k.dtype, v.dtype):
        q, k, v = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    qkv = _reshape_qkv_to_nhd(q, k, v, heads, skip_reshape)
    if qkv is None:
        return attention_sage2(original_q, original_k, original_v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
    q, k, v = qkv
    try:
        out = RADIAL_ATTN(q, k, v, mask_id=mask_id, scale=kwargs.get("scale"), tensor_layout="NHD", output_dtype=output_dtype)
    except Exception as error:
        if memory_error_kind(error) in ("fatal", "host"):
            raise
        logger.warning("Radial Sage2 attention failed; using SageAttention 2: %s", error)
        return attention_sage2(original_q, original_k, original_v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
    if skip_output_reshape:
        out = out.transpose(1, 2)
    else:
        out = out.reshape(out.shape[0], out.shape[1], -1)
    return out.to(output_dtype)


# Automatic third-party attention selection is process-global; heterogeneous
# selected cards may not share the same kernels. Prefer per-call SDPA dispatch
# on such jobs, without overriding an explicit Comfy-Kitchen request.
_selected_cuda_caps = {policy["capability"] for policy in getattr(args, "performance_devices", {}).values()
                       if policy["backend"] == "cuda"}
if (len(_selected_cuda_caps) > 1 and memory_management.pytorch_attention_enabled()
        and not args.use_ck_attention and args.sage_function.value == "auto"):
    logger.info("Using PyTorch Cross Attention for heterogeneous CUDA devices")
    _automatic_attention_function = attention_pytorch
elif memory_management.ck_enabled():
    logger.info("Using Comfy-Kitchen Attention")
    _automatic_attention_function = attention_comfy_kitchen_int8
elif memory_management.sage_enabled():
    _automatic_attention_function = attention_sage
    if IS_SAGE_1:
        logger.info("Using SageAttention")
    elif IS_SAGE_3:
        logger.info("Using SageAttention 3")
    else:
        match args.sage_function:
            case SageAttentionFuncs.auto:
                logger.info("Using SageAttention 2")
            case SageAttentionFuncs.fp16_triton:
                logger.info("Using SageAttention 2 (fp16 Triton)")
            case SageAttentionFuncs.fp16_cuda:
                logger.info("Using SageAttention 2 (fp16 CUDA)")
            case SageAttentionFuncs.fp8_cuda:
                logger.info("Using SageAttention 2 (fp8 CUDA)")
            case SageAttentionFuncs.fp8_cuda_pp:
                logger.info("Using SageAttention 2 (fp8 CUDA ++)")
elif memory_management.flash_enabled():
    logger.info("Using FlashAttention")
    _automatic_attention_function = attention_flash
elif memory_management.xformers_enabled():
    logger.info("Using xformers Cross Attention")
    _automatic_attention_function = attention_xformers
elif memory_management.pytorch_attention_enabled():
    logger.info("Using PyTorch Cross Attention")
    _automatic_attention_function = attention_pytorch
else:
    logger.info("Using Basic Cross Attention")
    _automatic_attention_function = attention_basic


attention_function = _automatic_attention_function


# region VAE


def slice_attention_vae(q, k, v):
    r1 = torch.zeros_like(k, device=q.device)
    scale = int(q.shape[-1]) ** (-0.5)

    mem_free_total = memory_management.get_free_memory(q.device)

    tensor_size = q.shape[0] * q.shape[1] * k.shape[2] * q.element_size()
    modifier = 3 if q.element_size() == 2 else 2.5
    mem_required = tensor_size * modifier
    steps = 1

    if mem_required > mem_free_total:
        ratio = max(1.0, mem_required / max(1e-6, mem_free_total))
        steps = 2 ** math.ceil(math.log2(ratio))

    if memory_management.is_device_mps(q.device):
        if (elements := q.shape[0] * q.shape[1] * k.shape[2]) > (max_elements := 2**31 - 1):
            steps = max(steps, 2 ** math.ceil(math.log2(elements / max_elements)))

    while True:
        try:
            slice_size = math.ceil(q.shape[1] / steps)
            for i in range(0, q.shape[1], slice_size):
                end = i + slice_size
                s1 = torch.bmm(q[:, i:end], k) * scale

                s2 = torch.nn.functional.softmax(s1, dim=2).permute(0, 2, 1)
                del s1

                r1[:, :, i:end] = torch.bmm(v, s2)
                del s2
            break
        except Exception as e:
            kind = memory_error_kind(e)
            if (kind == "fatal" or kind == "host" and q.device.type != "cpu"
                    or not (is_device_allocation_oom(e, q.device) or "INT_MAX" in str(e))):
                raise e
            if steps > 128:
                raise e

        logger.warning("Out of Memory Error; retrying with higher steps...")
        memory_management.soft_empty_cache(force=True)
        steps *= 2

    return r1


def normal_attention_vae(q, k, v):
    orig_shape = q.shape
    b = orig_shape[0]
    c = orig_shape[1]

    q = q.reshape(b, c, -1)
    q = q.permute(0, 2, 1)
    k = k.reshape(b, c, -1)
    v = v.reshape(b, c, -1)

    r1 = slice_attention_vae(q, k, v)
    h_ = r1.reshape(orig_shape)
    del r1
    return h_


def xformers_attention_vae(q, k, v):
    orig_shape = q.shape
    B = orig_shape[0]
    C = orig_shape[1]
    q, k, v = map(
        lambda t: t.view(B, C, -1).transpose(1, 2).contiguous(),
        (q, k, v),
    )

    try:
        out = xmea(q, k, v, attn_bias=None)
        out = out.transpose(1, 2).reshape(orig_shape)
        _fallback = False
    except Exception as error:
        if memory_error_kind(error) in ("fatal", "host"):
            raise
        _fallback = True

    if _fallback:
        out = slice_attention_vae(q.view(B, -1, C), k.view(B, -1, C).transpose(1, 2), v.view(B, -1, C).transpose(1, 2)).reshape(orig_shape)

    return out


def pytorch_attention_vae(q, k, v):
    orig_shape = q.shape
    B = orig_shape[0]
    C = orig_shape[1]
    q, k, v = map(
        lambda t: t.view(B, 1, C, -1).transpose(2, 3).contiguous(),
        (q, k, v),
    )

    try:
        out = operations.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
        out = out.transpose(2, 3).reshape(orig_shape)
        _fallback = False
    except Exception as e:
        if not is_device_allocation_oom(e, q.device):
            raise
        logger.warning("Out of Memory Error; retrying with Slice Attention")
        _fallback = True

    if _fallback:
        memory_management.soft_empty_cache(force=True)
        out = slice_attention_vae(q.view(B, -1, C), k.view(B, -1, C).transpose(1, 2), v.view(B, -1, C).transpose(1, 2)).reshape(orig_shape)

    return out


if memory_management.xformers_enabled_vae():
    _automatic_vae_attention_function = xformers_attention_vae
    logger.info("Using xformers Attention for VAE")
elif memory_management.pytorch_attention_enabled_vae():
    _automatic_vae_attention_function = pytorch_attention_vae
    logger.info("Using PyTorch Attention for VAE")
else:
    _automatic_vae_attention_function = normal_attention_vae
    logger.info("Using Slice Attention for VAE")


attention_function_vae = _automatic_vae_attention_function
