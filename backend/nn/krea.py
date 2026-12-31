# https://github.com/Comfy-Org/ComfyUI/blob/v0.26.1/comfy/ldm/krea2/model.py
# https://github.com/lbouaraba/comfyui-krea2edit/blob/main/__init__.py

from collections import OrderedDict
from threading import RLock
from typing import Optional
from contextlib import nullcontext
from weakref import WeakKeyDictionary

import torch

from backend.multi_gpu.layout import shard_boundary_device
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from backend.args import dynamic_args
from backend.attention import attention_function, attention_pytorch
from backend.memory_management import cast_to
from backend.misc.image_resize import adaptive_resize
from backend.nn.flux import EmbedND, timestep_embedding, run_native_mlp
from backend.operations import repeat_kv_for_gqa
from backend.performance import record_region
from backend.quant_ops import ck
from backend.memory.transfer.weight_prefetch import weight_prefetch_scope
from backend.execution.stages.stage_runtime import run_stage
from backend.quantization.layouts.activation_quantization import shared_activation_scope
from backend.kernels.fusion.fused_pointwise import silu_gate, fusion_enabled
from backend.sampling.krea_cache import cached_krea_text_features
from backend.sampling.invariant_cache import cached_invariant, cache_dependencies_safe, invariants_enabled, retain_reference_sources
from backend.single_gpu_fastpaths import device_flag, single_gpu_flag, reference_signature
from backend.operations_mixed_precision import try_native_int8_input_act
from backend.kernels.attention.native_gqa import try_compact_gqa
from backend.quantization.packing.gate_up_packing import try_packed_gate_up, try_packed_projection_group
from backend.utils import pad_to_patch_size


_KREA_POSITION_CACHE = WeakKeyDictionary()
_KREA_POSITION_CACHE_LOCK = RLock()
_KREA_POSITION_CACHE_MAX_BYTES = 8 * 1024 * 1024


def _imgids(bs: int, frame: int, h_: int, w_: int, device: torch.device) -> torch.Tensor:
    ids = torch.zeros(h_, w_, 3, device=device, dtype=torch.float32)
    if frame:
        ids[..., 0] = frame
    ids[..., 1] = torch.arange(h_, device=device, dtype=torch.float32)[:, None]
    ids[..., 2] = torch.arange(w_, device=device, dtype=torch.float32)[None, :]
    # The IDs are read only and immediately concatenated into a new tensor.
    return ids.reshape(1, h_ * w_, 3).expand(bs, -1, -1)


def clear_krea_position_cache(embedder=None):
    """Release cached Krea positional embeddings, optionally for one embedder."""
    with _KREA_POSITION_CACHE_LOCK:
        if embedder is None:
            _KREA_POSITION_CACHE.clear()
        else:
            _KREA_POSITION_CACHE.pop(embedder, None)


def krea_position_frequencies(embedder, text_length, height, width, ref_grids, device):
    ref_grids = tuple(tuple(int(axis) for axis in grid) for grid in ref_grids)
    key = (device.type, device.index, int(text_length), int(height), int(width), ref_grids)

    def compute():
        text_ids = torch.zeros(1, text_length, 3, device=device, dtype=torch.float32)
        if ref_grids:
            ref_ids = [_imgids(1, index + 1, grid_h, grid_w, device) for index, (grid_h, grid_w) in enumerate(ref_grids)]
            image_ids = _imgids(1, 0, height, width, device)
            position_ids = torch.cat((text_ids, *ref_ids, image_ids), dim=1)
        else:
            image_ids = _imgids(1, 0, height, width, device)
            position_ids = torch.cat((text_ids, image_ids), dim=1)
        return embedder(position_ids)

    if torch.is_grad_enabled():
        return compute()

    with _KREA_POSITION_CACHE_LOCK:
        cache = _KREA_POSITION_CACHE.get(embedder)
        cached = cache["entries"].get(key) if cache is not None else None
        if cached is not None:
            cache["entries"].move_to_end(key)
            with record_region("forge::krea_position_cache_hit"):
                return cached

    frequencies = compute()
    size = frequencies.numel() * frequencies.element_size()
    if size <= 0 or size > _KREA_POSITION_CACHE_MAX_BYTES:
        return frequencies

    with _KREA_POSITION_CACHE_LOCK:
        cache = _KREA_POSITION_CACHE.setdefault(embedder, {"entries": OrderedDict(), "bytes": 0})
        cached = cache["entries"].get(key)
        if cached is not None:
            cache["entries"].move_to_end(key)
            with record_region("forge::krea_position_cache_hit"):
                return cached
        while cache["entries"] and cache["bytes"] + size > _KREA_POSITION_CACHE_MAX_BYTES:
            _, evicted = cache["entries"].popitem(last=False)
            cache["bytes"] -= evicted.numel() * evicted.element_size()
        cache["entries"][key] = frequencies
        cache["bytes"] += size
    return frequencies


class RMSNorm(nn.Module):
    def __init__(self, features: int, eps: float = 1e-5):
        super().__init__()

        self.eps = eps
        self.scale = nn.Parameter(torch.empty(features))

    def fp32_weight(self, x):
        if type(self) is RMSNorm and x.is_cuda and self.scale.device.type == "cpu":
            from backend.sampling.invariant_cache import cached_krea_norm_weight
            return cached_krea_norm_weight(
                self, x, lambda: cast_to(self.scale, dtype=torch.float32, device=x.device) + 1.0)
        return cast_to(self.scale, dtype=torch.float32, device=x.device) + 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), weight=self.fp32_weight(x).to(x.dtype), eps=self.eps)

    def modulated(self, x, scale, shift):
        if torch.is_grad_enabled():
            return torch.addcmul(shift, 1 + scale, self(x))
        # Fold the learned RMSNorm weight into the AdaLN scale before rounding.
        scale = (self.fp32_weight(x) * (1 + scale.float()) - 1).to(x.dtype)
        return ck.rms_adaln(x, scale, shift, self.eps)



_NATIVE_RMS_FORWARD = RMSNorm.forward
_NATIVE_RMS_WEIGHT = RMSNorm.fp32_weight
_NATIVE_TEXT_HEAD_FORWARD = nn.Sequential.forward


def run_krea_text_head(model, x):
    head = model.txtmlp
    from backend.model_specific.krea.krea_txt2img import current_text_sampling
    from backend.execution.workspace.batch_runtime import batch_guard_active
    if (not single_gpu_flag("experimental_memory_optimizations") or batch_guard_active()
            or type(model) is not SingleStreamDiT or type(head) is not nn.Sequential
            or len(head) != 4 or getattr(head.forward, "__func__", None) is not _NATIVE_TEXT_HEAD_FORWARD
            or type(x) is not torch.Tensor or not x.is_cuda or not x.is_contiguous()
            or x.dtype not in (torch.float16, torch.bfloat16)
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(x.device.type)):
        return head(x)
    state = current_text_sampling()
    norm, linear = head[0], head[1]
    weight = getattr(linear, "weight", None)
    if (state is None or state.model is not model or not state.immutable()
            or type(norm) is not RMSNorm or getattr(norm.forward, "__func__", None) is not _NATIVE_RMS_FORWARD
            or getattr(norm.fp32_weight, "__func__", None) is not _NATIVE_RMS_WEIGHT
            or not cache_dependencies_safe(head)
            or getattr(norm, "weight_function", None) or getattr(norm, "bias_function", None)
            or getattr(weight, "_layout_cls", None) != "TensorWiseINT8Layout"
            or weight.device != x.device or weight.dtype != x.dtype
            or not weight._params.convrot or getattr(weight._params, "tiled", False)
            or not x.shape[-1] or x.shape[-1] % 256):
        return head(x)
    # Preserve Krea's FP32 scale-plus-one and its ordinary dtype rounding.
    # The native helper separately validates the layout, backend and hooks.
    try:
        normalized_weight = norm.fp32_weight(x).to(x.dtype)
        fused = try_native_int8_input_act(linear, x, "rms_norm",
                                         act_weight = normalized_weight, act_eps=norm.eps)
    except torch.cuda.OutOfMemoryError:
        fused = None
    if fused is None:
        return head(x)
    return head[3](head[2](fused))


class QKNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()

        self.qnorm = RMSNorm(dim)
        self.knorm = RMSNorm(dim)

    def forward(self, q, k):
        return self.qnorm(q), self.knorm(k)


class SwiGLU(nn.Module):
    def __init__(self, features: int, multiplier: int, bias: bool = False, multiple: int = 128):
        super().__init__()

        mlpdim = int(2 * features / 3) * multiplier
        mlpdim = multiple * ((mlpdim + multiple - 1) // multiple)
        self.gate = nn.Linear(features, mlpdim, bias=bias)
        self.up = nn.Linear(features, mlpdim, bias=bias)
        self.down = nn.Linear(mlpdim, features, bias=bias)

    def forward(self, x, *, residual=None, residual_scale=None):
        from backend.model_specific.krea.krea_txt2img import current_text_sampling, try_bounded_swiglu, owned_swiglu
        text_only = type(self) is SwiGLU and current_text_sampling() is not None
        if text_only:
            bounded = try_bounded_swiglu(self, x)
            if bounded is not None:
                return bounded if residual is None else residual.addcmul_(residual_scale, bounded)
        if type(self) is SwiGLU and single_gpu_flag("experimental_memory_optimizations"):
            from backend.ops.bounded_native_mlp import try_mlp
            bounded = try_mlp(self, x, (self.gate, self.up), self.down,
                              lambda gate, up: silu_gate(gate, up) if fusion_enabled(gate) else F.silu(gate).mul_(up),
                              4 * getattr(self.gate, "out_features", 0))
            if bounded is not None:
                return bounded if residual is None else residual.addcmul_(residual_scale, bounded)
        with shared_activation_scope(x, (self.gate, self.up), allow_lora=type(self) is SwiGLU):
            pair = try_packed_gate_up(x, self.gate, self.up, allow_lora=type(self) is SwiGLU)
            gate = self.gate(x) if pair is None else pair[0]
            up = None
            if (single_gpu_flag("native_int8_mlp_activation") and gate.dtype == torch.bfloat16
                    and type(self) is SwiGLU and cache_dependencies_safe(self)):
                up = (self.up(x) if pair is None else pair[1])
                fused = try_native_int8_input_act(self.down, (gate, up), "swiglu",
                                                  residual = residual, residual_scale=residual_scale)
                if fused is not None:
                    return fused
                hidden = silu_gate(gate, up) if fusion_enabled(gate) else F.silu(gate).mul_(up)
            elif fusion_enabled(gate):
                hidden = silu_gate(gate, (self.up(x) if pair is None else pair[1]))
            elif text_only:
                up = (self.up(x) if pair is None else pair[1])
                hidden = owned_swiglu(self, x, gate, up)
                if hidden is None:
                    hidden = F.silu(gate).mul_(up)
            else:
                hidden = F.silu(gate).mul_((self.up(x) if pair is None else pair[1]))
        # The hidden result owns its storage; discard the obsolete
        # gate/up owners before the down projection.
        del pair, gate, up
        update = self.down(hidden)
        return update if residual is None else residual.addcmul_(residual_scale, update)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, kvheads: Optional[int] = None, bias: bool = False):
        super().__init__()

        self.heads = heads
        self.kvheads = kvheads if kvheads is not None else heads
        self.headdim = dim // self.heads
        self.wq = nn.Linear(dim, self.headdim * self.heads, bias=bias)
        self.wk = nn.Linear(dim, self.headdim * self.kvheads, bias=bias)
        self.wv = nn.Linear(dim, self.headdim * self.kvheads, bias=bias)
        self.gate = nn.Linear(dim, dim, bias=bias)
        self.qknorm = QKNorm(self.headdim)
        self.wo = nn.Linear(dim, dim, bias=bias)

    def forward(self, x, freqs=None, mask=None, transformer_options={}, *, query_start=0, input_norm=None):
        packed = None
        if input_norm is not None:
            from backend.quantization.packing.gate_up_packing import try_packed_rms_projection_group
            packed = try_packed_rms_projection_group(x, input_norm, self.wq, self.wk, self.wv, self.gate)
            if packed is None:
                x = input_norm(x)
        if packed is None:
            with shared_activation_scope(x, (self.wq, self.wk, self.wv, self.gate), allow_lora=type(self) is Attention):
                packed = try_packed_projection_group(x, self.wq, self.wk, self.wv, self.gate, allow_lora=True) if type(self) is Attention else None
                q, k, v, gate = (self.wq(x), self.wk(x), self.wv(x), self.gate(x)) if packed is None else packed
        else:
            q, k, v, gate = packed
        q = q.unflatten(-1, (self.heads, self.headdim))
        k = k.unflatten(-1, (self.kvheads, self.headdim))
        v = v.unflatten(-1, (self.kvheads, self.headdim))
        if freqs is not None and not torch.is_grad_enabled():
            qnorm, knorm = self.qknorm.qnorm, self.qknorm.knorm
            q, k = ck.rms_rope_(q, k, freqs.transpose(1, 2), qnorm.fp32_weight(q), knorm.fp32_weight(k), qnorm.eps)
            q, k = q.transpose(1, 2), k.transpose(1, 2)
        else:
            q, k = self.qknorm(q.transpose(1, 2), k.transpose(1, 2))
            if freqs is not None:
                q, k = ck.apply_rope(q, k, freqs)
        v = v.transpose(1, 2)
        if query_start:
            # Keep ALL normalized/rotated keys and values, but only image
            # queries and their gates are needed by the last native block.
            q = q[:, :, query_start:]
            gate = gate[:, query_start:]
        flash_gqa = device_flag("native_krea_gqa", q.device)
        def native_attention():
            out = None
            if (type(self) is Attention and (flash_gqa or single_gpu_flag("memory_safeguards"))
                    and attention_function is attention_pytorch):
                out = try_compact_gqa(q, k, v, mask, transformer_options, flash=flash_gqa,
                                      rectangular = bool(query_start))
            if out is None:
                from backend.kernels.attention.native_gqa import ck_gqa_eligible
                if (type(self) is Attention and ck_gqa_eligible(
                        attention_function, q, k, v, mask, transformer_options,
                        rectangular = bool(query_start))):
                    # CK 0.2.40+ quantizes grouped K/V natively. Repeating
                    # 16-bit K/V before quantization wastes VRAM and bandwidth.
                    with record_region("forge::krea_ck_compact_gqa"):
                        out = attention_function(
                            q, k, v, self.heads, mask=mask, skip_reshape=True,
                            transformer_options = transformer_options, enable_gqa=True)
                else:
                    keys, values = repeat_kv_for_gqa(k, v, self.heads, 1)
                    out = attention_function(
                        q, keys, values, self.heads, mask=mask, skip_reshape=True,
                        transformer_options = transformer_options)
            return out

        from backend.execution.workspace.batch_runtime import batch_guard_active
        from backend.memory.recovery.allocation_fallback import native_first
        from backend.model_specific.krea.krea_txt2img import current_text_sampling, bounded_attention_after_oom
        text_only = current_text_sampling() is not None
        if (batch_guard_active() or text_only) and type(self) is Attention and attention_function is attention_pytorch:
            from backend.kernels.attention.native_gqa import compatible_gqa, grouped_attention
            if compatible_gqa(q, k, v, mask, transformer_options, rectangular=bool(query_start)):
                from backend import memory_management
                def bounded():
                    with record_region("forge::krea_grouped_gqa_after_oom"):
                        if text_only and not batch_guard_active():
                            return bounded_attention_after_oom(q, k, v)
                        return grouped_attention(q, k, v)
                out = native_first(native_attention, bounded,
                                   lambda error: isinstance(error, torch.OutOfMemoryError),
                                   lambda: memory_management.soft_empty_cache(force=True))
            else:
                out = native_attention()
        else:
            out = native_attention()
        if text_only:
            from backend.model_specific.krea.krea_txt2img import gated_attention_output
            gated = gated_attention_output(out, gate)
            if gated is not None:
                return self.wo(gated)
        return self.wo(out * F.sigmoid(gate))


_NATIVE_KREA_ATTENTION_FORWARD = Attention.forward
_NATIVE_KREA_RMS_FORWARD = RMSNorm.forward
_NATIVE_KREA_RMS_WEIGHT = RMSNorm.fp32_weight


class SimpleModulation(nn.Module):
    def __init__(self, dim: int):
        super().__init__()

        self.lin = nn.Parameter(torch.empty(2, dim))

    def forward(self, vec):
        out = vec + cast_to(self.lin, dtype=vec.dtype, device=vec.device).unsqueeze(0)
        scale, shift = out.chunk(2, dim=1)
        return scale, shift


class DoubleSharedModulation(nn.Module):
    def __init__(self, dim: int):
        super().__init__()

        self.lin = nn.Parameter(torch.empty(6 * dim))

    def forward(self, vec):
        out = vec + cast_to(self.lin, dtype=vec.dtype, device=vec.device)
        return out.chunk(6, dim=-1)


class TextFusionBlock(nn.Module):
    def __init__(self, features, heads, multiplier, bias=False, kvheads=None):
        super().__init__()

        self.prenorm = RMSNorm(features)
        self.postnorm = RMSNorm(features)
        self.attn = Attention(features, heads, kvheads=kvheads, bias=bias)
        self.mlp = SwiGLU(features, multiplier, bias)

    def forward(self, x, mask=None, transformer_options={}):
        # Krea's main AdaLN blocks include a shift; only this unmodulated
        # native text-fusion norm can be folded into a combined INT8 GEMM.
        if (single_gpu_flag("experimental_memory_optimizations") and type(self) is TextFusionBlock
                and type(self.attn) is Attention and type(self.prenorm) is RMSNorm
                and getattr(self.attn.forward, "__func__", None) is _NATIVE_KREA_ATTENTION_FORWARD
                and getattr(self.prenorm.forward, "__func__", None) is _NATIVE_KREA_RMS_FORWARD
                and getattr(self.prenorm.fp32_weight, "__func__", None) is _NATIVE_KREA_RMS_WEIGHT
                and cache_dependencies_safe(self.attn, self.prenorm)):
            x.add_(self.attn(x, mask=mask, transformer_options=transformer_options, input_norm=self.prenorm))
        else:
            x.add_(self.attn(self.prenorm(x), mask=mask, transformer_options=transformer_options))
        x.add_(self.mlp(self.postnorm(x)))
        return x


class TextFusionTransformer(nn.Module):
    def __init__(self, num_txt_layers, txt_dim, heads, multiplier, bias=False, kvheads=None):
        super().__init__()

        self.layerwise_blocks = nn.ModuleList([TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads) for _ in range(2)])
        self.projector = nn.Linear(num_txt_layers, 1, bias=False)
        self.refiner_blocks = nn.ModuleList([TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads) for _ in range(2)])

    def forward(self, x, mask=None, transformer_options={}):
        b, l, n, d = x.shape
        x = x.reshape(b * l, n, d)
        from backend.model_specific.krea.krea_txt2img import try_bounded_text_fusion
        bounded = try_bounded_text_fusion(self, x, transformer_options)
        if bounded is None:
            for block in self.layerwise_blocks:
                x = block(x.contiguous(), mask=None, transformer_options=transformer_options)
        else:
            x = bounded
        x = self.projector(x.unflatten(0, (b, l)).transpose(2, 3)).squeeze(-1)
        for block in self.refiner_blocks:
            x = block(x, mask=mask, transformer_options=transformer_options)
        return x


class SingleStreamBlock(nn.Module):
    def __init__(self, features, heads, multiplier, bias=False, kvheads=None):
        super().__init__()

        self.mod = DoubleSharedModulation(features)
        self.prenorm = RMSNorm(features)
        self.postnorm = RMSNorm(features)
        self.attn = Attention(features, heads, kvheads=kvheads, bias=bias)
        self.mlp = SwiGLU(features, multiplier, bias)

    def forward(self, x, vec, freqs, mask=None, transformer_options={}, *, image_start=0):
        prescale, preshift, pregate, postscale, postshift, postgate = self.mod(vec)
        if image_start:
            update = self.attn(self.prenorm.modulated(x, prescale, preshift), freqs, mask,
                               transformer_options = transformer_options, query_start=image_start)
            x = x[:, image_start:].contiguous()
            x.addcmul_(pregate, update)
            del update
        else:
            x.addcmul_(pregate, self.attn(self.prenorm.modulated(x, prescale, preshift), freqs, mask, transformer_options=transformer_options))
        if (type(self) is SingleStreamBlock and type(self.mlp) is SwiGLU
                and single_gpu_flag("experimental_memory_optimizations") and x.shape[0] == 1
                and x.is_cuda and not torch.cuda.is_current_stream_capturing()
                and not torch.is_grad_enabled()):
            from backend.model_specific.krea.krea_txt2img import current_text_sampling
            from backend.execution.workspace.batch_runtime import batch_guard_active
            from backend.ops.lora import native_weight_only_int8
            state = current_text_sampling()
            if (state is not None and state.immutable() and not batch_guard_active()
                    and native_weight_only_int8(self.mlp.down) and self.mlp.down.weight.device == x.device
                    and cache_dependencies_safe(self.mlp)):
                # Only the native immutable txt2img loop owns this residual.
                # On decline the original in-place addcmul is retained.
                return self.mlp(self.postnorm.modulated(x, postscale, postshift),
                                residual = x, residual_scale=postgate)
        x.addcmul_(postgate, self.mlp(self.postnorm.modulated(x, postscale, postshift)))
        return x


class LastLayer(nn.Module):
    def __init__(self, features, patch, channels):
        super().__init__()

        self.norm = RMSNorm(features)
        self.linear = nn.Linear(features, patch * patch * channels, bias=True)
        self.modulation = SimpleModulation(features)

    def forward(self, x, tvec):
        scale, shift = self.modulation(tvec)
        return self.linear(self.norm.modulated(x, scale, shift))


class SingleStreamDiT(nn.Module):
    def __init__(
        self,
        features=6144,
        tdim=256,
        txtdim=2560,
        heads=48,
        kvheads=12,
        multiplier=4,
        layers=28,
        patch=2,
        channels=16,
        bias=False,
        theta=1e3,
        txtlayers=12,
        txtheads=20,
        txtkvheads=20,
        **kwargs,
    ):
        super().__init__()

        self.patch = patch
        self.channels = channels
        self.tdim = tdim
        self.heads = heads
        self.txtdim = txtdim
        self.txtlayers = txtlayers

        headdim = features // heads
        axes = [headdim - 12 * (headdim // 16), 6 * (headdim // 16), 6 * (headdim // 16)]
        assert sum(axes) == headdim, f"axes {axes} sum != headdim {headdim}"
        self.pe_embedder = EmbedND(dim=headdim, theta=int(theta), axes_dim=axes)

        self.first = nn.Linear(channels * patch**2, features, bias=True)
        self.blocks = nn.ModuleList([SingleStreamBlock(features, heads, multiplier, bias, kvheads) for _ in range(layers)])
        self.tmlp = nn.Sequential(
            nn.Linear(tdim, features),
            nn.GELU(approximate="tanh"),
            nn.Linear(features, features),
        )
        self.txtfusion = TextFusionTransformer(txtlayers, txtdim, txtheads, multiplier, bias, txtkvheads)
        self.txtmlp = nn.Sequential(
            RMSNorm(txtdim),
            nn.Linear(txtdim, features),
            nn.GELU(approximate="tanh"),
            nn.Linear(features, features),
        )
        self.last = LastLayer(features, patch, channels)
        self.tproj = nn.Sequential(
            nn.GELU(approximate="tanh"),
            nn.Linear(features, features * 6),
        )

    def forward(self, x, timesteps, context, attention_mask=None, transformer_options={}, **kwargs):
        from backend.model_specific.krea.krea_batch_policy import batch_guard, limited_krea_batch
        guarded = (not torch.is_grad_enabled() and not self.training
                   and not torch.compiler.is_compiling() and not torch.cuda.is_current_stream_capturing()
                   and limited_krea_batch(self, x.shape, x.device, element_size=x.element_size(),
                                          text_tokens=context.shape[1] if type(context) is torch.Tensor
                                          and context.ndim == 4 else 1024)) if x.is_cuda else False
        from backend.args import args
        from backend.performance.performance_profile import feature_value
        bounded = (guarded and x.dtype in (torch.float16, torch.bfloat16)
                   and any(feature_value(args, name) for name in ("weight_prefetch_mib", "shared_activation_quantization",
                                                                    "pack_int8_qkv", "pack_int8_gate_up"))
                   and not dynamic_args.ref_latents and dynamic_args.context_handler is None
                   and not getattr(self, "_multi_gpu_shard_devices", None)
                   and kwargs.get("control") is None and kwargs.keys() <= {"control", "y", "guidance"}
                   and not torch.is_autocast_enabled(x.device.type)
                   and type(transformer_options) is dict
                   and transformer_options.keys() <= {"cond_or_uncond", "sigmas", "cond_mark", "cond_indices",
                                                       "uncond_indices", "sampling_sigmas"}
                   and len(self.blocks) > 0
                   and all(type(block) is SingleStreamBlock and type(block.attn) is Attention
                           and type(block.mlp) is SwiGLU for block in self.blocks)
                   and cache_dependencies_safe(self))
        with batch_guard(guarded, mode="bounded" if bounded else "strict"), record_region("forge::krea_native_batch" if guarded else "forge::krea_forward"):
            return SingleStreamDiT._forge_forward(self, x, timesteps, context, attention_mask, transformer_options, **kwargs)

    def _forge_forward(self, x, timesteps, context, attention_mask=None, transformer_options={}, **kwargs):
        x = x.squeeze(2)
        bs, c, H_orig, W_orig = x.shape
        patch = self.patch

        x = pad_to_patch_size(x, (patch, patch))
        H, W = x.shape[-2], x.shape[-1]
        h_, w_ = H // patch, W // patch

        ref_latents: list[torch.Tensor] = dynamic_args.ref_latents

        # Preserve the ordinary reference path, including resize and projection
        # order, unless the native immutable reference contract is established.
        _edit = bool(ref_latents)
        ref_key = None
        if (_edit and type(self) is SingleStreamDiT and single_gpu_flag("krea_reference_cache")
                and invariants_enabled(self, x, transformer_options)
                and cache_dependencies_safe(self.first)
                and not getattr(self.first, "weight_function", None)
                and not getattr(self.first, "bias_function", None)):
            ref_key = reference_signature(ref_latents)
            if ref_key is not None and not retain_reference_sources(ref_latents):
                ref_key = None

        def prepare_reference(ref):
            if x.shape[0] == 2:
                ref = torch.cat((ref, ref), dim=0)
            if ref.shape != x.shape:
                ref = adaptive_resize(ref, W, H, "area", "center")
            return (pad_to_patch_size(ref.to(x), (patch, patch), padding_mode="replicate"),
                    (ref.shape[-2] // patch, ref.shape[-1] // patch))

        if _edit and ref_key is None:
            prepared = [prepare_reference(ref) for ref in ref_latents]
            refs, ref_grids = map(list, zip(*prepared))

        img = rearrange(x, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch)
        img = self.first(img)

        def project_reference(ref):
            return self.first(rearrange(ref, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch))

        if _edit:
            if ref_key is None:
                refs = [project_reference(ref) for ref in refs]
            else:
                refs, ref_grids = [], []
                for ref, signature in zip(ref_latents, ref_key):
                    def compute():
                        prepared, grid = prepare_reference(ref)
                        return project_reference(prepared), grid
                    projected, grid = cached_invariant(
                        self, "krea_reference_projection", ref, transformer_options, compute,
                        geometry = (signature, tuple(x.shape), x.dtype, x.device, patch),
                        geometry_only = True, dependencies=(self.first,))
                    refs.append(projected)
                    ref_grids.append(grid)

        def compute_modulation():
            t = run_native_mlp(self.tmlp, timestep_embedding(timesteps, self.tdim).unsqueeze(1).to(img.dtype))
            return t, self.tproj(t)

        from backend.model_specific.krea.krea_txt2img_cache import persistent_outputs
        t, tvec = persistent_outputs(self, "modulation", timesteps, transformer_options,
                                      (self.tmlp, self.tproj), compute_modulation,
                                      geometry = (img.dtype, self.tdim))

        def compute_text_features():
            with record_region("forge::krea_text_fusion"):
                # Text fusion has in-place residuals; preserve cached input ownership.
                def compute():
                    source = context.clone() if type(self) is SingleStreamDiT and single_gpu_flag("direct_full_area_cfg") else context
                    fused = self.txtfusion(source, mask=None, transformer_options=transformer_options)
                    return (run_krea_text_head(self, fused),)
                # The existing sampling cache handles subsequent steps.
                # Persistent hits require an exclusively owned input path.
                from backend.sampling.krea_cache import persistent_text_candidate
                if persistent_text_candidate() and type(self) is SingleStreamDiT and single_gpu_flag("direct_full_area_cfg"):
                    return persistent_outputs(self, "text", context, transformer_options,
                                              (self.txtfusion, self.txtmlp), compute)[0]
                return compute()[0]

        if _edit and not (ref_key is not None and type(self) is SingleStreamDiT
                          and single_gpu_flag("krea_reference_cache")):
            context = compute_text_features()
        else:
            context = cached_krea_text_features(self, context, transformer_options, compute_text_features,
                                                dependencies = (self.txtfusion, self.txtmlp))

        txtlen, imglen = context.shape[1], img.shape[1]
        if _edit:
            reflen = sum(ref.shape[1] for ref in refs)
            combined = torch.cat((context, *refs, img), dim=1)
            del context, refs, img
        else:
            reflen = 0
            combined = torch.cat((context, img), dim=1)
            # The joined sequence owns its storage; the old text/image
            # projections are no longer needed by any subsequent block.
            del context, img

        device = combined.device
        freqs = krea_position_frequencies(self.pe_embedder, txtlen, h_, w_, ref_grids if _edit else (), device)

        shard = getattr(self, "_multi_gpu_shard_devices", None)
        # Reference edits are admitted only on the audited immutable native path.
        edit_prefetch = (_edit and ref_key is not None and type(self) is SingleStreamDiT
                         and single_gpu_flag("krea_edit_prefetch") and cache_dependencies_safe(self))
        from backend.execution.workspace.batch_runtime import batch_workspace, bounded_batch_active
        workspace = nullcontext()
        if bounded_batch_active() and not shard and not _edit and len(self.blocks):
            rows = combined.numel() // combined.shape[-1]
            workspace = batch_workspace(combined.device, rows, combined.shape[-1],
                                        max(block.mlp.gate.out_features for block in self.blocks),
                                        combined.element_size())
        from backend.model_specific.krea.krea_txt2img import current_text_sampling, activation_scratch_scope, experiment
        from backend.memory.residency.resident_denoiser_graph import krea_graph_plan, try_krea_span_graph, graph_replay_ready
        from backend.execution.graphs.graph_span_policy import span_replay_prefetch
        text_state = current_text_sampling()
        native_text = text_state is not None and text_state.model is self and not _edit and not shard
        graph_span = krea_graph_plan(self, combined, transformer_options) if native_text else None
        coexist = native_text and experiment("experimental_memory_optimizations")
        ordinary = graph_span is None or coexist
        scratch_enabled = native_text and ordinary and experiment("krea_txt2img_bounded_swiglu")
        from backend.model_specific.krea.krea_txt2img import final_image_queries
        image_only = native_text and ordinary and final_image_queries(self, combined, txtlen, transformer_options)
        with workspace, activation_scratch_scope(scratch_enabled), weight_prefetch_scope(
                combined.device, transformer_options,
                enabled = not shard and (not _edit or edit_prefetch) and not self.training and ordinary,
                owner = self, signature=(tuple(combined.shape), combined.dtype)) as prefetch:
            if prefetch is not None and native_text:
                prefetch.keep_native_contents = coexist and text_state.immutable()
                # Cache the advisory mask for this sampler invocation;
                # stage() still checks every live operand before transfer.
                placement = (text_state.patcher.loaded_size(), combined.device)
                if text_state.prefetch_offloaded is None or text_state.prefetch_placement != placement:
                    text_state.prefetch_placement = placement
                    text_state.prefetch_offloaded = tuple(
                        any(isinstance(getattr(m, "weight", None), torch.Tensor)
                            and m.weight.device.type == "cpu" for m in block.modules())
                        for block in self.blocks)
                prefetch.krea_offloaded = text_state.prefetch_offloaded
                from backend.execution.workspace.batch_runtime import workspace_margin
                prefetch.activation_memory_margin = workspace_margin(combined.numel() // combined.shape[-1],
                    combined.shape[-1], max(block.mlp.gate.out_features for block in self.blocks),
                    combined.element_size()) or 0
            skip_to = 0
            for index, block in enumerate(self.blocks):
                if index < skip_to:
                    continue
                if graph_span is not None and index == graph_span[0]:
                    stage_from = span_replay_prefetch(graph_span, graph_replay_ready())
                    if prefetch is not None:
                        if stage_from is not None:
                            prefetch.stage_ahead(self.blocks, stage_from, combined.dtype)
                        else:
                            prefetch.drain_copies_for_capture()
                    with prefetch.compute_scope() if prefetch is not None and stage_from is not None else nullcontext():
                        graphed = try_krea_span_graph(self, graph_span, combined, tvec, freqs, transformer_options)
                    if graphed is not None:
                        combined = graphed
                        skip_to = graph_span[1]
                        if prefetch is not None:
                            for done_index in range(index, skip_to):
                                prefetch.discard(self.blocks[done_index])
                        continue
                if prefetch is not None:
                    prefetch.stage_ahead(self.blocks, index, combined.dtype)
                if shard and (shard_target := shard_boundary_device(shard, index)) is not None:
                    combined = combined.to(shard_target)
                    tvec = tvec.to(shard_target)
                    freqs = freqs.to(shard_target)
                with torch.cuda.device(combined.device) if shard else nullcontext():
                    with prefetch.compute_scope() if prefetch is not None else nullcontext():
                        if image_only and index == len(self.blocks) - 1:
                            combined = run_stage(block, combined, combined, tvec, freqs, None,
                                                 transformer_options = transformer_options, image_start=txtlen)
                        else:
                            combined = run_stage(block, combined, combined, tvec, freqs, None, transformer_options=transformer_options)
                if prefetch is not None:
                    prefetch.discard(block)

        if not image_only:
            combined = combined[:, txtlen + reflen : txtlen + reflen + imglen]
        if shard:
            combined = combined.to(shard[0])

        out = self.last(combined, t)
        out = rearrange(out, "b (h w) (c ph pw) -> b c (h ph) (w pw)", h=h_, w=w_, ph=patch, pw=patch, c=self.channels)
        out = out[:, :, :H_orig, :W_orig]

        return out.unsqueeze(2)
