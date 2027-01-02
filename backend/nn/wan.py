# https://github.com/comfyanonymous/ComfyUI/blob/v0.3.64/comfy/ldm/wan/model.py
# Copyright Wan 2024-2025
# Reference: https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/model.py

import math
from contextlib import nullcontext

import torch

from backend.multi_gpu.layout import shard_boundary_device
from backend.execution.stages.stage_runtime import run_stage
import torch.nn as nn
from einops import repeat

from backend import args
from backend.attention import attention_function
from backend.memory_management import cast_to_device
from backend.nn.flux import EmbedND, _shard_to, rope as _NATIVE_AXIS_ROPE
from backend.quant_ops import ck
from backend.utils import pad_to_patch_size


def attention(*args, **kwargs):  # for Radial Attention
    return attention_function(*args, **kwargs)


_NATIVE_WAN_ATTENTION = attention


def sinusoidal_embedding_1d(dim, position):
    # preprocess
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float32)

    # calculation
    sinusoid = torch.outer(position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


class WanSelfAttention(nn.Module):

    def __init__(self, dim, num_heads, window_size=(-1, -1), qk_norm=True, eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = nn.RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = nn.RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, freqs, transformer_options={}):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        def qkv_fn_q(x):
            q = self.norm_q(self.q(x)).view(b, s, n, d)
            return ck.apply_rope1(q, freqs)

        def qkv_fn_k(x):
            k = self.norm_k(self.k(x)).view(b, s, n, d)
            return ck.apply_rope1(k, freqs)

        from backend.single_gpu_fastpaths import single_gpu_flag
        from backend.quantization.layouts.activation_quantization import shared_activation_scope
        native = type(self) is WanSelfAttention and single_gpu_flag("remaining_experiments")
        scope = shared_activation_scope(x, (self.q, self.k, self.v)) if native else nullcontext()
        with scope:
            packed = None
            if native and (single_gpu_flag("pack_int8_qkv")
                           or type(getattr(self.q, "weight", None)).__name__ == "ParameterGGUF"):
                from backend.device_capability import cuda_inference_context
                from backend.sampling.invariant_cache import cache_dependencies_safe
                from backend.gate_up_packing import try_packed_projection_group
                if cuda_inference_context(x.device) and cache_dependencies_safe(self):
                    # The shared packed path owns live QKV output, transfer,
                    # LoRA, ABI and GEMM admission. No full-size extra pack
                    # when the actual video token geometry cannot afford it.
                    packed = try_packed_projection_group(x, self.q, self.k, self.v)
            if packed is None:
                q = qkv_fn_q(x)
                k = qkv_fn_k(x)
                v = self.v(x)
            else:
                q, k, v = packed
                del packed
                q = ck.apply_rope1(self.norm_q(q).view(b, s, n, d), freqs)
                k = ck.apply_rope1(self.norm_k(k).view(b, s, n, d), freqs)
        q, k, v = (value.view(b, s, n * d) for value in (q, k, v))
        out = None
        if native and attention is _NATIVE_WAN_ATTENTION and single_gpu_flag("memory_safeguards"):
            from backend.attention_policy import try_video_attention
            out = try_video_attention(attention_function, q, k, v, self.num_heads, transformer_options)
        x = (attention(q, k, v, heads=self.num_heads, transformer_options=transformer_options)
             if out is None else out)
        del out

        del q, k, v
        x = self.o(x)
        return x


def project_kv(context, key, value, norm):
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.quantization.layouts.activation_quantization import shared_activation_scope
    from backend.quantization.packing.gate_up_packing import try_packed_projection_group
    if (single_gpu_flag("remaining_experiments") and context.is_cuda
            and not torch.cuda.is_current_stream_capturing()):
        with shared_activation_scope(context, (key, value)):
            packed = try_packed_projection_group(context, key, value)
            if packed is not None:
                return norm(packed[0]), packed[1]
            return norm(key(context)), value(context)
    return norm(key(context)), value(context)


class WanT2VCrossAttention(WanSelfAttention):

    def forward(self, x, context, **kwargs):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
        """
        # Restore an immutable context while the ordinary query projects.
        from backend.execution.stages.cross_model_invariants import wan_context_options
        options = wan_context_options(context) if type(self) is WanT2VCrossAttention else None
        candidate = options is not None and getattr(self.forward, "__func__", None) is _NATIVE_WAN_T2V_FORWARD
        if candidate:
            from backend.sampling.invariant_cache import stage_cached_invariant
            stage_cached_invariant(self, "wan_text_kv", context, options,
                                   geometry = (x.device, x.dtype), dependencies=(self.k, self.v, self.norm_k))
        q = self.norm_q(self.q(x))
        if candidate:
            from backend.sampling.invariant_cache import cached_invariant
            k, v = cached_invariant(self, "wan_text_kv", context, options,
                                    lambda: project_kv(context, self.k, self.v, self.norm_k),
                                    geometry = (x.device, x.dtype), dependencies=(self.k, self.v, self.norm_k), bounded=True)
        else:
            k, v = project_kv(context, self.k, self.v, self.norm_k) if type(self) is WanT2VCrossAttention else (self.norm_k(self.k(context)), self.v(context))

        # compute attention
        x = attention_function(q, k, v, heads=self.num_heads)
        del q, k, v

        x = self.o(x)
        return x


class WanI2VCrossAttention(WanSelfAttention):

    def __init__(self, dim, num_heads, window_size=(-1, -1), qk_norm=True, eps=1e-6):
        super().__init__(dim, num_heads, window_size, qk_norm, eps)

        self.k_img = nn.Linear(dim, dim)
        self.v_img = nn.Linear(dim, dim)
        # self.alpha = nn.Parameter(torch.zeros((1, )))
        self.norm_k_img = nn.RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, context, context_img_len):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
        """
        from backend.execution.stages.cross_model_invariants import wan_vision_options
        vision_options, vision_stamp = wan_vision_options(context)
        context_img = context[:, :context_img_len]
        context = context[:, context_img_len:]

        # compute query, key, value
        q = self.norm_q(self.q(x))
        from backend.single_gpu_fastpaths import single_gpu_flag
        from backend.sampling.invariant_cache import cache_dependencies_safe
        late_text = (single_gpu_flag("remaining_experiments") and type(self) is WanI2VCrossAttention
                     and cache_dependencies_safe(self)
                     and not any(getattr(layer, "weight_function", None) or getattr(layer, "bias_function", None)
                                 for layer in (self.k, self.v, self.k_img, self.v_img)))
        from backend.sampling.invariant_cache import cached_invariant, stage_cached_invariant
        candidate = (late_text and vision_options is not None
                     and getattr(self.forward, "__func__", None) is _NATIVE_WAN_I2V_FORWARD)
        geometry = (x.device, x.dtype, context_img_len, vision_stamp)

        def text_kv():
            return project_kv(context, self.k, self.v, self.norm_k)

        def vision_kv():
            return project_kv(context_img, self.k_img, self.v_img, self.norm_k_img)

        if not late_text:
            k, v = text_kv()
        if candidate:
            # The current text and vision slices share a condition identity
            # plus the original versioned vision source and split geometry.
            k_img, v_img = cached_invariant(self, "wan_vision_kv", context_img, vision_options, vision_kv,
                geometry = geometry, dependencies=(self.k_img, self.v_img, self.norm_k_img), bounded=True)
            stage_cached_invariant(self, "wan_i2v_text_kv", context, vision_options, geometry=geometry,
                                   dependencies = (self.k, self.v, self.norm_k))
        else:
            k_img, v_img = vision_kv()
        img_x = attention_function(q, k_img, v_img, heads=self.num_heads)
        del k_img, v_img
        # Only the audited opt-in path changes projection order.
        if late_text:
            if candidate:
                k, v = cached_invariant(self, "wan_i2v_text_kv", context, vision_options, text_kv,
                    geometry = geometry, dependencies=(self.k, self.v, self.norm_k), bounded=True)
            else:
                k, v = text_kv()
        x = attention_function(q, k, v, heads=self.num_heads)
        del q, k, v

        # output
        x = x + img_x
        x = self.o(x)
        return x


WAN_CROSSATTENTION_CLASSES = {
    "t2v_cross_attn": WanT2VCrossAttention,
    "i2v_cross_attn": WanI2VCrossAttention,
}


def repeat_e(e, x):
    repeats = 1
    if e.shape[1] > 1:
        repeats = x.shape[1] // e.shape[1]
    if repeats == 1:
        return e
    return torch.repeat_interleave(e, repeats, dim=1)


def _frame_view(x, *values):
    """View video tokens as [batch, temporal groups, spatial tokens, width]."""
    if type(x) is not torch.Tensor or x.ndim != 3 or not values:
        return None
    e = values[0]
    if type(e) is not torch.Tensor or e.ndim != 3:
        return None
    frames = e.shape[1]
    if frames <= 1 or x.shape[1] <= frames or x.shape[1] % frames:
        return None
    if any(type(value) is not torch.Tensor or value.ndim != 3
           or value.shape[0] not in (1, x.shape[0])
           or value.shape[1] != frames or value.shape[2] != x.shape[2]
           or value.device != x.device for value in values):
        return None
    return x.unflatten(1, (frames, x.shape[1] // frames))


def _frame_affine(x, shift, scale, broadcast):
    view = _frame_view(x, shift, scale) if broadcast else None
    if view is None:
        return x * (1 + repeat_e(scale, x)) + repeat_e(shift, x)
    # Preserve the original multiply/add and dtype rounding order. Only
    # broadcast the small modulation tensor, not a token-sized repeated copy.
    return (view * (1 + scale.unsqueeze(2)) + shift.unsqueeze(2)).flatten(1, 2)


def _frame_residual(x, y, gate, broadcast):
    view = _frame_view(x, gate) if broadcast else None
    if view is None or type(y) is not torch.Tensor or y.shape != x.shape:
        return x + y * repeat_e(gate, x)
    return (view + y.unflatten(1, view.shape[1:3]) * gate.unsqueeze(2)).flatten(1, 2)


def _separable_video_rope(embedder, x, batch, grid):
    """Compute the native rotary matrices once per axis coordinate.

    The dense output retains the existing CK layout. Only the intermediate
    coordinate grid and repeated FP64 trigonometry are avoided.
    """
    from backend.nn import flux
    from backend.sampling.invariant_cache import cache_dependencies_safe, native_bound_method
    if (type(embedder) is not EmbedND
            or not native_bound_method(embedder.forward, _NATIVE_WAN_ROPE_FORWARD)
            or flux.rope is not _NATIVE_AXIS_ROPE
            or not cache_dependencies_safe(embedder)
            or len(embedder.axes_dim) != 3
            or any(type(d) is not int or d <= 0 or d % 2 for d in embedder.axes_dim)
            or min(grid) <= 0
            or not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.is_autocast_enabled(x.device.type)):
        return None
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        parts = []
        for axis, (length, dim) in enumerate(zip(grid, embedder.axes_dim)):
            # Match the legacy coordinate dtype before calling the same
            # rope helper (including its FP64 arithmetic and CPU fallback).
            pos = torch.linspace(0, length - 1, steps=length, device=x.device, dtype=x.dtype).unsqueeze(0)
            value = _NATIVE_AXIS_ROPE(pos, dim, embedder.theta)
            extent = [1, 1, 1]
            extent[axis] = length
            parts.append(value.reshape(1, *extent, dim // 2, 2, 2)
                         .expand(batch, *grid, dim // 2, 2, 2))
        return torch.cat(parts, dim=-3).flatten(1, 3).unsqueeze(2)


class WanAttentionBlock(nn.Module):

    def __init__(self, cross_attn_type, dim, ffn_dim, num_heads, window_size=(-1, -1), qk_norm=True, cross_attn_norm=False, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = nn.LayerNorm(dim, eps, elementwise_affine=False)
        self.self_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm, eps)
        self.norm3 = nn.LayerNorm(dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim, num_heads, (-1, -1), qk_norm, eps)
        self.norm2 = nn.LayerNorm(dim, eps, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.empty(1, 6, dim))

    def forward(
        self,
        x,
        e,
        freqs,
        context,
        context_img_len=257,
        transformer_options={},
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, 6, C]
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        # assert e.dtype == torch.float32
        from backend.single_gpu_fastpaths import single_gpu_flag
        broadcast = (type(self) is WanAttentionBlock and e.ndim >= 4 and e.shape[1] > 1
                     and single_gpu_flag("remaining_experiments"))

        if e.ndim < 4:
            e = (cast_to_device(self.modulation, dtype=x.dtype, device=x.device) + e).chunk(6, dim=1)
        else:
            e = (cast_to_device(self.modulation, dtype=x.dtype, device=x.device).unsqueeze(0) + e).unbind(2)
        # assert e[0].dtype == torch.float32

        # self-attention
        y = self.self_attn(_frame_affine(self.norm1(x), e[0], e[1], broadcast), freqs, transformer_options=transformer_options)

        x = _frame_residual(x, y, e[2], broadcast)
        del y

        # cross-attention & ffn
        x = x + self.cross_attn(self.norm3(x), context, context_img_len=context_img_len)
        ffn_input = _frame_affine(self.norm2(x), e[3], e[4], broadcast)
        if single_gpu_flag("remaining_experiments"):
            from backend.nn.flux import run_native_mlp
            y = run_native_mlp(self.ffn, ffn_input)
        else:
            y = self.ffn(ffn_input)
        del ffn_input
        x = _frame_residual(x, y, e[5], broadcast)
        return x


class Head(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = nn.LayerNorm(dim, eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.empty(1, 2, dim))

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, C]
        """
        # assert e.dtype == torch.float32
        from backend.single_gpu_fastpaths import single_gpu_flag
        broadcast = (type(self) is Head and e.ndim >= 3 and e.shape[1] > 1
                     and single_gpu_flag("remaining_experiments"))
        if e.ndim < 3:
            e = (cast_to_device(self.modulation, dtype=x.dtype, device=x.device) + e.unsqueeze(1)).chunk(2, dim=1)
        else:
            e = (cast_to_device(self.modulation, dtype=x.dtype, device=x.device).unsqueeze(0) + e.unsqueeze(2)).unbind(2)

        x = self.head(_frame_affine(self.norm(x), e[0], e[1], broadcast))
        return x


class MLPProj(nn.Module):

    def __init__(self, in_dim, out_dim, flf_pos_embed_token_number=None):
        super().__init__()

        self.proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, in_dim), nn.GELU(), nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim))

        if flf_pos_embed_token_number is not None:
            self.emb_pos = nn.Parameter(torch.empty((1, flf_pos_embed_token_number, in_dim)))
        else:
            self.emb_pos = None

    def forward(self, image_embeds):
        if self.emb_pos is not None:
            image_embeds = image_embeds[:, : self.emb_pos.shape[1]] + cast_to_device(self.emb_pos[:, : image_embeds.shape[1]], dtype=image_embeds.dtype, device=image_embeds.device)

        clip_extra_context_tokens = self.proj(image_embeds)
        return clip_extra_context_tokens


class WanModel(nn.Module):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    def __init__(
        self,
        model_type="t2v",
        patch_size=(1, 2, 2),
        text_len=512,
        in_dim=16,
        dim=2048,
        ffn_dim=8192,
        freq_dim=256,
        text_dim=4096,
        out_dim=16,
        num_heads=16,
        num_layers=32,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=True,
        eps=1e-6,
        flf_pos_embed_token_number=None,
    ):

        super().__init__()

        assert model_type in ["t2v", "i2v"]
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # embeddings
        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

        # blocks
        cross_attn_type = "t2v_cross_attn" if model_type == "t2v" else "i2v_cross_attn"
        self.blocks = nn.ModuleList([WanAttentionBlock(cross_attn_type, dim, ffn_dim, num_heads, window_size, qk_norm, cross_attn_norm, eps) for _ in range(num_layers)])

        # head
        self.head = Head(dim, out_dim, patch_size, eps)

        d = dim // num_heads
        self.rope_embedder = EmbedND(dim=d, theta=10000.0, axes_dim=[d - 4 * (d // 6), 2 * (d // 6), 2 * (d // 6)])

        if model_type == "i2v":
            self.img_emb = MLPProj(1280, dim, flf_pos_embed_token_number=flf_pos_embed_token_number)
        else:
            self.img_emb = None

    def forward_orig(
        self,
        x,
        t,
        context,
        clip_fea=None,
        freqs=None,
        transformer_options={},
        _native_cache_options = None,
        _native_vision_stamp = None,
        **kwargs,
    ):

        # embeddings
        x = self.patch_embedding(x).to(x.dtype)
        grid_sizes = x.shape[2:]
        x = x.flatten(2).transpose(1, 2)

        # time embeddings
        e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t.flatten()).to(dtype=x[0].dtype))
        e = e.reshape(t.shape[0], -1, e.shape[-1])
        e0 = self.time_projection(e).unflatten(2, (6, self.dim))

        # Context is independent of the denoising timestep. Keep the original
        # projection and all ordinary calls when the sampler contract is absent.
        if _native_cache_options is not None:
            from backend.sampling.invariant_cache import cached_invariant
            context = cached_invariant(self, "wan_text_projection", context, _native_cache_options,
                                       lambda: self.text_embedding(context), dependencies=(self.text_embedding,), bounded=True)
        else:
            context = self.text_embedding(context)

        context_img_len = None
        if clip_fea is not None:
            if self.img_emb is not None:
                if _native_cache_options is not None and _native_vision_stamp is not None:
                    from backend.sampling.invariant_cache import cached_invariant
                    context_clip = cached_invariant(self.img_emb, "wan_vision_projection", clip_fea, _native_cache_options,
                        lambda: self.img_emb(clip_fea), geometry=(_native_vision_stamp,),
                        dependencies=(self.img_emb,), bounded=True)
                else:
                    context_clip = self.img_emb(clip_fea)  # bs x 257 x dim
                context = torch.concat([context_clip, context], dim=1)
            context_img_len = clip_fea.shape[-2]

        patches_replace = transformer_options.get("patches_replace", {})
        blocks_replace = patches_replace.get("dit", {})
        transformer_options["total_blocks"] = len(self.blocks)
        transformer_options["block_type"] = "double"
        shard = getattr(self, "_multi_gpu_shard_devices", None)
        from backend.execution.stages.cross_model_invariants import wan_context_scope
        from backend.memory.transfer.weight_prefetch import cached_module_filter_scope
        cache_scope = filter_scope = nullcontext()
        if _native_cache_options is not None:
            cache_scope = wan_context_scope(context, _native_cache_options, _native_vision_stamp)
            from backend.sampling.invariant_cache import cached_invariant_kind_available
            if cached_invariant_kind_available("wan_text_kv"):
                hints = {}
                def cached_modules(block):
                    if block not in hints:
                        hints[block] = _wan_cached_modules(block, context, _native_cache_options, x.device, x.dtype)
                    return hints[block]
                filter_scope = cached_module_filter_scope(cached_modules)
        stage_graph_enabled = False
        if _native_cache_options is not None and context_img_len is None:
            from backend.execution.stages.native_stage_graph import enabled as stage_graphs_enabled
            stage_graph_enabled = stage_graphs_enabled()
        skip_until = 0
        with cache_scope, filter_scope:
            for i, block in enumerate(self.blocks):
                if i < skip_until:
                    continue
                if shard and (shard_target := shard_boundary_device(shard, i)) is not None:
                    x, context, e0, freqs = (_shard_to(value, shard_target) for value in (x, context, e0, freqs))
                transformer_options["block_index"] = i
                if ("double_block", i) in blocks_replace:
    
                    def block_wrap(args):
                        out = {}
                        out["img"] = block(args["img"], context=args["txt"], e=args["vec"], freqs=args["pe"], context_img_len=context_img_len, transformer_options=args["transformer_options"])
                        return out
    
                    out = blocks_replace[("double_block", i)]({"img": x, "txt": context, "vec": e0, "pe": freqs, "transformer_options": transformer_options}, {"original_block": block_wrap})
                    x = out["img"]
                else:
                    with torch.cuda.device(x.device) if shard else nullcontext():
                        graphed = None
                        if stage_graph_enabled:
                            from backend.execution.stages.native_stage_graph import try_wan_stage_graph, resident_span_count
                            from backend.execution.stages.stage_runtime import try_stage_graph
                            span = (resident_span_count(self, self.blocks, i, x,
                                        block_type = WanAttentionBlock, native_forward=_NATIVE_WAN_BLOCK_FORWARD)
                                    if not shard and not patches_replace else 1)
                            graphed = try_stage_graph(block, x, lambda prefetch:
                                try_wan_stage_graph(self, block, i, x, e0, freqs, context,
                                                    transformer_options, prefetch = prefetch, span_count=span), count=span)
                            if graphed is not None:
                                skip_until = i + span
                                transformer_options["block_index"] = skip_until - 1
                        x = (run_stage(block, x, x, e=e0, freqs=freqs, context=context, context_img_len=context_img_len, transformer_options=transformer_options)
                             if graphed is None else graphed)
                        del graphed

        # head
        if shard:
            x = x.to(shard[0])
        x = self.head(x, e)

        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        return x

    def forward(self, x, timestep, context, clip_fea=None, time_dim_concat=None, transformer_options={}, **kwargs):
        bs, c, t, h, w = x.shape
        cache_options = None
        vision_stamp = None
        from backend.single_gpu_fastpaths import single_gpu_flag
        concat = args.dynamic_args.concat_latent
        latent_i2v = (self.model_type == "t2v" and self.in_dim == 36 and c == 16
                      and type(concat) is torch.Tensor and concat.ndim == 5
                      and concat.shape[0] == 1 and concat.shape[1] == 20
                      and tuple(concat.shape[2:]) == tuple(x.shape[2:]))
        # Modern latent-only I2V uses the same text cross-attention blocks.
        # These invariants depend on text/geometry, not the endpoint latent.
        t2v = self.model_type == "t2v" and (c == self.in_dim or latent_i2v) and clip_fea is None
        i2v = (single_gpu_flag("experimental_memory_optimizations") and self.model_type == "i2v"
               and c <= self.in_dim and type(clip_fea) is torch.Tensor and clip_fea.ndim == 3
               and clip_fea.device == x.device and clip_fea.shape[0] == bs
               and clip_fea.shape[-2] > 0 and self.img_emb is not None)
        if (type(self) is WanModel and (t2v or i2v) and time_dim_concat is None
                and getattr(self.forward, "__func__", None) is _NATIVE_WAN_FORWARD
                and getattr(self.forward_orig, "__func__", None) is _NATIVE_WAN_FORWARD_ORIG
                and type(self.rope_embedder) is EmbedND
                and getattr(self.rope_embedder.forward, "__func__", None) is _NATIVE_WAN_ROPE_FORWARD):
            from backend.execution.stages.cross_model_invariants import native_text_cache
            if native_text_cache(self, x, context, transformer_options, kwargs):
                if i2v:
                    from backend.sampling.invariant_cache import stable_vision_source
                    vision_stamp = stable_vision_source(self, clip_fea)
                if t2v or vision_stamp is not None:
                    cache_options = dict(transformer_options)

        if c < self.in_dim:
            assert args.dynamic_args.concat_latent is not None
            r = None
            if (latent_i2v and cache_options is not None and concat.device.type == "cpu"
                    and single_gpu_flag("experimental_memory_optimizations")):
                from backend.sampling.invariant_cache import cached_invariant, stable_reference_source
                stamp = stable_reference_source(self, concat, "wan_endpoint_source")
                if stamp is not None:
                    # Share the immutable transfer across CFG branches and
                    # denoising steps, but only within this sampling revision.
                    # A cache miss is the original required H2D operation.
                    r = cached_invariant(self, "wan_endpoint_transfer", x[:1], cache_options,
                                         lambda: concat.to(x), geometry_only=True,
                                         geometry=(stamp,), bounded=True)
            if r is None:
                r = args.dynamic_args.concat_latent.to(x)
            if x.shape[0] == 2 and r.shape[0] == 1:  # batch_cond_uncond
                r = r.expand(2, *r.shape[1:])
            x = torch.cat((x, r), dim=1)
            del r
            bs, c, t, h, w = x.shape

        x = pad_to_patch_size(x, self.patch_size)

        patch_size = self.patch_size
        t_len = (t + (patch_size[0] // 2)) // patch_size[0]
        h_len = (h + (patch_size[1] // 2)) // patch_size[1]
        w_len = (w + (patch_size[2] // 2)) // patch_size[2]

        if time_dim_concat is not None:
            time_dim_concat = pad_to_patch_size(time_dim_concat, self.patch_size)
            x = torch.cat([x, time_dim_concat], dim=2)
            t_len = (x.shape[2] + (patch_size[0] // 2)) // patch_size[0]

        def build_freqs():
            if (type(self) is WanModel and single_gpu_flag("remaining_experiments")
                    and getattr(self.forward, "__func__", None) is _NATIVE_WAN_FORWARD):
                separable = _separable_video_rope(self.rope_embedder, x, bs, (t_len, h_len, w_len))
                if separable is not None:
                    return separable
            img_ids = torch.zeros((t_len, h_len, w_len, 3), device=x.device, dtype=x.dtype)
            img_ids[:, :, :, 0] = img_ids[:, :, :, 0] + torch.linspace(0, t_len - 1, steps=t_len, device=x.device, dtype=x.dtype).reshape(-1, 1, 1)
            img_ids[:, :, :, 1] = img_ids[:, :, :, 1] + torch.linspace(0, h_len - 1, steps=h_len, device=x.device, dtype=x.dtype).reshape(1, -1, 1)
            img_ids[:, :, :, 2] = img_ids[:, :, :, 2] + torch.linspace(0, w_len - 1, steps=w_len, device=x.device, dtype=x.dtype).reshape(1, 1, -1)
            img_ids = repeat(img_ids, "t h w c -> b (t h w) c", b=bs)
    
            freqs = self.rope_embedder(img_ids).movedim(1, 2)
            return freqs

        if cache_options is not None:
            from backend.sampling.invariant_cache import cached_invariant
            freqs = cached_invariant(self.rope_embedder, "wan_rope", x, cache_options, build_freqs,
                                     geometry_only = True, geometry=(bs, t_len, h_len, w_len,
                                     tuple(self.rope_embedder.axes_dim), self.rope_embedder.theta),
                                     dependencies = (self.rope_embedder,), bounded=True)
            return self.forward_orig(x, timestep, context, clip_fea=clip_fea, freqs=freqs,
                                     transformer_options = transformer_options, _native_cache_options=cache_options,
                                     _native_vision_stamp = vision_stamp, **kwargs)[:, :, :t, :h, :w]
        freqs = build_freqs()
        return self.forward_orig(x, timestep, context, clip_fea=clip_fea, freqs=freqs, transformer_options=transformer_options, **kwargs)[:, :, :t, :h, :w]

    def unpatchify(self, x, grid_sizes):
        """Reconstruct video tensors from patch embeddings"""

        c = self.out_dim
        u = x
        b = u.shape[0]
        u = u[:, : math.prod(grid_sizes)].view(b, *grid_sizes, *self.patch_size, c)
        u = torch.einsum("bfhwpqrc->bcfphqwr", u)
        u = u.reshape(b, c, *[i * j for i, j in zip(grid_sizes, self.patch_size)])
        return u


_NATIVE_WAN_FORWARD = WanModel.forward
_NATIVE_WAN_FORWARD_ORIG = WanModel.forward_orig
_NATIVE_WAN_BLOCK_FORWARD = WanAttentionBlock.forward
_NATIVE_WAN_T2V_FORWARD = WanT2VCrossAttention.forward
_NATIVE_WAN_I2V_FORWARD = WanI2VCrossAttention.forward
_NATIVE_WAN_ROPE_FORWARD = EmbedND.forward


def _wan_cached_modules(block, context, options, device, dtype):
    from backend.sampling.invariant_cache import cached_invariant_available
    if (type(block) is not WanAttentionBlock
            or getattr(block.forward, "__func__", None) is not _NATIVE_WAN_BLOCK_FORWARD):
        return ()
    attention = block.cross_attn
    if (type(attention) is not WanT2VCrossAttention
            or getattr(attention.forward, "__func__", None) is not _NATIVE_WAN_T2V_FORWARD):
        return ()
    dependencies = (attention.k, attention.v, attention.norm_k)
    if not any(isinstance(getattr(layer, "weight", None), torch.Tensor)
               and layer.weight.device.type == "cpu" for layer in dependencies):
        return ()
    if not cached_invariant_available(attention, "wan_text_kv", context, options,
                                      geometry = (device, dtype), dependencies=dependencies):
        return ()
    return frozenset(dependencies)
