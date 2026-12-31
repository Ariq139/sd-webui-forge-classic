# https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/qwen_image21/model.py

from contextlib import nullcontext

import torch

from backend.multi_gpu.layout import shard_boundary_device
from backend.execution.stages.stage_runtime import run_stage
import torch.nn as nn
import torch.nn.functional as F

from backend import memory_management
from backend.args import dynamic_args
from backend.attention import attention_function
from backend.nn.flux import EmbedND, timestep_embedding, _shard_to
from backend.nn.qwen import TimestepEmbedding
from backend.operations import main_stream_worker, weights_manual_cast
from backend.operations_mixed_precision import linear_input_act
from backend.quant_ops import ck
from backend.utils import fp16_fix


class ZeroCenteredRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim))
        self.eps = eps

    def forward(self, x):
        w = memory_management.cast_to(self.weight, dtype=x.dtype, device=x.device) + 1.0
        return F.rms_norm(x.float(), w.shape, w, self.eps).to(x.dtype)


class TextProjection(nn.Module):
    def __init__(self, in_dim, hidden_size, eps=1e-6):
        super().__init__()
        self.text_norm = ZeroCenteredRMSNorm(in_dim, eps=eps)
        self.in_layer = nn.Linear(in_dim, hidden_size, bias=False)
        self.out_layer = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x):
        return self.out_layer(F.gelu(self.in_layer(self.text_norm(x)), approximate="tanh"))


class TimestepProjEmbeddings(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim, sample_proj_bias=False)

    def forward(self, timestep, dtype):
        return self.timestep_embedder(timestep_embedding(timestep.float(), 256).to(dtype))


class SwiGLUFeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, fused=True):
        super().__init__()
        self.fused = fused
        if fused:
            self.gate_up = nn.Linear(dim, 2 * hidden_dim, bias=False)
        else:
            self.proj = nn.Linear(dim, hidden_dim, bias=False)
            self.gate_layer = nn.Linear(dim, hidden_dim, bias=False)
        self.out = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        from backend.single_gpu_fastpaths import single_gpu_flag
        if type(self) is SwiGLUFeedForward and single_gpu_flag("experimental_memory_optimizations"):
            from backend.ops.bounded_native_mlp import try_mlp
            if self.fused:
                def gate_up(value):
                    gate, up = value.chunk(2, dim=-1)
                    return F.silu(gate).mul_(up)
                bounded = try_mlp(self, x, (self.gate_up,), self.out,
                                  gate_up, 3 * getattr(self.gate_up, "out_features", 0), allow_packed_last=False)
            else:
                bounded = try_mlp(self, x, (self.gate_layer, self.proj), self.out,
                                  lambda gate, up: F.silu(gate) * up, 4 * getattr(self.proj, "out_features", 0))
            if bounded is not None:
                return bounded
        if self.fused:
            return linear_input_act(self.out, self.gate_up(x), "swiglu")
        return self.out(F.silu(self.gate_layer(x)) * self.proj(x))


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head, eps=1e-6):
        super().__init__()
        self.heads = heads
        inner_dim = heads * dim_head
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(inner_dim, dim, bias=False)])
        self.norm_q = nn.RMSNorm(dim_head, eps=eps)
        self.norm_k = nn.RMSNorm(dim_head, eps=eps)

    def forward(self, x, pe, attn_fn, prefix_len, transformer_options={}):
        B, N, _ = x.shape
        q = self.to_q(x).view(B, N, self.heads, -1)
        k = self.to_k(x).view(B, N, self.heads, -1)
        v = self.to_v(x).view(B, N, self.heads, -1)

        q_scale, _, q_stream = weights_manual_cast(self.norm_q, q)
        k_scale, _, k_stream = weights_manual_cast(self.norm_k, k)
        with main_stream_worker(q_scale, None, q_stream), main_stream_worker(k_scale, None, k_stream):
            from backend.kernels.attention.ck_rope_policy import can_inplace_ck_rope
            inplace = type(self) is Attention and can_inplace_ck_rope(
                self, q, k, self.to_q, self.to_k, self.to_v,
                self.norm_q, self.norm_k)
            if inplace:
                q, k = ck.rms_rope_(q, k, pe, q_scale, k_scale, self.norm_q.eps)
            else:
                q, k = ck.rms_rope(q, k, pe, q_scale, k_scale, self.norm_q.eps)

        attended = attn_fn(q, k, v, self.heads)
        del q, k, v
        return self.to_out[0](attended)


def _split_rows(p):
    return p[-1:].unsqueeze(1), p[:-1].unsqueeze(1)


def _modulated_norm(norm, x, scale, prefix_len, zero):
    s_prefix, s_target = scale
    out = ck.adaln(x, s_target, zero, norm.eps)
    if prefix_len:
        out[:, :prefix_len] = ck.adaln(x[:, :prefix_len], s_prefix, zero, norm.eps)
    return out


def _gated_residual(x, y, gate, prefix_len):
    g_prefix, g_target = gate
    x[:, prefix_len:].addcmul_(y[:, prefix_len:], g_target)
    if prefix_len:
        x[:, :prefix_len].addcmul_(y[:, :prefix_len], g_prefix)
    return x


def _finish_residual(x, *, owned=False):
    # Match Forge's existing NaN/Inf semantics, not upstream clamp alone.
    # Only the native caller that owns the concatenated residual may opt in.
    if (owned and type(x) is torch.Tensor and x.is_cuda and x.dtype is torch.float16
            and x.is_contiguous() and not x.requires_grad and not torch.is_grad_enabled()):
        return x.nan_to_num_(nan=0.0, posinf=65504, neginf=-65504)
    return fp16_fix(x)


class QwenImage21TransformerBlock(nn.Module):
    def __init__(self, dim, num_attention_heads, attention_head_dim, mlp_ratio=3, eps=1e-6, fused_mlp=True):
        super().__init__()
        self.img_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = Attention(dim, num_attention_heads, attention_head_dim, eps=eps)
        self.img_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.img_mlp = SwiGLUFeedForward(dim, dim * mlp_ratio, fused=fused_mlp)

    def forward(self, x, mod, pe, attn_fn, prefix_len, transformer_options={}, *, _owned_residual=False, _prefix_context=None):
        scale1, gate1, scale2, gate2, zero = mod

        def compute(value, rope, attend, prefix, owned):
            value = _gated_residual(value, self.attn(_modulated_norm(self.img_norm1, value, scale1, prefix, zero), rope, attend, prefix, transformer_options), gate1, prefix)
            value = _gated_residual(value, self.img_mlp(_modulated_norm(self.img_norm2, value, scale2, prefix, zero)), gate2, prefix)
            return _finish_residual(value, owned=owned)

        if _owned_residual and _prefix_context is not None:
            from backend.model_specific.qwen.qwen21_prefix_cache import run_prefix_block
            return run_prefix_block(self, x, pe, attn_fn, prefix_len, transformer_options,
                                    _prefix_context, compute, attention_function)
        return compute(x, pe, attn_fn, prefix_len, _owned_residual)


class LastLayer(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.linear = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim, eps, elementwise_affine=False)

    def forward(self, x, temb):
        scale = self.linear(F.silu(temb)).unsqueeze(1)
        return ck.adaln(x, scale, torch.zeros_like(scale[:1]), self.norm.eps)


def block_causal_attention(segments, transformer_options={}):

    def attn(q, k, v, heads, preferred_attention=None):
        outs = [attention_function(q[:, start:end].flatten(2), k[:, :end].flatten(2), v[:, :end].flatten(2), heads, mask=mask, causal=mask is not None, transformer_options=transformer_options, preferred_attention=preferred_attention) for start, end, mask in segments]
        return torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]

    return attn


class QwenImage21Transformer2DModel(nn.Module):
    def __init__(
        self,
        in_channels=64,
        out_channels=64,
        num_layers=32,
        attention_head_dim=128,
        num_attention_heads=32,
        context_in_dim=4096,
        mlp_ratio=3,
        axes_dims_rope=(16, 56, 56),
        eps=1e-6,
        fused_mlp=True,
    ):
        super().__init__()

        self.out_channels = out_channels
        self.inner_dim = num_attention_heads * attention_head_dim

        self.pe_embedder = EmbedND(dim=attention_head_dim, theta=10000, axes_dim=list(axes_dims_rope))
        self.time_text_embed = TimestepProjEmbeddings(self.inner_dim)
        self.txt_in = TextProjection(context_in_dim, self.inner_dim, eps=eps)
        self.img_in = nn.Linear(in_channels, self.inner_dim, bias=False)

        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(self.inner_dim, 4 * self.inner_dim, bias=False))

        self.transformer_blocks = nn.ModuleList([QwenImage21TransformerBlock(self.inner_dim, num_attention_heads, attention_head_dim, mlp_ratio=mlp_ratio, eps=eps, fused_mlp=fused_mlp) for _ in range(num_layers)])

        self.norm_out = LastLayer(self.inner_dim, eps=eps)
        self.proj_out = nn.Linear(self.inner_dim, out_channels, bias=False)

    def build_sequence(self, x: torch.Tensor, context: torch.Tensor, ref_latents: list[torch.Tensor], image_slots: list[int], *, _cache_options=None):
        if _cache_options is not None:
            from backend.sampling.invariant_cache import cached_invariant
            txt = cached_invariant(self, "qwen21_text_projection", context, _cache_options,
                                   lambda: self.txt_in(context), dependencies=(self.txt_in,), bounded=True)
            n, h, w = txt.shape[1], x.shape[-2], x.shape[-1]
            pe, mask = cached_invariant(self.pe_embedder, "qwen21_text_geometry", x, _cache_options,
                lambda: _txt2img_geometry(self.pe_embedder, x, n),
                geometry_only = True, geometry=(n, h, w, tuple(self.pe_embedder.axes_dim), self.pe_embedder.theta),
                dependencies = (self.pe_embedder,), bounded=True)
            image = self.img_in(x.flatten(2).transpose(1, 2).to(x))
            return torch.cat((txt, image), dim=1), pe, [(0, n, mask), (n, n + h * w, None)]
        txt = self.txt_in(context)
        slots = (image_slots + [txt.shape[1]] * len(ref_latents))[: len(ref_latents)]
        bounds = [0] + slots + [txt.shape[1]]

        parts, ids, segments = [], [], []
        pos, length = 0, 0
        for (start, end), img in zip(zip(bounds[:-1], bounds[1:]), ref_latents + [x]):
            n = end - start
            if n > 0:
                parts.append(txt[:, start:end])
                ids.append(torch.arange(pos, pos + n, device=x.device, dtype=torch.float32).unsqueeze(1).expand(n, 3))
                segments.append((length, length + n, torch.ones((n, length + n), dtype=torch.bool, device=x.device).tril(length)))
                pos += n
                length += n
            h, w = img.shape[-2:]

            if x.size(0) > 1 and img is not x:
                img = img.expand(x.shape[0], *img.shape[1:])

            parts.append(self.img_in(img.flatten(2).transpose(1, 2).to(x)))
            hh = torch.arange(h, device=x.device, dtype=torch.float32) - (h - h // 2) + 0.5 * (h % 2 - x.shape[-2] % 2)
            ww = torch.arange(w, device=x.device, dtype=torch.float32) - (w - w // 2) + 0.5 * (w % 2 - x.shape[-1] % 2)
            ids.append(torch.stack([torch.full((h, w), pos, device=x.device, dtype=torch.float32), hh[:, None].expand(h, w), ww[None, :].expand(h, w)], dim=-1).flatten(0, 1))
            segments.append((length, length + h * w, None))
            pos += max(h, w)
            length += h * w

        pe = self.pe_embedder(torch.cat(ids, dim=0).unsqueeze(0)).transpose(1, 2).contiguous()
        return torch.cat(parts, dim=1), pe, segments

    def forward(self, x, timesteps, context, ref_latents=None, image_slots=None, transformer_options={}, **kwargs):
        B, C, H, W = x.shape
        dtype = x.dtype
        ref_latents = list(dynamic_args.ref_latents or [])
        image_slots = list(dynamic_args.image_slots or [])

        cache_options = None
        if (type(self) is QwenImage21Transformer2DModel and not ref_latents and not image_slots
                and getattr(self.forward, "__func__", None) is _NATIVE_MODEL_FORWARD
                and getattr(self.build_sequence, "__func__", None) is _NATIVE_BUILD_SEQUENCE
                and type(self.pe_embedder) is EmbedND
                and getattr(self.pe_embedder.forward, "__func__", None) is _NATIVE_QWEN21_ROPE):
            from backend.execution.stages.cross_model_invariants import native_text_cache
            if native_text_cache(self, x, context, transformer_options, kwargs):
                cache_options = dict(transformer_options)
        if cache_options is None:
            hidden_states, pe, segments = self.build_sequence(x, context, ref_latents, image_slots)
        else:
            hidden_states, pe, segments = self.build_sequence(x, context, ref_latents, image_slots,
                                                               _cache_options = cache_options)
        # build_sequence's native torch.cat owns fresh residual storage.
        # A replacement block or observable extension may retain its inputs;
        # keep the original out-of-place cleanup for those contracts.
        owned_residual = _native_owned_residuals(
            self, hidden_states, ref_latents, image_slots, transformer_options, kwargs)
        prefix_len = hidden_states.shape[1] - H * W
        patches = transformer_options.get("patches", {})
        for p in patches.get("post_input", []):
            out = p({"img": hidden_states, "pe": pe, "transformer_options": transformer_options})
            hidden_states, pe = out["img"], out.get("pe", pe)

        t = ((timesteps * 1000).to(dtype) / 1000).to(dtype)
        temb = self.time_text_embed(torch.cat([t, t.new_zeros(1)]), dtype)
        scale1, gate1, scale2, gate2 = self.modulation(temb).chunk(4, dim=-1)
        mod = (_split_rows(scale1), _split_rows(gate1.tanh()), _split_rows(scale2), _split_rows(gate2.tanh()), torch.zeros_like(scale1[:1, None]))

        blocks_replace = transformer_options.get("patches_replace", {}).get("dit", {})

        transformer_options["total_blocks"] = len(self.transformer_blocks)
        transformer_options["block_type"] = "single"

        shard = getattr(self, "_multi_gpu_shard_devices", None)
        stage_graph_enabled = False
        if cache_options is not None:
            from backend.execution.stages.native_stage_graph import enabled as stage_graphs_enabled
            stage_graph_enabled = stage_graphs_enabled()
        skip_until = 0
        for i, block in enumerate(self.transformer_blocks):
            if i < skip_until:
                continue
            if shard and (shard_target := shard_boundary_device(shard, i)) is not None:
                hidden_states, pe, mod = (_shard_to(value, shard_target) for value in (hidden_states, pe, mod))
                segments = [_shard_to(segment, shard_target) for segment in segments]
            transformer_options["block_index"] = i
            attn_fn = block_causal_attention(segments, transformer_options)
            if ("single_block", i) in blocks_replace:

                def block_wrap(args):
                    return {"img": block(args["img"], mod, args["pe"], attn_fn, prefix_len, args["transformer_options"])}

                args = {"img": hidden_states, "vec": temb.to(hidden_states.device) if shard else temb, "pe": pe, "mod": mod, "attn_fn": attn_fn, "prefix_len": prefix_len, "transformer_options": transformer_options}
                hidden_states = blocks_replace[("single_block", i)](args, {"original_block": block_wrap})["img"]
            else:
                with torch.cuda.device(hidden_states.device) if shard else nullcontext():
                    graphed = None
                    if stage_graph_enabled:
                        from backend.execution.stages.native_stage_graph import try_qwen21_stage_graph, resident_span_count
                        from backend.execution.stages.stage_runtime import try_stage_graph
                        span = resident_span_count(self, self.transformer_blocks, i, hidden_states,
                            block_type = QwenImage21TransformerBlock, native_forward=_NATIVE_BLOCK_FORWARD) if not shard and not blocks_replace and not patches else 1
                        graphed = try_stage_graph(block, hidden_states, lambda prefetch:
                            try_qwen21_stage_graph(self, block, i, hidden_states, mod, pe, segments,
                                                   prefix_len, transformer_options, prefetch = prefetch, span_count=span), count=span)
                    if graphed is not None:
                        hidden_states = graphed
                        skip_until = i + span
                        transformer_options["block_index"] = skip_until - 1
                    elif (owned_residual and type(block) is QwenImage21TransformerBlock
                            and getattr(block.forward, "__func__", None) is _NATIVE_BLOCK_FORWARD):
                        prefix_context = ((context, cache_options,
                                           (H, W, tuple(self.pe_embedder.axes_dim), self.pe_embedder.theta))
                                          if cache_options is not None else None)
                        hidden_states = run_stage(block, hidden_states, hidden_states, mod, pe, attn_fn,
                                                  prefix_len, transformer_options, _owned_residual = True,
                                                  _prefix_context = prefix_context)
                    else:
                        # A changed/replaced stage ends the ownership proof.
                        owned_residual = False
                        hidden_states = run_stage(block, hidden_states, hidden_states, mod, pe, attn_fn, prefix_len, transformer_options)
                    del graphed
            for p in patches.get("single_block", []):
                hidden_states = p({"img": hidden_states, "x": x.to(hidden_states.device) if shard else x, "block_index": i, "transformer_options": transformer_options})["img"]

        if shard:
            hidden_states = hidden_states.to(shard[0])
        hidden_states = self.norm_out(hidden_states[:, prefix_len:], temb[:-1])
        hidden_states = self.proj_out(hidden_states)
        return hidden_states.transpose(1, 2).reshape(B, self.out_channels, H, W)


def _txt2img_geometry(embedder, x, n):
    h, w = x.shape[-2:]
    text_ids = torch.arange(n, device=x.device, dtype=torch.float32).unsqueeze(1).expand(n, 3)
    hh = torch.arange(h, device=x.device, dtype=torch.float32) - (h - h // 2)
    ww = torch.arange(w, device=x.device, dtype=torch.float32) - (w - w // 2)
    image_ids = torch.stack([torch.full((h, w), n, device=x.device, dtype=torch.float32),
                             hh[:, None].expand(h, w), ww[None, :].expand(h, w)], dim=-1).flatten(0, 1)
    pe = embedder(torch.cat((text_ids, image_ids), dim=0).unsqueeze(0)).transpose(1, 2).contiguous()
    return pe, torch.ones((n, n), dtype=torch.bool, device=x.device).tril()


_NATIVE_QWEN21_ROPE = EmbedND.forward
_NATIVE_BUILD_SEQUENCE = QwenImage21Transformer2DModel.build_sequence
_NATIVE_MODEL_FORWARD = QwenImage21Transformer2DModel.forward
_NATIVE_BLOCK_FORWARD = QwenImage21TransformerBlock.forward
_NATIVE_ATTENTION_FORWARD = Attention.forward
_NATIVE_MLP_FORWARD = SwiGLUFeedForward.forward
_NATIVE_RESIDUAL_OPTIONS = frozenset({"cond_or_uncond", "sigmas", "cond_mark", "cond_indices",
                                      "uncond_indices", "sampling_sigmas"})


def _native_owned_residuals(model, hidden, refs, slots, options, kwargs):
    """Admit only the native, unobserved FP16 txt2img residual chain."""
    from backend.single_gpu_fastpaths import single_gpu_flag
    if (not single_gpu_flag("remaining_experiments")
            or type(model) is not QwenImage21Transformer2DModel
            or getattr(model.forward, "__func__", None) is not _NATIVE_MODEL_FORWARD
            or getattr(model.build_sequence, "__func__", None) is not _NATIVE_BUILD_SEQUENCE
            or type(hidden) is not torch.Tensor or not hidden.is_cuda
            or hidden.dtype is not torch.float16 or not hidden.is_contiguous()
            or hidden.requires_grad or model.training or torch.is_grad_enabled()
            or refs or slots or getattr(model, "_multi_gpu_shard_devices", None)
            or dynamic_args.context_handler is not None or kwargs.get("control") is not None
            or type(options) is not dict or options.keys() - _NATIVE_RESIDUAL_OPTIONS
            or torch.version.hip or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled(hidden.device.type)):
        return False
    from backend.sampling.invariant_cache import cache_dependencies_safe
    if not cache_dependencies_safe(model):
        return False
    return all(type(block) is QwenImage21TransformerBlock
               and getattr(block.forward, "__func__", None) is _NATIVE_BLOCK_FORWARD
               and type(block.attn) is Attention
               and getattr(block.attn.forward, "__func__", None) is _NATIVE_ATTENTION_FORWARD
               and type(block.img_mlp) is SwiGLUFeedForward
               and getattr(block.img_mlp.forward, "__func__", None) is _NATIVE_MLP_FORWARD
               for block in model.transformer_blocks)
