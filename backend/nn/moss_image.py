# https://github.com/Comfy-Org/ComfyUI/blob/v0.42.0/comfy/ldm/moss_image/model.py

from contextlib import nullcontext

import torch

from backend.multi_gpu.layout import shard_boundary_device
from backend.execution.stages.stage_runtime import run_stage
import torch.nn as nn

from backend.args import dynamic_args
from backend.attention import attention_function
from backend.nn.flux import EmbedND, timestep_embedding, _shard_to
from backend.operations import main_stream_worker, weights_manual_cast
from backend.operations_mixed_precision import linear_input_act
from backend.quant_ops import ck
from backend.utils import fp16_fix, resize_to_batch_size


def situ(hidden, gate):
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def modulated_rms_norm(x, norm, scale, shift):
    weight, _, stream = weights_manual_cast(norm, x)
    with main_stream_worker(weight, None, stream):
        return ck.rms_adaln(x, weight * (1 + scale) - 1, shift, norm.eps)


def gated_residual(x, y, gate):
    return x.addcmul_(y, gate)


def modulate(x, norm, mod, i, ref):
    if ref is None:
        return modulated_rms_norm(x, norm, mod[i + 1], mod[i])
    s, ref_mod = ref[0], ref[1]
    return torch.cat((modulated_rms_norm(x[:, :s], norm, mod[i + 1], mod[i]), modulated_rms_norm(x[:, s:], norm, ref_mod[i + 1], ref_mod[i])), dim=1)


def residual(x, y, mod, i, ref):
    if ref is None:
        return gated_residual(x, y, mod[i])
    s, ref_mod = ref[0], ref[1]
    gated_residual(x[:, :s], y[:, :s], mod[i])
    gated_residual(x[:, s:], y[:, s:], ref_mod[i])
    return x


def attention(q, k, v, q_norm, k_norm, pe, heads, transformer_options={}, ref_kv=None, kv_out=None):
    B, N, _ = q.shape
    q = q.view(B, N, heads, -1)
    k = k.view(B, N, heads, -1)
    q_scale, _, q_stream = weights_manual_cast(q_norm, q)
    k_scale, _, k_stream = weights_manual_cast(k_norm, k)
    with main_stream_worker(q_scale, None, q_stream), main_stream_worker(k_scale, None, k_stream):
        q, k = ck.rms_rope_split_half(q, k, pe, q_scale, k_scale, q_norm.eps)
    q, k, v = q.flatten(2), k.flatten(2), v.flatten(2)
    if kv_out is not None:
        kv_out[:, 0].copy_(k)
        kv_out[:, 1].copy_(v)
    if ref_kv is not None:
        k = torch.cat((k, ref_kv[:, 0]), dim=1)
        v = torch.cat((v, ref_kv[:, 1]), dim=1)
    return attention_function(q, k, v, heads, transformer_options=transformer_options)


class TextBlock(nn.Module):
    def __init__(self, dim, ffn_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.norm1 = nn.RMSNorm(dim, eps=1e-6)
        self.norm2 = nn.RMSNorm(dim, eps=1e-6)
        self.q_norm = nn.RMSNorm(dim // num_heads, eps=1e-6)
        self.k_norm = nn.RMSNorm(dim // num_heads, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn_gate = nn.Linear(dim, ffn_dim)
        self.ffn_up = nn.Linear(dim, ffn_dim)
        self.ffn_down = nn.Linear(ffn_dim, dim)

    def forward(self, x, pe, transformer_options={}):
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        x = x + self.proj(attention(q, k, v, self.q_norm, self.k_norm, pe, self.num_heads, transformer_options))
        del q, k, v
        y = self.norm2(x)
        return x + self.ffn_down(situ(self.ffn_up(y), self.ffn_gate(y)))


class TextEmbedder(nn.Module):
    def __init__(self, text_dim, dim, ffn_dim, num_heads):
        super().__init__()
        self.proj = nn.Linear(text_dim, dim)
        self.blocks = nn.ModuleList([TextBlock(dim, ffn_dim, num_heads) for _ in range(2)])

    def forward(self, x, pe, transformer_options={}):
        x = self.proj(x)
        for block in self.blocks:
            x = block(x, pe, transformer_options)
        return x


class Block(nn.Module):
    def __init__(self, dim, ffn_dim, num_heads, fused_qkv=False):
        super().__init__()
        self.num_heads = num_heads
        self.fused_qkv = fused_qkv
        self.norm1 = nn.RMSNorm(dim, eps=1e-6)
        self.norm2 = nn.RMSNorm(dim, eps=1e-6)
        self.q_norm = nn.RMSNorm(dim // num_heads, eps=1e-6)
        self.k_norm = nn.RMSNorm(dim // num_heads, eps=1e-6)
        names = ("qkv", "o") if fused_qkv else ("q", "k", "v", "o")
        self.proj = nn.ModuleDict({name: nn.Linear(dim, 3 * dim if name == "qkv" else dim, bias=False) for name in names})
        self.proj["ffn_up_gate"] = nn.Linear(dim, 2 * ffn_dim, bias=False)
        self.proj["ffn_down"] = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x, mod, pe, transformer_options={}, ref=None, ref_kv=None, kv_out=None):
        y = modulate(x, self.norm1, mod, 0, ref)
        if self.fused_qkv:
            q, k, v = self.proj["qkv"](y).chunk(3, dim=-1)
        else:
            q, k, v = self.proj["q"](y), self.proj["k"](y), self.proj["v"](y)
        del y
        out = attention(q, k, v, self.q_norm, self.k_norm, pe, self.num_heads, transformer_options, ref_kv, kv_out)
        del q, k, v
        x = residual(x, self.proj["o"](out), mod, 2, ref)
        del out
        y = modulate(x, self.norm2, mod, 3, ref)
        from backend.single_gpu_fastpaths import single_gpu_flag
        bounded = None
        if type(self) is Block and ref is None and ref_kv is None and kv_out is None and single_gpu_flag("experimental_memory_optimizations"):
            from backend.ops.bounded_native_mlp import try_mlp
            bounded = try_mlp(self, y, (self.proj["ffn_up_gate"],), self.proj["ffn_down"],
                              lambda value: situ(*value.chunk(2, dim=-1)),
                              3 * getattr(self.proj["ffn_up_gate"], "out_features", 0), allow_packed_last=False)
        if bounded is None:
            y = self.proj["ffn_up_gate"](y)
            bounded = linear_input_act(self.proj["ffn_down"], y, "situ")
        z = residual(x, bounded, mod, 5, ref)
        del x, y, bounded
        return fp16_fix(z)


class MOSSImage(nn.Module):
    def __init__(self, dim=3072, ffn_dim=8192, num_heads=24, num_layers=42, text_dim=4096, latent_channels=128, fused_qkv=False):
        super().__init__()
        self.latent_channels = latent_channels
        head_dim = dim // num_heads
        self.pe_embedder = EmbedND(dim=head_dim, theta=10000, axes_dim=[head_dim // 4] * 4)
        self.video_embedder = nn.Linear(latent_channels, dim)
        self.text_embedder = TextEmbedder(text_dim, dim, ffn_dim, num_heads)
        self.time_embedding = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.shared_block_modulation = nn.Linear(dim, 6 * dim)
        self.layers = nn.ModuleList([Block(dim, ffn_dim, num_heads, fused_qkv=fused_qkv) for _ in range(num_layers)])
        self.final_norm_video = nn.RMSNorm(dim, eps=1e-6)
        self.final_linear_video = nn.Linear(dim, latent_channels, bias=False)
        self.video_head_modulation = nn.Linear(dim, 2 * dim)

    def rope(self, h, w, text_len, device, ref_shapes=(), f_offset=0):
        n = h * w + text_len
        ids = torch.zeros(n + sum(rh * rw for rh, rw in ref_shapes), 4, device=device, dtype=torch.float32)
        ids[: h * w, 1] = text_len + f_offset
        ids[: h * w, 2] = (torch.arange(h, device=device, dtype=torch.float32) - (h - 1) / 2).repeat_interleave(w)
        ids[: h * w, 3] = (torch.arange(w, device=device, dtype=torch.float32) - (w - 1) / 2).repeat(h)
        ids[h * w : n, 1] = torch.arange(text_len, device=device, dtype=torch.float32) + f_offset
        for i, (rh, rw) in enumerate(ref_shapes):
            ref = ids[n : n + rh * rw]
            ref[:, 0] = i + 1
            ref[:, 2] = (torch.arange(rh, device=device, dtype=torch.float32) - (rh - 1) / 2).repeat_interleave(rw)
            ref[:, 3] = (torch.arange(rw, device=device, dtype=torch.float32) - (rw - 1) / 2).repeat(rh)
            n += rh * rw
        return self.pe_embedder(ids.unsqueeze(0)).transpose(1, 2).contiguous()

    def preprocess_refs(self, refs, transformer_options={}, *, _host_cache=False):
        batch = max(ref.shape[0] for ref in refs)
        x = torch.cat([self.video_embedder(resize_to_batch_size(ref, batch).flatten(2).transpose(1, 2)) for ref in refs], dim=1)
        pe = self.rope(0, 0, 0, x.device, [ref.shape[-2:] for ref in refs])
        vec = self.time_embedding(timestep_embedding(torch.zeros(1, device=x.device), 256).to(x.dtype))
        mod = self.shared_block_modulation(vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
        kv = None
        if _host_cache:
            from backend.model_specific.moss.moss_reference_tier import allocate_host_reference
            kv = allocate_host_reference(x, len(self.layers))
        if kv is None:
            kv = x.new_empty((x.shape[0], len(self.layers), 2) + x.shape[1:])
        host = kv.device.type == "cpu" and x.is_cuda
        shard = getattr(self, "_multi_gpu_shard_devices", None)
        page = None
        if host and not shard and attention is _NATIVE_MOSS_ATTENTION:
            from backend.model_specific.moss.moss_reference_tier import allocate_reference_page
            page = allocate_reference_page(kv[:, 0], x.device)
        for i, block in enumerate(self.layers):
            if shard and (shard_target := shard_boundary_device(shard, i)) is not None:
                x, mod, pe = (_shard_to(value, shard_target) for value in (x, mod, pe))
            with torch.cuda.device(x.device) if shard else nullcontext():
                if host:
                    # One writable slot on the current stream; blocking
                    # D2H publishes each completed layer before reuse.
                    tile = page.view(kv[:, i], x.device) if page is not None else None
                    if tile is None:
                        tile = x.new_empty((x.shape[0], 2, *x.shape[1:]))
                    x = block(x, mod, pe, transformer_options, None, None, tile)
                    kv[:, i].copy_(tile, non_blocking=False)
                    del tile
                else:
                    x = block(x, mod, pe, transformer_options, None, None, kv[:, i])
        return kv

    def forward(self, x, timestep, context, transformer_options={}, **kwargs):
        from backend.execution.stages.extended_stage_graphs import requested, try_moss_graph
        from backend.execution.stages.stage_runtime import try_stage_graph
        stage_graph = requested(self, transformer_options, kwargs.keys() <= {"control"} and kwargs.get("control") is None)
        B, _, H, W = x.shape
        dtype, device = x.dtype, x.device
        transformer_options = transformer_options.copy()
        text_len = context.shape[1]

        method: str = dynamic_args.moss_reference_method
        ref_latents: list[torch.Tensor] = dynamic_args.ref_latents

        host_ref = False
        if ref_latents and method not in ("index", "index_timestep_zero", None):
            from backend.model_specific.moss.moss_reference_tier import reference_stamp
            stamp = reference_stamp(self, x, ref_latents, method, transformer_options, kwargs)
            ref_kv = dynamic_args.get("moss_ref_kv", None)
            if ref_kv is not None:
                old_stamp = getattr(ref_kv, "_forge_reference_stamp", None)
                if old_stamp != stamp and (old_stamp is not None or stamp is not None):
                    dynamic_args.moss_ref_kv = ref_kv = None
            if ref_kv is None:
                sources = [ref.to(device=device, dtype=dtype) for ref in ref_latents]
                if stamp is not None:
                    ref_kv = self.preprocess_refs(sources, _host_cache=True)
                    ref_kv._forge_reference_stamp = stamp
                else:
                    ref_kv = self.preprocess_refs(sources)
                del sources
                dynamic_args.moss_ref_kv = ref_kv
            host_ref = (stamp is not None and ref_kv.device.type == "cpu" and device.type == "cuda"
                        and getattr(ref_kv, "_forge_reference_stamp", None) == stamp)
            if not host_ref:
                ref_kv = ref_kv.expand(B, -1, -1, -1, -1) if ref_kv.shape[0] == 1 and B > 1 else resize_to_batch_size(ref_kv, B)
            refs = []
        else:
            ref_kv = None
            refs = [resize_to_batch_size(ref.to(device=device, dtype=dtype), B) for ref in ref_latents]
        use_refs = bool(refs)

        f_offset = -text_len if ((use_refs or ref_kv is not None) and method != "index_timestep_zero_text_start") else 0
        pe = self.rope(H, W, text_len, device, [ref.shape[-2:] for ref in refs], f_offset)

        vec = self.time_embedding(timestep_embedding(timestep, 256).to(dtype))
        mod = self.shared_block_modulation(vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
        head_shift, head_scale = self.video_head_modulation(vec).unflatten(-1, (2, -1)).unsqueeze(2).unbind(1)

        ref = None
        if use_refs and method != "index":
            ref_vec = self.time_embedding(timestep_embedding(torch.zeros_like(timestep), 256).to(dtype))
            ref = (H * W + text_len, self.shared_block_modulation(ref_vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1))

        from backend.execution.stages.cross_model_invariants import native_text_cache
        from backend.single_gpu_fastpaths import single_gpu_flag
        if (single_gpu_flag("experimental_memory_optimizations") and type(self) is MOSSImage
                and getattr(self.forward, "__func__", None) is _NATIVE_MOSS_FORWARD
                and getattr(self.rope, "__func__", None) is _NATIVE_MOSS_ROPE
                and not ref_latents and native_text_cache(self, x, context, transformer_options, kwargs)):
            from backend.sampling.invariant_cache import cached_invariant
            txt = cached_invariant(self, "moss_text_features", context, transformer_options,
                lambda: self.text_embedder(context, pe[:, H * W : H * W + text_len], transformer_options),
                bounded = True, geometry=(H, W, text_len, f_offset, tuple(self.pe_embedder.axes_dim), self.pe_embedder.theta),
                dependencies = (self.text_embedder, self.pe_embedder))
        else:
            txt = self.text_embedder(context, pe[:, H * W : H * W + text_len], transformer_options)
        x = torch.cat([self.video_embedder(x.flatten(2).transpose(1, 2)), txt] + [self.video_embedder(r.flatten(2).transpose(1, 2)) for r in refs], dim=1)
        del txt, refs

        blocks_replace = transformer_options.get("patches_replace", {}).get("dit", {})
        transformer_options["total_blocks"] = len(self.layers)
        transformer_options["block_type"] = "single"
        shard = getattr(self, "_multi_gpu_shard_devices", None)
        page = None
        if host_ref and not shard and not blocks_replace and attention is _NATIVE_MOSS_ATTENTION:
            from backend.model_specific.moss.moss_reference_tier import allocate_reference_page
            page = allocate_reference_page(ref_kv[:, 0], x.device)
        for i, block in enumerate(self.layers):
            if shard and (shard_target := shard_boundary_device(shard, i)) is not None:
                x, mod, pe, ref, vec = (_shard_to(value, shard_target) for value in (x, mod, pe, ref, vec))
            transformer_options["block_index"] = i
            if stage_graph and ref is None and ref_kv is None:
                graphed = try_stage_graph(block, x, lambda prefetch:
                    try_moss_graph(self, block, i, x, mod, pe, transformer_options, prefetch=prefetch))
                if graphed is not None:
                    x = graphed
                    del graphed
                    continue
            if host_ref:
                from backend.model_specific.moss.moss_reference_tier import reference_block
                ref_kv_i = reference_block(ref_kv, i, B, x.device, page)
            else:
                ref_kv_i = None if ref_kv is None else ref_kv[:, i].to(x.device) if shard else ref_kv[:, i]
            if ("single_block", i) in blocks_replace:

                def block_wrap(args):
                    return {"img": block(args["img"], args["mod"], args["pe"], args["transformer_options"], args["ref"], args["ref_kv"])}

                x = blocks_replace[("single_block", i)]({"img": x, "vec": vec, "mod": mod, "pe": pe, "ref": ref, "ref_kv": ref_kv_i, "transformer_options": transformer_options}, {"original_block": block_wrap})["img"]
            else:
                with torch.cuda.device(x.device) if shard else nullcontext():
                    x = run_stage(block, x, x, mod, pe, transformer_options, ref, ref_kv_i)
            del ref_kv_i

        if shard:
            x = x.to(shard[0])
        out = self.final_linear_video(modulated_rms_norm(x[:, : H * W], self.final_norm_video, head_scale, head_shift))
        return out.transpose(1, 2).reshape(B, self.latent_channels, H, W)


_NATIVE_MOSS_FORWARD = MOSSImage.forward
_NATIVE_MOSS_ROPE = MOSSImage.rope
_NATIVE_MOSS_PREPROCESS = MOSSImage.preprocess_refs
_NATIVE_MOSS_BLOCK = Block.forward
_NATIVE_MOSS_ATTENTION = attention
