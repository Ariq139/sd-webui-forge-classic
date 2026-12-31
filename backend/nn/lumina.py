# https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/lumina/model.py
# Reference: https://github.com/Alpha-VLLM/Lumina-Image-2.0

import math
from contextlib import nullcontext

import torch

from backend.multi_gpu.layout import shard_boundary_device
from backend.execution.stages.stage_runtime import run_stage
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat

from backend.attention import attention_function, attention_pytorch
from backend.nn.flux import EmbedND
from backend.operations import main_stream_worker, weights_manual_cast
from backend.quant_ops import ck
from backend.sampling.invariant_cache import cached_invariant, invariants_enabled, native_bound_method
from backend.quantization.layouts.activation_quantization import shared_activation_scope
from backend.memory.transfer.weight_prefetch import weight_prefetch_scope
from backend.kernels.fusion.fused_pointwise import silu_gate, scale_modulation, norm_scale, post_norm_gated_residual
from backend.single_gpu_fastpaths import dense_tokenwise_head, device_flag, single_gpu_flag, uniform_unpatchify
from backend.sampling.invariant_cache import cache_dependencies_safe
from backend.operations_mixed_precision import try_native_int8_input_act
from backend.kernels.attention.native_gqa import try_compact_gqa
from backend.quantization.packing.gate_up_packing import try_packed_gate_up
from backend.utils import fp16_fix as clamp_fp16
from backend.utils import pad_to_patch_size


_NATIVE_ROPE_FORWARD = EmbedND.forward


def modulate(x, scale):
    return scale_modulation(x, scale)


def timestep_embedding(timesteps, dim, max_period=10000, repeat_only=False):
    if not repeat_only:
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device) / half)
        args = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    else:
        embedding = repeat(timesteps, "b -> b d", d=dim)
    return embedding


class TimestepEmbedder(nn.Module):

    def __init__(self, hidden_size, frequency_embedding_size=256, output_size=None):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, output_size or hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, t, dtype, **kwargs):
        t_freq = timestep_embedding(t, self.frequency_embedding_size).to(dtype)
        t_emb = self.mlp(t_freq)
        return t_emb


class JointAttention(nn.Module):

    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, qk_norm: bool, out_bias: bool = False):
        super().__init__()
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        self.n_local_heads = n_heads
        self.n_local_kv_heads = self.n_kv_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = dim // n_heads
        self.qk_norm = qk_norm

        self.qkv = nn.Linear(dim, (n_heads + self.n_kv_heads + self.n_kv_heads) * self.head_dim, bias=False)
        self.out = nn.Linear(n_heads * self.head_dim, dim, bias=out_bias)

        if qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim, elementwise_affine=True)
            self.k_norm = nn.RMSNorm(self.head_dim, elementwise_affine=True)
        else:
            self.q_norm = self.k_norm = nn.Identity()

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, freqs_cis: torch.Tensor, transformer_options={}) -> torch.Tensor:
        bsz, seqlen, _ = x.shape

        xq, xk, xv = torch.split(
            self.qkv(x),
            [
                self.n_local_heads * self.head_dim,
                self.n_local_kv_heads * self.head_dim,
                self.n_local_kv_heads * self.head_dim,
            ],
            dim=-1,
        )
        xq = xq.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)

        if self.qk_norm:
            q_scale, _, q_offload_stream = weights_manual_cast(self.q_norm, xq)
            k_scale, _, k_offload_stream = weights_manual_cast(self.k_norm, xk)
            epsilon = self.q_norm.eps if self.q_norm.eps is not None else torch.finfo(torch.float32).eps
            with main_stream_worker(q_scale, None, q_offload_stream), main_stream_worker(k_scale, None, k_offload_stream):
                from backend.kernels.attention.ck_rope_policy import can_inplace_ck_rope
                inplace = type(self) is JointAttention and can_inplace_ck_rope(
                    self, xq, xk, self.qkv, self.q_norm, self.k_norm)
                if self.n_local_heads == self.n_local_kv_heads:
                    if inplace:
                        xq, xk = ck.rms_rope_(
                            xq, xk, freqs_cis, q_scale, k_scale, epsilon)
                    else:
                        xq, xk = ck.rms_rope(
                            xq, xk, freqs_cis, q_scale, k_scale, epsilon)
                elif inplace:
                    xq = ck.rms_rope1_(xq, freqs_cis, q_scale, epsilon)
                    xk = ck.rms_rope1_(xk, freqs_cis, k_scale, epsilon)
                else:
                    xq = ck.rms_rope1(xq, freqs_cis, q_scale, epsilon)
                    xk = ck.rms_rope1(xk, freqs_cis, k_scale, epsilon)
        else:
            xq = self.q_norm(xq)
            xk = self.k_norm(xk)
            xq, xk = ck.apply_rope(xq, xk, freqs_cis)

        n_rep = self.n_local_heads // self.n_local_kv_heads
        output = None
        if n_rep > 1 and type(self) is JointAttention:
            q, k, v = xq.movedim(1, 2), xk.movedim(1, 2), xv.movedim(1, 2)
            from backend.kernels.attention.native_gqa import ck_gqa_eligible
            if ck_gqa_eligible(attention_function, q, k, v, x_mask, transformer_options):
                # The selected CK kernel consumes compact grouped K/V.
                from backend.performance import record_region
                with record_region("forge::lumina_ck_compact_gqa"):
                    output = attention_function(
                        q, k, v, self.n_local_heads, x_mask, skip_reshape=True,
                        transformer_options = transformer_options, enable_gqa=True)
            if output is None and attention_function is attention_pytorch:
                flash_gqa = device_flag("native_lumina_gqa", xq.device)
                if flash_gqa or single_gpu_flag("memory_safeguards"):
                    output = try_compact_gqa(q, k, v, x_mask, transformer_options,
                                             flash = flash_gqa)
            # Release the original compact views *before* allocating expanded
            # K/V on a declined optional route, not after the attention call.
            del q, k, v
        if output is None:
            if n_rep > 1:
                xk = xk.unsqueeze(3).repeat(1, 1, 1, n_rep, 1).flatten(2, 3)
                xv = xv.unsqueeze(3).repeat(1, 1, 1, n_rep, 1).flatten(2, 3)
            output = attention_function(
                xq.movedim(1, 2), xk.movedim(1, 2), xv.movedim(1, 2),
                self.n_local_heads, x_mask, skip_reshape = True,
                transformer_options = transformer_options)

        del xq, xk, xv
        return self.out(output)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, multiple_of: int, ffn_dim_multiplier: float):
        super().__init__()
        if ffn_dim_multiplier is not None:
            hidden_dim = int(ffn_dim_multiplier * hidden_dim)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def _forward_silu_gating(self, x1, x3):
        return silu_gate(x1, x3, fix_fp16=True)

    def forward(self, x):
        if type(self) is FeedForward and single_gpu_flag("remaining_experiments") and native_bound_method(self._forward_silu_gating, _NATIVE_LUMINA_GATING):
            if single_gpu_flag("experimental_memory_optimizations"):
                from backend.ops.bounded_native_mlp import try_mlp
                bounded = try_mlp(self, x, (self.w1, self.w3), self.w2,
                                  self._forward_silu_gating, 4 * getattr(self.w1, "out_features", 0))
                if bounded is not None:
                    return bounded
            from backend.operations import ForgeOperations
            from backend.execution.workspace.tokenwise_workspace import try_tokenwise
            if all(type(layer) in (nn.Linear, ForgeOperations.Linear) for layer in (self.w1, self.w2, self.w3)):
                bounded = try_tokenwise(x, self.w2.out_features, 3 * self.w1.out_features, (self,),
                    lambda piece: self.w2(self._forward_silu_gating(self.w1(piece), self.w3(piece))))
                if bounded is not None:
                    return bounded
        with shared_activation_scope(x, (self.w1, self.w3), allow_lora=type(self) is FeedForward):
            pair = try_packed_gate_up(x, self.w1, self.w3, allow_lora=type(self) is FeedForward)
            w1, w3 = (self.w1(x), self.w3(x)) if pair is None else pair
        # BF16 has no FP16 clamp in the original gating function.
        # Only the native ConvRot quantizer is eligible; do not concatenate
        # separate projections for a backend that would apply SiLU eagerly.
        fused = (try_native_int8_input_act(self.w2, (w1, w3), "swiglu")
                 if type(self) is FeedForward and w1.dtype == torch.bfloat16
                 and single_gpu_flag("native_int8_mlp_activation") and cache_dependencies_safe(self)
                 and native_bound_method(self._forward_silu_gating, _NATIVE_LUMINA_GATING) else None)
        if fused is not None:
            return fused
        hidden = self._forward_silu_gating(w1, w3)
        del pair, w1, w3
        return self.w2(hidden)


_NATIVE_LUMINA_GATING = FeedForward._forward_silu_gating


class JointTransformerBlock(nn.Module):
    def __init__(self, layer_id: int, dim: int, n_heads: int, n_kv_heads: int, multiple_of: int, ffn_dim_multiplier: float, norm_eps: float, qk_norm: bool, modulation=True, z_image_modulation=False, attn_out_bias=False):
        super().__init__()
        self.dim = dim
        self.head_dim = dim // n_heads
        self.attention = JointAttention(dim, n_heads, n_kv_heads, qk_norm, out_bias=attn_out_bias)
        self.feed_forward = FeedForward(
            dim=dim,
            hidden_dim=dim,
            multiple_of=multiple_of,
            ffn_dim_multiplier=ffn_dim_multiplier,
        )
        self.layer_id = layer_id
        self.attention_norm1 = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)
        self.ffn_norm1 = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)

        self.attention_norm2 = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)
        self.ffn_norm2 = nn.RMSNorm(dim, eps=norm_eps, elementwise_affine=True)

        self.modulation = modulation
        if modulation:
            if z_image_modulation:
                self.adaLN_modulation = nn.Sequential(
                    nn.Linear(min(dim, 256), 4 * dim, bias=True),
                )
            else:
                self.adaLN_modulation = nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(min(dim, 1024), 4 * dim, bias=True),
                )

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, freqs_cis: torch.Tensor, adaln_input: torch.Tensor = None, transformer_options={}):
        if self.modulation:
            assert adaln_input is not None
            scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation(adaln_input).chunk(4, dim=1)

            x = post_norm_gated_residual(
                x, gate_msa.unsqueeze(1).tanh(), self.attention_norm2,
                self.attention(norm_scale(self.attention_norm1, x, scale_msa),
                               x_mask, freqs_cis, transformer_options = transformer_options))
            x = post_norm_gated_residual(
                x, gate_mlp.unsqueeze(1).tanh(), self.ffn_norm2,
                self.feed_forward(norm_scale(self.ffn_norm1, x, scale_mlp)))
        else:
            assert adaln_input is None
            x = x + self.attention_norm2(
                clamp_fp16(
                    self.attention(
                        self.attention_norm1(x),
                        x_mask,
                        freqs_cis,
                        transformer_options=transformer_options,
                    )
                )
            )
            x = x + self.ffn_norm2(
                self.feed_forward(
                    self.ffn_norm1(x),
                )
            )
        return x


class FinalLayer(nn.Module):

    def __init__(self, hidden_size, patch_size, out_channels, z_image_modulation=False):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)

        if z_image_modulation:
            min_mod = 256
        else:
            min_mod = 1024

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(min(hidden_size, min_mod), hidden_size, bias=True),
        )

    def forward(self, x, c):
        scale = self.adaLN_modulation(c)
        x = modulate(self.norm_final(x), scale)
        x = self.linear(x)
        return x


class NextDiT(nn.Module):

    def __init__(
        self,
        patch_size: int = 2,
        in_channels: int = 4,
        dim: int = 4096,
        n_layers: int = 32,
        n_refiner_layers: int = 2,
        n_heads: int = 32,
        n_kv_heads: int = None,
        multiple_of: int = 256,
        ffn_dim_multiplier: float = 4.0,
        norm_eps: float = 1e-5,
        qk_norm: bool = False,
        cap_feat_dim: int = 5120,
        axes_dims: list[int] = (16, 56, 56),
        axes_lens: list[int] = (1, 512, 512),
        rope_theta: float = 10000.0,
        z_image_modulation: bool = False,
        time_scale: float = 1.0,
        pad_tokens_multiple: int = None,
        clip_text_dim=None,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.time_scale = time_scale
        self.pad_tokens_multiple = pad_tokens_multiple

        self.x_embedder = nn.Linear(in_features=patch_size * patch_size * in_channels, out_features=dim, bias=True)

        self.noise_refiner = nn.ModuleList(
            [
                JointTransformerBlock(
                    layer_id,
                    dim,
                    n_heads,
                    n_kv_heads,
                    multiple_of,
                    ffn_dim_multiplier,
                    norm_eps,
                    qk_norm,
                    modulation=True,
                    z_image_modulation=z_image_modulation,
                )
                for layer_id in range(n_refiner_layers)
            ]
        )
        self.context_refiner = nn.ModuleList(
            [
                JointTransformerBlock(
                    layer_id,
                    dim,
                    n_heads,
                    n_kv_heads,
                    multiple_of,
                    ffn_dim_multiplier,
                    norm_eps,
                    qk_norm,
                    modulation=False,
                )
                for layer_id in range(n_refiner_layers)
            ]
        )

        self.t_embedder = TimestepEmbedder(min(dim, 1024), output_size=256 if z_image_modulation else None)
        self.cap_embedder = nn.Sequential(
            nn.RMSNorm(cap_feat_dim, eps=norm_eps, elementwise_affine=True),
            nn.Linear(cap_feat_dim, dim, bias=True),
        )

        self.clip_text_pooled_proj = None

        if clip_text_dim is not None:
            self.clip_text_dim = clip_text_dim
            self.clip_text_pooled_proj = nn.Sequential(
                nn.RMSNorm(clip_text_dim, eps=norm_eps, elementwise_affine=True),
                nn.Linear(clip_text_dim, clip_text_dim, bias=True),
            )
            self.time_text_embed = nn.Sequential(
                nn.SiLU(),
                nn.Linear(min(dim, 1024) + clip_text_dim, min(dim, 1024), bias=True),
            )

        self.layers = nn.ModuleList(
            [
                JointTransformerBlock(
                    layer_id,
                    dim,
                    n_heads,
                    n_kv_heads,
                    multiple_of,
                    ffn_dim_multiplier,
                    norm_eps,
                    qk_norm,
                    z_image_modulation=z_image_modulation,
                    attn_out_bias=False,
                )
                for layer_id in range(n_layers)
            ]
        )
        self.final_layer = FinalLayer(dim, patch_size, self.out_channels, z_image_modulation=z_image_modulation)

        if self.pad_tokens_multiple is not None:
            self.x_pad_token = nn.Parameter(torch.empty((1, dim)))
            self.cap_pad_token = nn.Parameter(torch.empty((1, dim)))

        assert (dim // n_heads) == sum(axes_dims)
        self.axes_dims = axes_dims
        self.axes_lens = axes_lens
        self.rope_embedder = EmbedND(dim=dim // n_heads, theta=rope_theta, axes_dim=axes_dims)
        self.dim = dim
        self.n_heads = n_heads

    def unpatchify(self, x: torch.Tensor, img_size: list[tuple[int, int]], cap_size: list[int], return_tensor=False) -> list[torch.Tensor]:
        pH = pW = self.patch_size
        if return_tensor and type(self) is NextDiT and single_gpu_flag("native_token_assembly"):
            result = uniform_unpatchify(x, img_size, cap_size, pH, self.out_channels)
            if result is not None:
                return result
        imgs = []
        for i in range(x.size(0)):
            H, W = img_size[i]
            begin = cap_size[i]
            end = begin + (H // pH) * (W // pW)
            imgs.append(x[i][begin:end].view(H // pH, W // pW, pH, pW, self.out_channels).permute(4, 0, 2, 1, 3).flatten(3, 4).flatten(1, 2))

        if return_tensor:
            imgs = torch.stack(imgs, dim=0)
        return imgs

    def patchify_and_embed(self, x: list[torch.Tensor] | torch.Tensor, cap_feats: torch.Tensor, cap_mask: torch.Tensor, t: torch.Tensor, num_tokens, transformer_options={}) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]], list[int], torch.Tensor]:
        bsz = len(x)
        pH = pW = self.patch_size
        device = x[0].device
        dtype = x[0].dtype
        fast_assembly = (type(self) is NextDiT and single_gpu_flag("native_token_assembly")
                         and not self.training and not torch.is_grad_enabled()
                         and transformer_options.keys() <= {"cond_or_uncond", "sigmas", "cond_mark", "cond_indices",
                                                            "uncond_indices", "sampling_sigmas"}
                         and cache_dependencies_safe(self))

        if self.pad_tokens_multiple is not None:
            pad_extra = (-cap_feats.shape[1]) % self.pad_tokens_multiple
            if pad_extra or not fast_assembly:
                pad = self.cap_pad_token.to(device=cap_feats.device, dtype=cap_feats.dtype, copy=not fast_assembly).unsqueeze(0)
                pad = pad.expand(cap_feats.shape[0], pad_extra, -1) if fast_assembly else pad.repeat(cap_feats.shape[0], pad_extra, 1)
                cap_feats = torch.cat((cap_feats, pad), dim=1)

        cap_pos_ids = torch.zeros(bsz, cap_feats.shape[1], 3, dtype=torch.float32, device=device)
        cap_pos_ids[:, :, 0] = torch.arange(cap_feats.shape[1], dtype=torch.float32, device=device) + 1.0

        B, C, H, W = x.shape
        x = self.x_embedder(x.view(B, C, H // pH, pH, W // pW, pW).permute(0, 2, 4, 3, 5, 1).flatten(3).flatten(1, 2))

        H_tokens, W_tokens = H // pH, W // pW
        x_pos_ids = torch.zeros((bsz, x.shape[1], 3), dtype=torch.float32, device=device)
        x_pos_ids[:, :, 0] = cap_feats.shape[1] + 1
        if fast_assembly:
            grid = x_pos_ids.view(bsz, H_tokens, W_tokens, 3)
            grid[..., 1] = torch.arange(H_tokens, dtype=torch.float32, device=device).view(1, -1, 1)
            grid[..., 2] = torch.arange(W_tokens, dtype=torch.float32, device=device).view(1, 1, -1)
        else:
            x_pos_ids[:, :, 1] = torch.arange(H_tokens, dtype=torch.float32, device=device).view(-1, 1).repeat(1, W_tokens).flatten()
            x_pos_ids[:, :, 2] = torch.arange(W_tokens, dtype=torch.float32, device=device).view(1, -1).repeat(H_tokens, 1).flatten()

        if self.pad_tokens_multiple is not None:
            pad_extra = (-x.shape[1]) % self.pad_tokens_multiple
            if pad_extra or not fast_assembly:
                pad = self.x_pad_token.to(device=x.device, dtype=dtype, copy=not fast_assembly).unsqueeze(0)
                pad = pad.expand(x.shape[0], pad_extra, -1) if fast_assembly else pad.repeat(x.shape[0], pad_extra, 1)
                x = torch.cat((x, pad), dim=1)
                x_pos_ids = torch.nn.functional.pad(x_pos_ids, (0, 0, 0, pad_extra))

        position_ids = torch.cat((cap_pos_ids, x_pos_ids), dim=1)
        geometry = None

        def compute_rope():
            return self.rope_embedder(position_ids).movedim(1, 2).to(dtype)

        if (type(self.rope_embedder) is EmbedND
                and native_bound_method(self.rope_embedder.forward, _NATIVE_ROPE_FORWARD)
                and invariants_enabled(self.rope_embedder, position_ids, transformer_options)):
            geometry = (H_tokens, W_tokens, cap_pos_ids.shape[1], self.pad_tokens_multiple,
                        tuple(self.rope_embedder.axes_dim), self.rope_embedder.theta, dtype)
            freqs_cis = cached_invariant(self.rope_embedder, "lumina_rope", position_ids, transformer_options,
                                        compute_rope, geometry = geometry, geometry_only=True)
            packed_rope_hook = getattr(self, "_forge_packed_rope_hook", None)
            if packed_rope_hook is not None and single_gpu_flag("nunchaku_rope_cache"):
                packed_rope_hook.bind_geometry(self, freqs_cis, geometry, transformer_options)
        else:
            freqs_cis = compute_rope()

        def refine_context():
            features = cap_feats
            for layer in self.context_refiner:
                features = layer(features, cap_mask, freqs_cis[:, : cap_pos_ids.shape[1]], transformer_options=transformer_options)
            return features

        # A dynamic mask can alter the context-refiner output; do not cache it.
        if cap_mask is None and geometry is not None:
            cap_feats = cached_invariant(self, "lumina_context_refiner", cap_feats, transformer_options,
                                         refine_context, geometry = geometry, dependencies=(self.context_refiner,))
        else:
            cap_feats = refine_context()

        padded_img_mask = None
        for layer in self.noise_refiner:
            x = layer(x, padded_img_mask, freqs_cis[:, cap_pos_ids.shape[1] :], t, transformer_options=transformer_options)

        padded_full_embed = torch.cat((cap_feats, x), dim=1)
        mask = None
        img_sizes = [(H, W)] * bsz
        l_effective_cap_len = [cap_feats.shape[1]] * bsz
        return padded_full_embed, mask, img_sizes, l_effective_cap_len, freqs_cis

    def forward(self, x, timesteps, context, num_tokens=None, attention_mask=None, transformer_options={}, **kwargs):
        from backend.execution.stages.native_stage_graph import lumina_stage_graph_requested, try_lumina_stage_graph
        stage_graph = lumina_stage_graph_requested(self, x, transformer_options, mask=attention_mask,
                                                   num_tokens=num_tokens, extra=kwargs)
        t = 1.0 - timesteps
        cap_feats = context
        cap_mask = attention_mask
        bs, c, h, w = x.shape
        x = pad_to_patch_size(x, (self.patch_size, self.patch_size))

        t = self.t_embedder(t * self.time_scale, dtype=x.dtype)  # (N, D)
        adaln_input = t

        cap_feats = cached_invariant(self, "lumina_text_projection", cap_feats, transformer_options,
                                     lambda: self.cap_embedder(cap_feats), geometry=(x.dtype, x.device),
                                     dependencies = (self.cap_embedder,))

        if self.clip_text_pooled_proj is not None:
            pooled = kwargs.get("clip_text_pooled", None)
            if pooled is not None:
                pooled = self.clip_text_pooled_proj(pooled)
            else:
                pooled = torch.zeros((1, self.clip_text_dim), device=x.device, dtype=x.dtype)

            adaln_input = self.time_text_embed(torch.cat((t, pooled), dim=-1))

        x_is_tensor = isinstance(x, torch.Tensor)
        x, mask, img_size, cap_size, freqs_cis = self.patchify_and_embed(x, cap_feats, cap_mask, t, num_tokens, transformer_options=transformer_options)
        del cap_feats
        freqs_cis = freqs_cis.to(x.device)

        shard = getattr(self, "_multi_gpu_shard_devices", None)
        with weight_prefetch_scope(x.device, transformer_options, enabled=type(self) is NextDiT and not shard and not self.training,
                                   owner = self, signature=(tuple(x.shape), x.dtype)) as prefetch:
            if prefetch is not None and prefetch.keep_native_contents and len(self.layers):
                width = x.shape[-1]
                prefetch.reserve_activations(x.numel() // width, width,
                                             self.layers[0].feed_forward.w1.out_features, x.element_size())
            for i, layer in enumerate(self.layers):
                if stage_graph and not shard:
                    graphed = try_lumina_stage_graph(self, layer, i, x, mask, freqs_cis, adaln_input,
                                                    transformer_options, prefetch=prefetch)
                    if graphed is not None:
                        x = graphed
                        del graphed
                        continue
                if prefetch is not None:
                    prefetch.stage_ahead(self.layers, i, x.dtype)
                if shard and (shard_target := shard_boundary_device(shard, i)) is not None:
                    x = x.to(shard_target)
                    mask = mask.to(shard_target) if mask is not None else None
                    freqs_cis = freqs_cis.to(shard_target)
                    adaln_input = adaln_input.to(shard_target)
                with torch.cuda.device(x.device) if shard else nullcontext():
                    with prefetch.compute_scope() if prefetch is not None else nullcontext():
                        x = run_stage(layer, x, x, mask, freqs_cis, adaln_input, transformer_options=transformer_options)
                if prefetch is not None:
                    prefetch.discard(layer)

        if shard:
            x, adaln_input = x.to(shard[0]), adaln_input.to(shard[0])
        if (type(self) is NextDiT and type(self.final_layer) is FinalLayer
                and single_gpu_flag("target_only_output_head") and not self.training
                and not torch.is_grad_enabled() and not shard
                and adaln_input.ndim == 2 and img_size and cap_size
                and all(size == img_size[0] for size in img_size)
                and all(size == cap_size[0] for size in cap_size)
                and transformer_options.keys() <= {"cond_or_uncond", "sigmas", "cond_mark", "cond_indices",
                                                   "uncond_indices", "sampling_sigmas"}
                and dense_tokenwise_head(self.final_layer)):
            ih, iw = img_size[0]
            start = cap_size[0]
            end = start + (ih // self.patch_size) * (iw // self.patch_size)
            x = x[:, start:end]
            cap_size = [0] * len(cap_size)
        x = self.final_layer(x, adaln_input)
        x = self.unpatchify(x, img_size, cap_size, return_tensor=x_is_tensor)[:, :, :h, :w]

        return -x


# Preserve the audited methods for optional native stage capture.
_NATIVE_LUMINA_FORWARD = NextDiT.forward
_NATIVE_LUMINA_PATCHIFY = NextDiT.patchify_and_embed
_NATIVE_LUMINA_BLOCK = JointTransformerBlock.forward
_NATIVE_LUMINA_ATTENTION = JointAttention.forward
_NATIVE_LUMINA_MLP = FeedForward.forward
