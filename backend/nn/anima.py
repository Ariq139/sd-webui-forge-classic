# https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/text_encoders/anima.py
# https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/cosmos/predict2.py
# https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/cosmos/position_embedding.py

# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# References: https://github.com/nvidia-cosmos/cosmos-predict2

import math
from contextlib import nullcontext
from typing import Callable, Final, Optional

import torch

from backend.multi_gpu.layout import shard_boundary_device
from backend.execution.stages.stage_runtime import run_stage
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torch import nn
from torchvision.transforms import InterpolationMode, functional

from backend.args import args, dynamic_args
from backend.attention import attention_function
from backend import memory_management
from backend.memory_management import is_device_mps
from backend.operations import (
    main_stream_worker,
    match_attention_dtypes,
    scaled_dot_product_attention,
    weights_manual_cast,
)
from backend.quant_ops import ck
from backend.sampling.invariant_cache import (
    cached_invariant, cached_invariant_available, cached_invariant_kind_available,
    invariants_enabled, call_native_with_options, cache_dependencies_safe,
)
from backend.quantization.layouts.activation_quantization import shared_activation_scope
from backend.quantization.packing.gate_up_packing import try_packed_projection_group
from backend.memory.transfer.weight_prefetch import weight_prefetch_scope
from backend.kernels.fusion.fused_pointwise import norm_affine, cast_gated_residual
from backend.utils import pad_to_patch_size
from backend.single_gpu_fastpaths import single_gpu_flag, dense_tokenwise_head
from backend.model_specific.anima.anima_schedule import scheduled_embedding, scheduled_modulations

BLOCK_MAPPINGS: Final[dict[tuple[int, int], list[int]]] = {
    (28, 40): [0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 7, 8, 9, 9, 10, 11, 11, 12, 13, 14, 14, 15, 16, 16, 17, 18, 18, 19, 20, 20, 21, 22, 22, 23, 24, 24, 25, 26, 27],
    (28, 52): [0, 1, 1, 1, 2, 3, 3, 3, 4, 5, 5, 5, 6, 7, 7, 7, 8, 9, 9, 9, 10, 11, 11, 11, 12, 13, 14, 14, 14, 15, 16, 16, 16, 17, 18, 18, 18, 19, 20, 20, 20, 21, 22, 22, 22, 23, 24, 24, 24, 25, 26, 27],
    (40, 52): [0, 1, 2, 2, 3, 4, 5, 5, 6, 7, 8, 8, 9, 10, 11, 11, 12, 13, 14, 14, 15, 16, 17, 17, 18, 19, 20, 20, 21, 22, 23, 23, 24, 25, 26, 26, 27, 28, 29, 29, 30, 31, 32, 32, 33, 34, 35, 35, 36, 37, 38, 39],
}


def _fn(x: torch.Tensor, _norm: nn.Module, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    return norm_affine(_norm, x, y, z)


if args.ck_anima:

    def _fn(x: torch.Tensor, _norm: nn.LayerNorm, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return ck.adaln(x, y.to(x.dtype), z.to(x.dtype), _norm.eps)


_NATIVE_ANIMA_NORMALIZE = _fn


def _fn_compute(x, norm, scale, shift, dtype):
    """Preserve CK and patched fallbacks; fuse only the original non-CK path."""
    if not args.ck_anima and _fn is _NATIVE_ANIMA_NORMALIZE:
        from backend.kernels.fusion.fused_pointwise import norm_affine_to_compute
        return norm_affine_to_compute(norm, x, scale, shift, dtype)
    return _fn(x, norm, scale, shift).to(dtype)


# region DiT


class VideoRopePosition3DEmb(nn.Module):
    def __init__(self, head_dim: int, h_extrapolation_ratio: float, w_extrapolation_ratio: float, t_extrapolation_ratio: float):
        super().__init__()

        dim = head_dim
        dim_h = dim // 6 * 2
        dim_w = dim_h
        dim_t = dim - 2 * dim_h
        assert dim == dim_h + dim_w + dim_t

        self.register_buffer(
            "dim_spatial_range",
            torch.arange(0, dim_h, 2)[: (dim_h // 2)].float() / dim_h,
            persistent=False,
        )
        self.register_buffer(
            "dim_temporal_range",
            torch.arange(0, dim_t, 2)[: (dim_t // 2)].float() / dim_t,
            persistent=False,
        )

        self.h_ntk_factor = h_extrapolation_ratio ** (dim_h / (dim_h - 2))
        self.w_ntk_factor = w_extrapolation_ratio ** (dim_w / (dim_w - 2))
        self.t_ntk_factor = t_extrapolation_ratio ** (dim_t / (dim_t - 2))

    def forward(self, x_B_T_H_W_C: torch.Tensor, device: torch.device, transformer_options=None) -> torch.Tensor:
        if invariants_enabled(self, x_B_T_H_W_C, transformer_options):
            try:
                geometry = (device, self.h_ntk_factor, self.w_ntk_factor, self.t_ntk_factor,
                            id(self.dim_spatial_range), self.dim_spatial_range._version,
                            id(self.dim_temporal_range), self.dim_temporal_range._version)
            except RuntimeError:
                return self._compute_positions(x_B_T_H_W_C, device)
            return cached_invariant(self, "anima_rope", x_B_T_H_W_C, transformer_options,
                                    lambda: self._compute_positions(x_B_T_H_W_C, device), geometry=geometry, geometry_only=True)
        return self._compute_positions(x_B_T_H_W_C, device)

    def _compute_positions(self, x_B_T_H_W_C: torch.Tensor, device: torch.device) -> torch.Tensor:
        B, T, H, W, _ = x_B_T_H_W_C.shape

        h_theta = 10000.0 * self.h_ntk_factor
        w_theta = 10000.0 * self.w_ntk_factor
        t_theta = 10000.0 * self.t_ntk_factor

        h_spatial_freqs = 1.0 / (h_theta ** self.dim_spatial_range.to(dtype=torch.float16, device=device))
        w_spatial_freqs = 1.0 / (w_theta ** self.dim_spatial_range.to(dtype=torch.float16, device=device))
        temporal_freqs = 1.0 / (t_theta ** self.dim_temporal_range.to(dtype=torch.float16, device=device))

        seq = torch.arange(max(H, W, T), dtype=torch.float, device=device)
        half_emb_h = torch.outer(seq[:H].to(device=device), h_spatial_freqs)
        half_emb_w = torch.outer(seq[:W].to(device=device), w_spatial_freqs)

        half_emb_t = torch.outer(seq[:T].to(device=device), temporal_freqs)

        half_emb_h = torch.stack([torch.cos(half_emb_h), -torch.sin(half_emb_h), torch.sin(half_emb_h), torch.cos(half_emb_h)], dim=-1)
        half_emb_w = torch.stack([torch.cos(half_emb_w), -torch.sin(half_emb_w), torch.sin(half_emb_w), torch.cos(half_emb_w)], dim=-1)
        half_emb_t = torch.stack([torch.cos(half_emb_t), -torch.sin(half_emb_t), torch.sin(half_emb_t), torch.cos(half_emb_t)], dim=-1)

        em_T_H_W_D = torch.cat(
            [
                repeat(half_emb_t, "t d x -> t h w d x", h=H, w=W),
                repeat(half_emb_h, "h d x -> t h w d x", t=T, w=W),
                repeat(half_emb_w, "w d x -> t h w d x", t=T, h=H),
            ],
            dim=-2,
        )

        return rearrange(em_T_H_W_D, "t h w d (i j) -> (t h w) d i j", i=2, j=2).float()


class GPT2FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.activation = nn.GELU()
        self.layer1 = nn.Linear(d_model, d_ff, bias=False)
        self.layer2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (type(self) is GPT2FeedForward and single_gpu_flag("experimental_memory_optimizations")
                and type(self.activation) is nn.GELU
                and getattr(self.activation.forward, "__func__", None) is _NATIVE_ANIMA_GELU):
            from backend.ops.bounded_native_mlp import try_mlp
            bounded = try_mlp(self, x, (self.layer1,), self.layer2, self.activation,
                              3 * getattr(self.layer1, "out_features", 0), allow_last_convrot=True)
            if bounded is not None:
                return bounded
        x = self.layer1(x)
        x = self.activation(x)
        x = self.layer2(x)
        return x


_NATIVE_ANIMA_GELU = nn.GELU.forward


class SelfCrossAttention(nn.Module):
    def __init__(self, query_dim: int, context_dim: Optional[int] = None, n_heads: int = 8, head_dim: int = 64, dropout: float = 0.0):
        super().__init__()
        self.is_SelfAttn = context_dim is None

        inner_dim = head_dim * n_heads

        self.n_heads = n_heads
        self.head_dim = head_dim
        self.context_dim = context_dim or query_dim

        self.q_proj = nn.Linear(query_dim, inner_dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

        self.k_proj = nn.Linear(self.context_dim, inner_dim, bias=False)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

        self.v_proj = nn.Linear(self.context_dim, inner_dim, bias=False)
        self.v_norm = nn.Identity()

        self.output_proj = nn.Linear(inner_dim, query_dim, bias=False)
        self.output_dropout = nn.Dropout(dropout) if dropout > 1e-4 else nn.Identity()

    def compute_qkv(self, x: torch.Tensor, context: Optional[torch.Tensor] = None, rope_emb: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if context is None:
            with shared_activation_scope(x, (self.q_proj, self.k_proj, self.v_proj), allow_lora=type(self) is SelfCrossAttention):
                packed = try_packed_projection_group(x, self.q_proj, self.k_proj, self.v_proj, allow_lora=True) if type(self) is SelfCrossAttention else None
                q, k, v = (self.q_proj(x), self.k_proj(x), self.v_proj(x)) if packed is None else packed
        else:
            q = self.q_proj(x)
            with shared_activation_scope(context, (self.k_proj, self.v_proj), allow_lora=type(self) is SelfCrossAttention):
                packed = try_packed_projection_group(context, self.k_proj, self.v_proj, allow_lora=True) if type(self) is SelfCrossAttention else None
                k, v = (self.k_proj(context), self.v_proj(context)) if packed is None else packed
        q = rearrange(q, "b ... (h d) -> b ... h d", h=self.n_heads, d=self.head_dim)
        k = rearrange(k, "b ... (h d) -> b ... h d", h=self.n_heads, d=self.head_dim)
        v = rearrange(v, "b ... (h d) -> b ... h d", h=self.n_heads, d=self.head_dim)

        if self.is_SelfAttn and rope_emb is not None:
            q_scale, _, q_offload_stream = weights_manual_cast(self.q_norm, q)
            k_scale, _, k_offload_stream = weights_manual_cast(self.k_norm, k)
            with main_stream_worker(q_scale, None, q_offload_stream), main_stream_worker(k_scale, None, k_offload_stream):
                from backend.kernels.attention.ck_rope_policy import can_inplace_ck_rope
                inplace = type(self) is SelfCrossAttention and can_inplace_ck_rope(
                    self, q, k, self.q_proj, self.k_proj, self.v_proj,
                    self.q_norm, self.k_norm)
                if inplace:
                    # The projection views are no longer needed unrotated.
                    q, k = ck.rms_rope_split_half_(
                        q, k, rope_emb, q_scale, k_scale, self.q_norm.eps)
                else:
                    q, k = ck.rms_rope_split_half(
                        q, k, rope_emb, q_scale, k_scale, self.q_norm.eps)
        else:
            q = self.q_norm(q)
            k = self.k_norm(k)

        v = self.v_norm(v)

        return q, k, v

    @staticmethod
    def torch_attention_op(q_B_S_H_D: torch.Tensor, k_B_S_H_D: torch.Tensor, v_B_S_H_D: torch.Tensor, transformer_options: Optional[dict] = {}) -> torch.Tensor:
        in_q_shape = q_B_S_H_D.shape
        in_k_shape = k_B_S_H_D.shape
        q_B_H_S_D = rearrange(q_B_S_H_D, "b ... h k -> b h ... k").view(in_q_shape[0], in_q_shape[-2], -1, in_q_shape[-1])
        k_B_H_S_D = rearrange(k_B_S_H_D, "b ... h v -> b h ... v").view(in_k_shape[0], in_k_shape[-2], -1, in_k_shape[-1])
        v_B_H_S_D = rearrange(v_B_S_H_D, "b ... h v -> b h ... v").view(in_k_shape[0], in_k_shape[-2], -1, in_k_shape[-1])
        return attention_function(q_B_H_S_D, k_B_H_S_D, v_B_H_S_D, in_q_shape[-2], skip_reshape=True, transformer_options=transformer_options)

    def compute_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, transformer_options: Optional[dict] = {}) -> torch.Tensor:
        result = self.torch_attention_op(q, k, v, transformer_options=transformer_options)
        return self.output_dropout(self.output_proj(result))

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None, rope_emb: Optional[torch.Tensor] = None, transformer_options: Optional[dict] = {}) -> torch.Tensor:
        if (not self.is_SelfAttn and context is not None and not self.training
                and invariants_enabled(self, context, transformer_options)):
            def project(value):
                return rearrange(value, "b ... (h d) -> b ... h d", h=self.n_heads, d=self.head_dim)

            def compute_kv():
                with shared_activation_scope(context, (self.k_proj, self.v_proj), allow_lora=type(self) is SelfCrossAttention):
                    packed = try_packed_projection_group(context, self.k_proj, self.v_proj, allow_lora=True) if type(self) is SelfCrossAttention else None
                    k, v = (self.k_proj(context), self.v_proj(context)) if packed is None else packed
                    k, v = project(k), project(v)
                return self.k_norm(k), self.v_norm(v)

            if (type(self) is SelfCrossAttention and getattr(self.forward, "__func__", None) is _NATIVE_ANIMA_CROSS_FORWARD
                    and cache_dependencies_safe(self.q_proj, self.q_norm)):
                from backend.sampling.invariant_cache import stage_cached_invariant
                stage_cached_invariant(self, "anima_cross_kv", context, transformer_options,
                    geometry = (x.dtype, x.device), dependencies=(self.k_proj, self.v_proj, self.k_norm, self.v_norm))
            q = self.q_norm(project(self.q_proj(x)))
            k, v = cached_invariant(self, "anima_cross_kv", context, transformer_options,
                                    compute_kv, geometry = (x.dtype, x.device),
                                    dependencies = (self.k_proj, self.v_proj, self.k_norm, self.v_norm))
        else:
            q, k, v = self.compute_qkv(x, context, rope_emb=rope_emb)
        return self.compute_attention(q, k, v, transformer_options=transformer_options)


class Timesteps(nn.Module):
    def __init__(self, num_channels: int):
        super().__init__()
        self.num_channels = num_channels

    def forward(self, timesteps_B_T: torch.Tensor) -> torch.Tensor:
        assert timesteps_B_T.ndim == 2
        timesteps = timesteps_B_T.flatten().float()
        half_dim = self.num_channels // 2
        exponent = -math.log(10000) * torch.arange(half_dim, dtype=torch.float32, device=timesteps.device)
        exponent = exponent / (half_dim - 0.0)

        emb = torch.exp(exponent)
        emb = timesteps[:, None].float() * emb[None, :]

        sin_emb = torch.sin(emb)
        cos_emb = torch.cos(emb)
        emb = torch.cat([cos_emb, sin_emb], dim=-1)

        return rearrange(emb, "(b t) d -> b t d", b=timesteps_B_T.shape[0], t=timesteps_B_T.shape[1])


class TimestepEmbedding(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_dim = in_features
        self.out_dim = out_features
        self.linear_1 = nn.Linear(in_features, out_features, bias=False)
        self.activation = nn.SiLU()
        self.linear_2 = nn.Linear(out_features, 3 * out_features, bias=False)

    def forward(self, sample: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        emb = self.linear_1(sample)
        emb = self.activation(emb)
        emb = self.linear_2(emb)

        return sample, emb


class PatchEmbed(nn.Module):
    def __init__(self, spatial_patch_size: int, temporal_patch_size: int, in_channels: int = 3, out_channels: int = 768):
        super().__init__()
        self.spatial_patch_size = spatial_patch_size
        self.temporal_patch_size = temporal_patch_size

        self.proj = nn.Sequential(
            Rearrange(
                "b c (t r) (h m) (w n) -> b t h w (c r m n)",
                r=temporal_patch_size,
                m=spatial_patch_size,
                n=spatial_patch_size,
            ),
            nn.Linear(in_channels * spatial_patch_size * spatial_patch_size * temporal_patch_size, out_channels, bias=False),
        )
        self.dim = in_channels * spatial_patch_size * spatial_patch_size * temporal_patch_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 5
        _, _, T, H, W = x.shape
        assert H % self.spatial_patch_size == 0 and W % self.spatial_patch_size == 0 and T % self.temporal_patch_size == 0
        x = self.proj(x)
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, spatial_patch_size: int, temporal_patch_size: int, out_channels: int, adaln_lora_dim: int = 256):
        super().__init__()
        self.layer_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, spatial_patch_size * spatial_patch_size * temporal_patch_size * out_channels, bias=False)
        self.hidden_size = hidden_size
        self.n_adaln_chunks = 2
        self.adaln_lora_dim = adaln_lora_dim
        self.adaln_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, adaln_lora_dim, bias=False),
            nn.Linear(adaln_lora_dim, self.n_adaln_chunks * hidden_size, bias=False),
        )

    def forward(self, x_B_T_H_W_D: torch.Tensor, emb_B_T_D: torch.Tensor, adaln_lora_B_T_3D: Optional[torch.Tensor] = None):
        shift_B_T_D, scale_B_T_D = (self.adaln_modulation(emb_B_T_D) + adaln_lora_B_T_3D[:, :, : 2 * self.hidden_size]).chunk(2, dim=-1)
        shift_B_T_1_1_D, scale_B_T_1_1_D = rearrange(shift_B_T_D, "b t d -> b t 1 1 d"), rearrange(scale_B_T_D, "b t d -> b t 1 1 d")

        x_B_T_H_W_D = _fn(x_B_T_H_W_D, self.layer_norm, scale_B_T_1_1_D, shift_B_T_1_1_D)
        x_B_T_H_W_O = self.linear(x_B_T_H_W_D)
        return x_B_T_H_W_O


class Block(nn.Module):
    def __init__(self, x_dim: int, context_dim: int, num_heads: int, mlp_ratio: float = 4.0, adaln_lora_dim: int = 256):
        super().__init__()
        self.x_dim = x_dim
        self.layer_norm_self_attn = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = SelfCrossAttention(x_dim, None, num_heads, x_dim // num_heads)

        self.layer_norm_cross_attn = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.cross_attn = SelfCrossAttention(x_dim, context_dim, num_heads, x_dim // num_heads)

        self.layer_norm_mlp = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = GPT2FeedForward(x_dim, int(x_dim * mlp_ratio))

        self.adaln_modulation_self_attn = nn.Sequential(
            nn.SiLU(),
            nn.Linear(x_dim, adaln_lora_dim, bias=False),
            nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False),
        )
        self.adaln_modulation_cross_attn = nn.Sequential(
            nn.SiLU(),
            nn.Linear(x_dim, adaln_lora_dim, bias=False),
            nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False),
        )
        self.adaln_modulation_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(x_dim, adaln_lora_dim, bias=False),
            nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False),
        )

    def forward(
        self,
        x_B_T_H_W_D: torch.Tensor,
        emb_B_T_D: torch.Tensor,
        crossattn_emb: torch.Tensor,
        rope_emb_L_1_1_D: Optional[torch.Tensor] = None,
        adaln_lora_B_T_3D: Optional[torch.Tensor] = None,
        extra_per_block_pos_emb: Optional[torch.Tensor] = None,
        transformer_options: Optional[dict] = {},
    ) -> torch.Tensor:
        residual_dtype = x_B_T_H_W_D.dtype
        compute_dtype = emb_B_T_D.dtype
        if extra_per_block_pos_emb is not None:
            x_B_T_H_W_D = x_B_T_H_W_D + extra_per_block_pos_emb

        branches = (self.adaln_modulation_self_attn, self.adaln_modulation_cross_attn,
                    self.adaln_modulation_mlp)
        # The three branches have an identical stateless SiLU. Do not bypass
        # the Sequential or activation on patched/observable/custom modules.
        cached_mods = scheduled_modulations(self, emb_B_T_D)
        if cached_mods is not None:
            mods = cached_mods
        elif (type(self) is Block and (single_gpu_flag("anima_shared_modulation") or single_gpu_flag("remaining_experiments"))
                and emb_B_T_D.is_cuda and not torch.is_grad_enabled()
                and not torch.cuda.is_current_stream_capturing()
                and all(type(b) is nn.Sequential and len(b) == 3
                        and type(b[0]) is nn.SiLU and not b[0].inplace
                        and dense_tokenwise_head(b) for b in branches)):
            activated = branches[0][0](emb_B_T_D)
            mods = (b[2](b[1](activated)) for b in branches)
        else:
            mods = (b(emb_B_T_D) for b in branches)
        (shift_self_attn_B_T_D, scale_self_attn_B_T_D, gate_self_attn_B_T_D), (
            shift_cross_attn_B_T_D, scale_cross_attn_B_T_D, gate_cross_attn_B_T_D), (
            shift_mlp_B_T_D, scale_mlp_B_T_D, gate_mlp_B_T_D) = (
                (mod + adaln_lora_B_T_3D).chunk(3, dim=-1) for mod in mods)

        shift_self_attn_B_T_1_1_D = rearrange(shift_self_attn_B_T_D, "b t d -> b t 1 1 d")
        scale_self_attn_B_T_1_1_D = rearrange(scale_self_attn_B_T_D, "b t d -> b t 1 1 d")
        gate_self_attn_B_T_1_1_D = rearrange(gate_self_attn_B_T_D, "b t d -> b t 1 1 d")

        shift_cross_attn_B_T_1_1_D = rearrange(shift_cross_attn_B_T_D, "b t d -> b t 1 1 d")
        scale_cross_attn_B_T_1_1_D = rearrange(scale_cross_attn_B_T_D, "b t d -> b t 1 1 d")
        gate_cross_attn_B_T_1_1_D = rearrange(gate_cross_attn_B_T_D, "b t d -> b t 1 1 d")

        shift_mlp_B_T_1_1_D = rearrange(shift_mlp_B_T_D, "b t d -> b t 1 1 d")
        scale_mlp_B_T_1_1_D = rearrange(scale_mlp_B_T_D, "b t d -> b t 1 1 d")
        gate_mlp_B_T_1_1_D = rearrange(gate_mlp_B_T_D, "b t d -> b t 1 1 d")

        B, T, H, W, D = x_B_T_H_W_D.shape

        normalized_x_B_T_H_W_D = _fn_compute(
            x_B_T_H_W_D,
            self.layer_norm_self_attn,
            scale_self_attn_B_T_1_1_D,
            shift_self_attn_B_T_1_1_D, compute_dtype,
        )
        result_B_T_H_W_D = rearrange(
            self.self_attn(
                rearrange(normalized_x_B_T_H_W_D, "b t h w d -> b (t h w) d"),
                None,
                rope_emb=rope_emb_L_1_1_D,
                transformer_options=transformer_options,
            ),
            "b (t h w) d -> b t h w d",
            t=T,
            h=H,
            w=W,
        )
        del normalized_x_B_T_H_W_D
        x_B_T_H_W_D = cast_gated_residual(x_B_T_H_W_D, gate_self_attn_B_T_1_1_D, result_B_T_H_W_D, residual_dtype)
        del result_B_T_H_W_D

        # Avoid rebuilding a Python closure per block/step. Keep the native
        # norm -> cast -> attention -> reshape order (including dtype behavior).
        normalized_cross = _fn_compute(
            x_B_T_H_W_D, self.layer_norm_cross_attn,
            scale_cross_attn_B_T_1_1_D, shift_cross_attn_B_T_1_1_D, compute_dtype,
        )
        result_B_T_H_W_D = rearrange(
            self.cross_attn(
                rearrange(normalized_cross, "b t h w d -> b (t h w) d"),
                crossattn_emb,
                rope_emb=rope_emb_L_1_1_D,
                transformer_options=transformer_options,
            ),
            "b (t h w) d -> b t h w d",
            t = T, h=H, w=W,
        )
        del normalized_cross
        x_B_T_H_W_D = cast_gated_residual(x_B_T_H_W_D, gate_cross_attn_B_T_1_1_D, result_B_T_H_W_D, residual_dtype)
        del result_B_T_H_W_D

        normalized_x_B_T_H_W_D = _fn_compute(
            x_B_T_H_W_D,
            self.layer_norm_mlp,
            scale_mlp_B_T_1_1_D,
            shift_mlp_B_T_1_1_D, compute_dtype,
        )
        result_B_T_H_W_D = self.mlp(normalized_x_B_T_H_W_D)
        del normalized_x_B_T_H_W_D
        x_B_T_H_W_D = cast_gated_residual(x_B_T_H_W_D, gate_mlp_B_T_1_1_D, result_B_T_H_W_D, residual_dtype)
        return x_B_T_H_W_D


def cached_cross_attention_modules(block, context, options, dtype, device):
    """Avoid staging Anima cross-K/V weights when their exact output is cached.

    Only the look-ahead scheduler consumes this hint. The real attention
    forward still checks the cache and performs its usual weight cast on a
    miss, including after a condition or model revision change.
    """
    if (type(block) is not Block
            or getattr(block.forward, "__func__", None) is not _NATIVE_ANIMA_BLOCK_FORWARD):
        return ()
    attention = block.cross_attn
    if (type(attention) is not SelfCrossAttention or attention.is_SelfAttn
            or getattr(attention.forward, "__func__", None) is not _NATIVE_ANIMA_CROSS_FORWARD):
        return ()
    dependencies = (attention.k_proj, attention.v_proj, attention.k_norm, attention.v_norm)
    # No H2D benefit when all four weights are already resident. Avoid
    # constructing/cache-probing keys for those blocks.
    if not any(isinstance(getattr(layer, "weight", None), torch.Tensor)
               and layer.weight.device.type == "cpu" for layer in dependencies):
        return ()
    if not cached_invariant_available(attention, "anima_cross_kv", context, options,
                                      geometry = (dtype, device), dependencies=dependencies):
        return ()
    return frozenset(dependencies)


class Anima(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        patch_spatial: int,
        patch_temporal: int,
        model_channels: int = 768,
        concat_padding_mask: bool = True,
        crossattn_emb_channels: int = 1024,
        adaln_lora_dim: int = 256,
        num_blocks: int = 10,
        num_heads: int = 16,
        rope_h_extrapolation_ratio: float = 1.0,
        rope_w_extrapolation_ratio: float = 1.0,
        rope_t_extrapolation_ratio: float = 1.0,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_spatial = patch_spatial
        self.patch_temporal = patch_temporal

        self.pos_embedder = VideoRopePosition3DEmb(
            head_dim=model_channels // num_heads,
            h_extrapolation_ratio=rope_h_extrapolation_ratio,
            w_extrapolation_ratio=rope_w_extrapolation_ratio,
            t_extrapolation_ratio=rope_t_extrapolation_ratio,
        )

        self.t_embedder = nn.Sequential(
            Timesteps(model_channels),
            TimestepEmbedding(model_channels, model_channels),
        )

        in_channels = in_channels + 1 if concat_padding_mask else in_channels
        self.x_embedder = PatchEmbed(
            spatial_patch_size=patch_spatial,
            temporal_patch_size=patch_temporal,
            in_channels=in_channels,
            out_channels=model_channels,
        )

        self.blocks = nn.ModuleList(
            [
                Block(
                    x_dim=model_channels,
                    context_dim=crossattn_emb_channels,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    adaln_lora_dim=adaln_lora_dim,
                )
                for _ in range(num_blocks)
            ]
        )

        self.final_layer = FinalLayer(
            hidden_size=model_channels,
            spatial_patch_size=self.patch_spatial,
            temporal_patch_size=self.patch_temporal,
            out_channels=self.out_channels,
            adaln_lora_dim=adaln_lora_dim,
        )

        self.t_embedding_norm = nn.RMSNorm(model_channels, eps=1e-6)

    def prepare_embedded_sequence(self, x_B_C_T_H_W: torch.Tensor, padding_mask: Optional[torch.Tensor] = None, transformer_options=None) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if padding_mask is None:
            padding_mask = torch.zeros(x_B_C_T_H_W.shape[0], 1, x_B_C_T_H_W.shape[3], x_B_C_T_H_W.shape[4], dtype=x_B_C_T_H_W.dtype, device=x_B_C_T_H_W.device)
        else:
            padding_mask = functional.resize(padding_mask, list(x_B_C_T_H_W.shape[-2:]), interpolation=InterpolationMode.NEAREST)
        x_B_C_T_H_W = torch.cat([x_B_C_T_H_W, padding_mask.unsqueeze(1).expand(-1, -1, x_B_C_T_H_W.shape[2], -1, -1)], dim=1)
        x_B_T_H_W_D = self.x_embedder(x_B_C_T_H_W)

        # Invoke the module (not forward directly) to preserve hooks and dispatch.
        if (type(self.pos_embedder) is VideoRopePosition3DEmb
                and getattr(self.pos_embedder.forward, "__func__", None) is _NATIVE_ANIMA_POSITION_FORWARD
                and invariants_enabled(self.pos_embedder, x_B_T_H_W_D, transformer_options)):
            positions = self.pos_embedder(x_B_T_H_W_D, device=x_B_C_T_H_W.device, transformer_options=transformer_options)
        else:
            positions = self.pos_embedder(x_B_T_H_W_D, device=x_B_C_T_H_W.device)
        return x_B_T_H_W_D, positions, None

    def unpatchify(self, x_B_T_H_W_M: torch.Tensor) -> torch.Tensor:
        x_B_C_Tt_Hp_Wp = rearrange(
            x_B_T_H_W_M,
            "B T H W (p1 p2 t C) -> B C (T t) (H p1) (W p2)",
            p1=self.patch_spatial,
            p2=self.patch_spatial,
            t=self.patch_temporal,
        )
        return x_B_C_Tt_Hp_Wp

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor, context: torch.Tensor, padding_mask: Optional[torch.Tensor] = None, **kwargs):
        orig_shape = list(x.shape)
        from backend.execution.stages.extended_stage_graphs import requested, try_anima_graph, run_legacy_graph
        stage_graph = requested(self, kwargs.get("transformer_options", {}),
                                padding_mask is None and kwargs.keys() <= {"transformer_options", "control"}
                                and kwargs.get("control") is None)

        for ref in dynamic_args.ref_latents:
            if x.shape[0] == 2:  # batch_cond_uncond
                ref = torch.cat((ref, ref), dim=0)
            x = torch.cat((x, ref.to(x)), dim=2)

        x = pad_to_patch_size(x, (self.patch_temporal, self.patch_spatial, self.patch_spatial))
        x_B_C_T_H_W = x
        timesteps_B_T = timesteps
        crossattn_emb = context

        x_B_T_H_W_D, rope_emb_L_1_1_D, extra_pos_emb_None = call_native_with_options(
            self.prepare_embedded_sequence, _NATIVE_ANIMA_PREPARE, x_B_C_T_H_W,
            padding_mask = padding_mask, transformer_options=kwargs.get("transformer_options", {}))

        if timesteps_B_T.ndim == 1:
            timesteps_B_T = timesteps_B_T.unsqueeze(1)
        scheduled = scheduled_embedding(self, timesteps_B_T, x_B_T_H_W_D.dtype)
        if scheduled is None:
            t_embedding_B_T_D, adaln_lora_B_T_3D = self.t_embedder[1](self.t_embedder[0](timesteps_B_T).to(x_B_T_H_W_D.dtype))
            t_embedding_B_T_D = self.t_embedding_norm(t_embedding_B_T_D)
        else:
            t_embedding_B_T_D, adaln_lora_B_T_3D = scheduled

        block_kwargs = {
            "rope_emb_L_1_1_D": rope_emb_L_1_1_D.unsqueeze(1).unsqueeze(0),
            "adaln_lora_B_T_3D": adaln_lora_B_T_3D,
            "extra_per_block_pos_emb": extra_pos_emb_None,
            "transformer_options": kwargs.get("transformer_options", {}),
        }

        # To make fp16 compute_dtype work, we keep the residual stream in fp32 but run attention and MLP modules in fp16.
        if x_B_T_H_W_D.dtype is torch.float16:
            x_B_T_H_W_D = x_B_T_H_W_D.float()

        shard = getattr(self, "_multi_gpu_shard_devices", None)

        with weight_prefetch_scope(x_B_T_H_W_D.device, block_kwargs['transformer_options'], enabled=not shard and not self.training,
                                   owner = self if type(self) is Anima else None,
                                   signature = (tuple(x_B_T_H_W_D.shape), t_embedding_B_T_D.dtype)) as prefetch:
            if prefetch is not None and prefetch.keep_native_contents and len(self.blocks):
                width = x_B_T_H_W_D.shape[-1]
                prefetch.reserve_activations(x_B_T_H_W_D.numel() // width, width,
                                             self.blocks[0].mlp.layer1.out_features,
                                             x_B_T_H_W_D.element_size())
            if (prefetch is not None and type(self) is Anima
                    and single_gpu_flag("remaining_experiments")
                    and cached_invariant_kind_available("anima_cross_kv")
                    and invariants_enabled(self, crossattn_emb, block_kwargs["transformer_options"])):
                # Bind the context/compute geometry for this evaluation only.
                # No previous step's decision survives a new condition.
                options = block_kwargs["transformer_options"]
                compute_dtype, compute_device = t_embedding_B_T_D.dtype, x_B_T_H_W_D.device
                hints = {}

                def cached_modules(block):
                    # A block may be staged twice by adaptive look-ahead.
                    # Compute the advisory decision only once per evaluation.
                    if block not in hints:
                        hints[block] = cached_cross_attention_modules(
                            block, crossattn_emb, options, compute_dtype, compute_device)
                    return hints[block]

                prefetch.cached_module_filter = cached_modules
            for index, block in enumerate(self.blocks):
                if stage_graph and not shard and scheduled is None:
                    graphed = run_legacy_graph(block, x_B_T_H_W_D, prefetch, self.blocks, index,
                        t_embedding_B_T_D.dtype, lambda: try_anima_graph(
                            self, block, index, x_B_T_H_W_D, t_embedding_B_T_D,
                            crossattn_emb, block_kwargs, prefetch=prefetch))
                    if graphed is not None:
                        x_B_T_H_W_D = graphed
                        del graphed
                        continue
                if prefetch is not None:
                    prefetch.stage_ahead(self.blocks, index, t_embedding_B_T_D.dtype)
                if shard and (shard_target := shard_boundary_device(shard, index)) is not None:
                    secondary = shard_target
                    x_B_T_H_W_D = x_B_T_H_W_D.to(secondary)
                    t_embedding_B_T_D = t_embedding_B_T_D.to(secondary)
                    crossattn_emb = crossattn_emb.to(secondary)
                    for name in ("rope_emb_L_1_1_D", "adaln_lora_B_T_3D", "extra_per_block_pos_emb"):
                        value = block_kwargs[name]
                        if value is not None:
                            block_kwargs[name] = value.to(secondary)
                with torch.cuda.device(x_B_T_H_W_D.device) if shard else nullcontext():
                    with prefetch.compute_scope() if prefetch is not None else nullcontext():
                        x_B_T_H_W_D = run_stage(block, x_B_T_H_W_D,
                            x_B_T_H_W_D,
                            t_embedding_B_T_D,
                            crossattn_emb,
                            **block_kwargs,
                        )
                if prefetch is not None:
                    prefetch.discard(block)

        if shard:
            primary = shard[0]
            x_B_T_H_W_D = x_B_T_H_W_D.to(primary)
            t_embedding_B_T_D = t_embedding_B_T_D.to(primary)
            adaln_lora_B_T_3D = adaln_lora_B_T_3D.to(primary)
        x_B_T_H_W_O = self.final_layer(x_B_T_H_W_D.to(crossattn_emb.dtype), t_embedding_B_T_D, adaln_lora_B_T_3D=adaln_lora_B_T_3D)
        x_B_C_Tt_Hp_Wp = self.unpatchify(x_B_T_H_W_O)[:, :, : orig_shape[-3], : orig_shape[-2], : orig_shape[-1]]
        return x_B_C_Tt_Hp_Wp


# region LLM


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return torch.addcmul(x * cos, rotate_half(x), sin)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim):
        super().__init__()
        self.rope_theta = 10000
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).to(dtype=torch.float) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type: str = "cpu" if is_device_mps(x.device) else x.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class Attention(nn.Module):
    def __init__(self, query_dim, context_dim, n_heads, head_dim):
        super().__init__()

        inner_dim = head_dim * n_heads
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.query_dim = query_dim
        self.context_dim = context_dim

        self.q_proj = nn.Linear(query_dim, inner_dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

        self.k_proj = nn.Linear(context_dim, inner_dim, bias=False)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

        self.v_proj = nn.Linear(context_dim, inner_dim, bias=False)

        self.o_proj = nn.Linear(inner_dim, query_dim, bias=False)

    def forward(self, x, mask=None, context=None, position_embeddings=None, position_embeddings_context=None):
        context = x if context is None else context
        input_shape = x.shape[:-1]
        q_shape = (*input_shape, self.n_heads, self.head_dim)
        context_shape = context.shape[:-1]
        kv_shape = (*context_shape, self.n_heads, self.head_dim)

        query_states = self.q_norm(self.q_proj(x).view(q_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(context).view(kv_shape)).transpose(1, 2)
        value_states = self.v_proj(context).view(kv_shape).transpose(1, 2)

        if position_embeddings is not None:
            assert position_embeddings_context is not None
            cos, sin = position_embeddings
            query_states = apply_rotary_pos_emb(query_states, cos, sin)
            cos, sin = position_embeddings_context
            key_states = apply_rotary_pos_emb(key_states, cos, sin)

        query_states, key_states, value_states = match_attention_dtypes(query_states, key_states, value_states)
        attn_output = scaled_dot_product_attention(query_states, key_states, value_states, attn_mask=mask)

        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output

    def init_weights(self):
        torch.nn.init.zeros_(self.o_proj.weight)


class TransformerBlock(nn.Module):
    def __init__(self, source_dim, model_dim, num_heads=16, mlp_ratio=4.0, use_self_attn=False, layer_norm=False):
        super().__init__()
        self.use_self_attn = use_self_attn

        if self.use_self_attn:
            self.norm_self_attn = nn.LayerNorm(model_dim) if layer_norm else nn.RMSNorm(model_dim, eps=1e-6)
            self.self_attn = Attention(
                query_dim=model_dim,
                context_dim=model_dim,
                n_heads=num_heads,
                head_dim=model_dim // num_heads,
            )

        self.norm_cross_attn = nn.LayerNorm(model_dim) if layer_norm else nn.RMSNorm(model_dim, eps=1e-6)
        self.cross_attn = Attention(
            query_dim=model_dim,
            context_dim=source_dim,
            n_heads=num_heads,
            head_dim=model_dim // num_heads,
        )

        self.norm_mlp = nn.LayerNorm(model_dim) if layer_norm else nn.RMSNorm(model_dim, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(model_dim, int(model_dim * mlp_ratio)), nn.GELU(), nn.Linear(int(model_dim * mlp_ratio), model_dim))

    def forward(self, x: torch.Tensor, context, target_attention_mask=None, source_attention_mask=None, position_embeddings=None, position_embeddings_context=None):
        if self.use_self_attn:
            normed = self.norm_self_attn(x)
            attn_out = self.self_attn(normed, mask=target_attention_mask, position_embeddings=position_embeddings, position_embeddings_context=position_embeddings)
            x.add_(attn_out)

        normed = self.norm_cross_attn(x)
        attn_out = self.cross_attn(normed, mask=source_attention_mask, context=context, position_embeddings=position_embeddings, position_embeddings_context=position_embeddings_context)
        x.add_(attn_out)

        x.add_(self.mlp(self.norm_mlp(x)))
        return x

    def init_weights(self):
        torch.nn.init.zeros_(self.mlp[2].weight)
        self.cross_attn.init_weights()


class LLMAdapter(nn.Module):
    def __init__(self, source_dim=1024, target_dim=1024, model_dim=1024, num_layers=6, num_heads=16, use_self_attn=True, layer_norm=False):
        super().__init__()

        self.embed = nn.Embedding(32128, target_dim)
        self.in_proj = nn.Identity()
        self.rotary_emb = RotaryEmbedding(model_dim // num_heads)
        self.blocks = nn.ModuleList([TransformerBlock(source_dim, model_dim, num_heads=num_heads, use_self_attn=use_self_attn, layer_norm=layer_norm) for _ in range(num_layers)])
        self.out_proj = nn.Linear(model_dim, target_dim)
        self.norm = nn.RMSNorm(target_dim, eps=1e-6)

    def forward(self, source_hidden_states, target_input_ids, target_attention_mask=None, source_attention_mask=None):
        if target_attention_mask is not None:
            target_attention_mask = target_attention_mask.to(torch.bool)
            if target_attention_mask.ndim == 2:
                target_attention_mask = target_attention_mask.unsqueeze(1).unsqueeze(1)

        if source_attention_mask is not None:
            source_attention_mask = source_attention_mask.to(torch.bool)
            if source_attention_mask.ndim == 2:
                source_attention_mask = source_attention_mask.unsqueeze(1).unsqueeze(1)

        x = self.in_proj(self.embed(target_input_ids))
        context = source_hidden_states.to(dtype=x.dtype)
        position_ids = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        position_ids_context = torch.arange(context.shape[1], device=x.device).unsqueeze(0)
        position_embeddings = self.rotary_emb(x, position_ids)
        position_embeddings_context = self.rotary_emb(x, position_ids_context)
        for block in self.blocks:
            x = block(x, context, target_attention_mask=target_attention_mask, source_attention_mask=source_attention_mask, position_embeddings=position_embeddings, position_embeddings_context=position_embeddings_context)
        return self.norm(self.out_proj(x))


_NATIVE_ANIMA_PREPARE = Anima.prepare_embedded_sequence
_NATIVE_ANIMA_POSITION_FORWARD = VideoRopePosition3DEmb.forward
_NATIVE_ANIMA_BLOCK_FORWARD = Block.forward
_NATIVE_ANIMA_CROSS_FORWARD = SelfCrossAttention.forward
_NATIVE_ANIMA_FORWARD = Anima.forward
_NATIVE_ANIMA_MLP = GPT2FeedForward.forward
_NATIVE_ANIMA_QKV = SelfCrossAttention.compute_qkv
_NATIVE_ANIMA_ATTENTION = SelfCrossAttention.compute_attention
_NATIVE_ANIMA_ATTENTION_OP = SelfCrossAttention.torch_attention_op
