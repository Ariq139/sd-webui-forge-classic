# reference: https://github.com/comfyanonymous/ComfyUI/blob/v0.3.64/comfy/sd.py#L273

import itertools
import math
from dataclasses import dataclass
from typing import Callable

import torch

from backend import memory_management
from backend.args import args as forge_args
from backend.memory.recovery.cuda_oom_recovery import release_retry_memory
from backend.memory.recovery.memory_errors import is_cuda_allocation_oom, is_device_allocation_oom
from backend.vae.tiling.vae_tile_policy import fit_tiles, tile_memory, video_tile_memory, retry_tiles
from backend.patcher.base import ModelPatcher
from backend.vae.placement.vae_phase_placement import vae_residency_request


def _quantize_fp8_vae_weights(model: torch.nn.Module, storage_dtype: torch.dtype) -> int:
    """Store VAE Conv/Linear weights in scaled FP8."""
    if storage_dtype not in memory_management.FLOAT8_TYPES:
        return 0

    quantized_count = 0
    fp8_max = torch.finfo(storage_dtype).max
    supported_layers = (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d, torch.nn.Linear)

    for layer in model.modules():
        if not isinstance(layer, supported_layers) or not hasattr(layer, "parameters_manual_cast"):
            continue
        weight = getattr(layer, "weight", None)
        if weight is None or weight.ndim < 2:
            continue

        with torch.no_grad():
            weight_fp32 = weight.detach().to(dtype=torch.float32)
            reduce_dims = tuple(range(1, weight_fp32.ndim))
            scale = weight_fp32.abs().amax(dim=reduce_dims, keepdim=True)
            scale = torch.where(torch.isfinite(scale) & (scale > 0), scale / fp8_max, torch.ones_like(scale))
            quantized = torch.clamp(weight_fp32 / scale, min=-fp8_max, max=fp8_max).to(storage_dtype)
            layer.weight = torch.nn.Parameter(quantized, requires_grad=False)
        if "weight_scale" in layer._buffers:
            layer.weight_scale = scale
        else:
            layer.register_buffer("weight_scale", scale, persistent=True)
        layer.parameters_manual_cast = True
        quantized_count += 1

    return quantized_count


@torch.inference_mode()
def tiled_scale_multidim(samples, function, tile=(64, 64), overlap=8, upscale_amount=4, out_channels=3, output_device="cpu", downscale=False, index_formulas=None, *, allow_pair=None, accumulate_into=None, group_limit=None, execution_device=None):
    """https://github.com/comfyanonymous/ComfyUI/blob/v0.3.64/comfy/utils.py#L901"""
    dims = len(tile)
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.vae.tiling.vae_tile_policy import consecutive_tile_groups, feather_mask, decode_group_outputs
    if group_limit is not None and execution_device is None:
        raise ValueError("Native tile batching requires an execution device")
    compact_blending = dims == 2 and single_gpu_flag("memory_safeguards")
    reuse_masks = dims == 2 and (compact_blending or single_gpu_flag("remaining_experiments"))
    masks = {}
    mask_bytes = 0
    retry_group_limit = None

    def limit_for(tile_tensor):
        limit = group_limit(tile_tensor)
        return limit if retry_group_limit is None else min(limit, retry_group_limit)

    def reduce_group(limit):
        nonlocal retry_group_limit
        retry_group_limit = limit if retry_group_limit is None else min(limit, retry_group_limit)

    if not (isinstance(upscale_amount, (tuple, list))):
        upscale_amount = [upscale_amount] * dims

    if not (isinstance(overlap, (tuple, list))):
        overlap = [overlap] * dims

    if index_formulas is None:
        index_formulas = upscale_amount

    if not (isinstance(index_formulas, (tuple, list))):
        index_formulas = [index_formulas] * dims

    def get_upscale(dim, val):
        up = upscale_amount[dim]
        if callable(up):
            return up(val)
        else:
            return up * val

    def get_downscale(dim, val):
        up = upscale_amount[dim]
        if callable(up):
            return up(val)
        else:
            return val / up

    def get_upscale_pos(dim, val):
        up = index_formulas[dim]
        if callable(up):
            return up(val)
        else:
            return up * val

    def get_downscale_pos(dim, val):
        up = index_formulas[dim]
        if callable(up):
            return up(val)
        else:
            return val / up

    if downscale:
        get_scale = get_downscale
        get_pos = get_downscale_pos
    else:
        get_scale = get_upscale
        get_pos = get_upscale_pos

    def mult_list_upscale(a):
        out = []
        for i in range(len(a)):
            out.append(round(get_scale(i, a[i])))
        return out

    shape = [samples.shape[0], out_channels] + mult_list_upscale(samples.shape[2:])
    from backend.vae.transfer.vae_stripes import StripeAccumulator, stripe_execution_supported, same_output_device
    stripes = compact_blending and stripe_execution_supported(samples, upscale_amount, index_formulas)
    if accumulate_into is not None:
        if not stripes or list(accumulate_into.shape) != shape or not same_output_device(accumulate_into.device, output_device):
            raise ValueError("VAE accumulation requires matching 2D stripe geometry")
        output = accumulate_into
    else:
        output = torch.empty(shape, device=output_device)

    for b in range(samples.shape[0]):
        s = samples[b : b + 1]

        if all(s.shape[d + 2] <= tile[d] for d in range(dims)):
            decoded = function(s).to(output_device)
            if accumulate_into is not None:
                output[b : b + 1].add_(decoded.to(output.dtype))
            else:
                output[b : b + 1] = decoded
            continue

        stripe = StripeAccumulator(output[b:b + 1], add=accumulate_into is not None) if stripes else None
        if stripe is None:
            # Original full accumulation for 3D and unsupported geometry.
            out = output[b : b + 1].zero_() if compact_blending else torch.zeros(
                [s.shape[0], out_channels] + mult_list_upscale(s.shape[2:]), device=output_device)
            out_div = torch.zeros([s.shape[0], 1 if compact_blending else out_channels] + mult_list_upscale(s.shape[2:]), device=output_device)

        positions = [range(0, s.shape[d + 2] - overlap[d], tile[d] - overlap[d]) if s.shape[d + 2] > tile[d] else [0] for d in range(dims)]

        def tiles():
            for it in itertools.product(*positions):
                s_in = s
                upscaled = []
                for d in range(dims):
                    pos = max(0, min(s.shape[d + 2] - overlap[d], it[d]))
                    length = min(tile[d], s.shape[d + 2] - pos)
                    s_in = s_in.narrow(d + 2, pos, length)
                    upscaled.append(round(get_pos(d, pos)))
                yield s_in, upscaled

        groups = consecutive_tile_groups(tiles(), allow_pair, max_group=limit_for if group_limit is not None else None) if (
            allow_pair is not None or group_limit is not None) else ((item,) for item in tiles())
        for group in groups:
            decoded = None
            if group_limit is not None:
                outputs = decode_group_outputs(group, function, output_device, execution_device,
                                               lambda: release_retry_memory(execution_device), on_reduce=reduce_group)
            elif len(group) == 2:
                try:
                    decoded = function(torch.cat([item[0] for item in group], dim=0)).to(output_device)
                except Exception as error:
                    if not memory_management.is_oom(error):
                        raise
                if decoded is None:
                    # Release the failed optional pair before retrying each tile.
                    memory_management.soft_empty_cache(force=True)
                elif decoded.shape[0] != 2:
                    raise RuntimeError("Native tiled VAE decode changed batch size")
            if group_limit is None:
                outputs = decoded.split(1) if decoded is not None else (
                    function(item[0]).to(output_device) for item in group)
            for (_, upscaled), ps in zip(group, outputs):
                feathers = tuple(round(get_scale(d, overlap[d])) for d in range(dims))
                if reuse_masks and type(ps) is torch.Tensor:
                    key = (tuple(ps.shape[2:]), feathers, ps.dtype, ps.device)
                    mask = masks.get(key)
                    if mask is None:
                        mask = feather_mask(key[0], feathers, dtype=ps.dtype, device=ps.device)
                        size = mask.numel() * mask.element_size()
                        if mask_bytes + size <= 8 * 1024**2:
                            masks[key] = mask
                            mask_bytes += size
                else:
                    mask = torch.ones_like(ps[:, :1] if compact_blending else ps)
                    for d in range(2, dims + 2):
                        feather = feathers[d - 2]
                        if feather >= mask.shape[d]:
                            continue
                        for t in range(feather):
                            a = (t + 1) / feather
                            mask.narrow(d, t, 1).mul_(a)
                            mask.narrow(d, mask.shape[d] - 1 - t, 1).mul_(a)

                if stripe is not None:
                    stripe.blend(ps, mask, upscaled[0], upscaled[1],
                                 fused = single_gpu_flag("remaining_experiments"))
                    del ps
                    continue
                o = out
                o_d = out_div
                for d in range(dims):
                    o = o.narrow(d + 2, upscaled[d], mask.shape[d + 2])
                    o_d = o_d.narrow(d + 2, upscaled[d], mask.shape[d + 2])

                o.add_(ps * mask)
                o_d.add_(mask)
                del ps
            del outputs, decoded

        if stripe is not None:
            stripe.finish()
        elif compact_blending:
            out.div_(out_div)
        else:
            output[b : b + 1] = out / out_div
    return output


def tiled_scale(samples, function, tile_x=64, tile_y=64, overlap=8, upscale_amount=4, out_channels=3, output_device="cpu", *, allow_pair=None, accumulate_into=None, group_limit=None, execution_device=None):
    return tiled_scale_multidim(samples, function, (tile_y, tile_x), overlap=overlap, upscale_amount=upscale_amount, out_channels=out_channels, output_device=output_device, allow_pair=allow_pair, accumulate_into=accumulate_into, group_limit=group_limit, execution_device=execution_device)


@dataclass(frozen=True)
class VAEGeometry:
    """Tensor dimensions, scale formulas and workspace estimates, not model identity."""
    latent_dim: int
    latent_channels: int
    upscale_ratio: object
    downscale_ratio: object
    memory_used_encode: Callable
    memory_used_decode: Callable
    output_channels: int = 3
    upscale_index_formula: tuple | None = None
    downscale_index_formula: tuple | None = None
    allowed_dtypes: tuple | None = None
    pad_channel_value: float | None = None


def legacy_vae_geometry(model, *, is_wan=False, is_qwen21=False, is_flux2=False, is_mugen=False):
    """Translate the historical constructor keywords into the geometry contract."""
    dtypes = (torch.bfloat16, torch.float16, torch.float32)
    if is_qwen21:
        return VAEGeometry(2, 64, 16, 16,
                           lambda shape, dtype: 350 * shape[2] * shape[3] * memory_management.dtype_size(dtype),
                           lambda shape, dtype: 700 * shape[2] * shape[3] * 256 * memory_management.dtype_size(dtype),
                           output_channels=4, allowed_dtypes=dtypes, pad_channel_value=1.0)
    if is_wan:
        striped = hasattr(model, "conv1") and hasattr(model, "conv2")
        channels = int(model.decoder.head[-1].out_channels) if hasattr(model.decoder, "head") else 3
        return VAEGeometry(
            3, int(model.config.z_dim), (lambda a: max(0, a * 4 - 3), 8, 8),
            (lambda a: max(0, math.floor((a + 3) / 4)), 8, 8),
            lambda shape, dtype: (400 if striped and shape[2] == 1 else 1500 if shape[2] <= 4 else 6000) * shape[3] * shape[4] * memory_management.dtype_size(dtype),
            lambda shape, dtype: (600 if striped and shape[2] == 1 else 2200 if shape[2] <= 4 else 7000) * shape[3] * shape[4] * 64 * memory_management.dtype_size(dtype),
            output_channels=channels, upscale_index_formula=(4, 8, 8), downscale_index_formula=(4, 8, 8),
            allowed_dtypes=dtypes)
    channels = getattr(model.config, "latent_channels", None)
    if channels is None:
        channels = getattr(model, "z_dim", None)
    channels = 32 if is_mugen else int(channels)
    ratio = 16 if is_flux2 else 8
    return VAEGeometry(
        2, 128 if is_flux2 else channels, ratio, ratio,
        lambda shape, dtype: 1767 * shape[2] * shape[3] * memory_management.dtype_size(dtype),
        lambda shape, dtype: 2178 * shape[2] * shape[3] * 64 * memory_management.dtype_size(dtype) * (4.0 if is_flux2 else 1))


class VAE:
    def __init__(self, model=None, device=None, dtype=None, no_init=False, *, is_wan=False, is_qwen21=False, is_flux2=False, is_mugen=False, geometry=None):
        if no_init:
            return

        geometry = geometry if geometry is not None else legacy_vae_geometry(
            model, is_wan=is_wan, is_qwen21=is_qwen21, is_flux2=is_flux2, is_mugen=is_mugen)
        for name in ("latent_dim", "latent_channels", "upscale_ratio", "downscale_ratio",
                     "memory_used_encode", "memory_used_decode", "output_channels",
                     "upscale_index_formula", "downscale_index_formula"):
            setattr(self, name, getattr(geometry, name))
        if geometry.pad_channel_value is not None:
            self.pad_channel_value = geometry.pad_channel_value
        if geometry.allowed_dtypes is not None:
            dtype = dtype or memory_management.vae_dtype(allowed_dtypes=list(geometry.allowed_dtypes))

        self.first_stage_model = model.eval()

        self.device = device or memory_management.vae_device()
        offload_device = memory_management.vae_offload_device()

        self.vae_dtype = dtype or memory_management.vae_dtype()
        self.first_stage_model.to(self.vae_dtype)
        self.vae_storage_dtype = memory_management.vae_storage_dtype()
        if self.vae_storage_dtype != self.vae_dtype:
            try:
                quantized_count = _quantize_fp8_vae_weights(self.first_stage_model, self.vae_storage_dtype)
                if quantized_count > 0:
                    memory_management.logger.info("Stored %s VAE layers in %s; compute dtype remains %s", quantized_count, self.vae_storage_dtype, self.vae_dtype)
                else:
                    self.vae_storage_dtype = self.vae_dtype
                    memory_management.logger.warning("No Forge-managed VAE Conv/Linear layers were found; FP8 VAE storage was not applied")
            except Exception as e:
                self.vae_storage_dtype = self.vae_dtype
                memory_management.logger.warning("FP8 VAE storage was unavailable; using %s instead: %s", self.vae_dtype, e)
        self.output_device = memory_management.intermediate_device()

        self.patcher = ModelPatcher(self.first_stage_model, load_device=self.device, offload_device=offload_device)
        self.is_wan = is_wan

    @property
    def temporal(self):
        return self.latent_dim == 3

    def clone(self):
        n = VAE(no_init=True)
        n.patcher = self.patcher.clone()
        n.output_channels = self.output_channels
        n.memory_used_encode = self.memory_used_encode
        n.memory_used_decode = self.memory_used_decode
        n.downscale_ratio = self.downscale_ratio
        n.latent_channels = self.latent_channels
        n.latent_dim = self.latent_dim
        n.upscale_ratio = self.upscale_ratio
        n.upscale_index_formula = self.upscale_index_formula
        n.downscale_index_formula = self.downscale_index_formula
        n.output_channels = self.output_channels
        n.first_stage_model = self.first_stage_model
        n.device = self.device
        n.vae_dtype = self.vae_dtype
        n.vae_storage_dtype = self.vae_storage_dtype
        n.output_device = self.output_device
        n.is_wan = self.is_wan
        if hasattr(self, "pad_channel_value"):
            n.pad_channel_value = self.pad_channel_value
        return n

    def _load_for_phase(self, samples, memory_used, *, encode):
        if self.device.type != "cuda":
            memory_management.load_models_gpu([self.patcher], memory_required=memory_used)
            return
        from backend.memory.placement.placement_scope import placement_scope
        from backend.vae.placement.vae_phase_placement import requested_vae_phase, vae_placement_request
        scope = requested_vae_phase(self, samples, encode=encode)
        with placement_scope(self.patcher.model, scope), vae_placement_request(self, scope, encode=encode):
            memory_management.load_models_gpu([self.patcher], memory_required=memory_used)

    def _load_for_decode(self, samples, memory_used):
        self._load_for_phase(samples, memory_used, encode=False)

    def _decode_model(self, samples):
        from backend.vae.placement.vae_phase_placement import vae_stage_capture
        with vae_stage_capture(self, samples, encode=False):
            if not self.temporal:
                return self.first_stage_model.decode(samples)
            from backend.model_specific.wan.wan_decode_transfer import single_frame_decode
            with single_frame_decode(self, samples):
                return self.first_stage_model.decode(samples)

    def _encode_model(self, samples):
        from backend.vae.placement.vae_phase_placement import vae_stage_capture
        with vae_stage_capture(self, samples, encode=True):
            return self.first_stage_model.encode(samples)

    def _tile_estimate(self, samples, output_device, *, encode, tile_t=None):
        if (self.device.type not in ("cuda", "xpu")
                or getattr(forge_args, "disable_auto_performance", False)):
            return None
        ratio = self.downscale_ratio if encode else self.upscale_ratio
        target = torch.device(output_device)
        same_device = (target.type == self.device.type
                       and (target.index is None or self.device.index is None or target.index == self.device.index))
        estimate = self.memory_used_encode if encode else self.memory_used_decode
        if self.temporal:
            if samples.ndim != 5 or tile_t is None or not isinstance(ratio, (tuple, list)) or len(ratio) != 3:
                return None
            return lambda x, y: video_tile_memory(
                samples.shape, tile_t, x, y, estimate, self.vae_dtype,
                output_scale = ratio, output_channels=self.latent_channels if encode else self.output_channels,
                output_on_device = same_device, downscale=encode)
        if samples.ndim != 4 or not isinstance(ratio, (int, float)) or ratio <= 0:
            return None
        from backend.vae.transfer.vae_stripes import stripe_execution_supported
        scale = 1 / ratio if encode else ratio
        stripes = stripe_execution_supported(samples, (scale,), (scale,))
        return lambda x, y: tile_memory(
            samples.shape, x, y, estimate, self.vae_dtype,
            output_scale = scale,
            output_channels = self.latent_channels if encode else self.output_channels,
            output_on_device = same_device, stripes=stripes)

    def _adaptive_tile_retry(self):
        from backend.single_gpu_fastpaths import single_gpu_flag
        return self.device.type == "cuda" and (single_gpu_flag("memory_safeguards") or single_gpu_flag("remaining_experiments"))

    def decode_tiled_(self, samples, tile_x=64, tile_y=64, overlap=16, output_device=None):
        output_device = self.output_device if output_device is None else output_device
        from backend.single_gpu_fastpaths import single_gpu_flag
        from backend.vae.tiling.vae_tile_transfer import float_tile, own_staged_tile, stage_decode_tiles
        transfer_enabled = single_gpu_flag("vae_host_tile_transfer")
        tiles = ((tile_y * 2, tile_x // 2), (tile_y // 2, tile_x * 2), (tile_y, tile_x))
        staged = stage_decode_tiles(samples, self.device, self.vae_dtype, tiles,
                                    self.memory_used_decode, output_device, enabled = transfer_enabled)
        reused = staged is not samples
        samples = staged

        def decode_fn(a):
            value = a.to(self.vae_dtype).to(self.device)
            value = own_staged_tile(value, reused)
            from backend.vae.placement.vae_phase_placement import vae_stage_capture
            with vae_stage_capture(self, value, encode=False):
                return float_tile(self.first_stage_model.decode(value), output_device, enabled=transfer_enabled)

        group_limit = None
        if single_gpu_flag("remaining_experiments") and samples.ndim == 4 and self.device.type == "cuda":
            from backend.vae.placement.vae_phase_placement import native_vae_kind
            from backend.memory.placement.placement_scope import applied_scope, excluded
            from backend.memory.pressure.physical_vram import cuda_free_bytes
            from backend.vae.tiling.vae_tile_policy import tile_group_capacity
            model = self.first_stage_model
            scope = applied_scope(model)
            # A proved inactive encoder can remain on the CPU. Every active
            # decode parameter must be resident, including Flux2 preprocessing.
            if (native_vae_kind(self, samples, "remaining_experiments") in ("image", "qwen2d")
                    and all(name.split(".")[0] in ("encoder", "quant_conv") for name, _ in scope)
                    and all(p.device == self.device or excluded(scope, name)
                            for name, p in model.named_parameters())
                    and not any(getattr(m, "weight_scale", None) is not None for m in model.modules())):
                def group_limit(tile):
                    from backend.vae.transfer.vae_stripes import same_output_device
                    target = torch.device(output_device)
                    if (memory_management.host_pressure_level()
                            or type(self.upscale_ratio) not in (int, float) or self.upscale_ratio <= 0
                            or target.type != "cpu" and not same_output_device(self.device, target)):
                        return 1
                    input_bytes = tile.numel() * max(tile.element_size(), memory_management.dtype_size(self.vae_dtype))
                    output_bytes = math.prod(round(v * self.upscale_ratio) for v in tile.shape[-2:]) * self.output_channels * 4
                    per_tile = self.memory_used_decode(tile.shape, self.vae_dtype) + 2 * input_bytes + 2 * output_bytes
                    cpu_output = torch.device(output_device).type == "cpu"
                    host_cost = 2 * ((input_bytes if tile.device.type == "cpu" else 0) + (output_bytes if cpu_output else 0))
                    host_free = memory_management.get_free_memory(torch.device("cpu")) // 4 if host_cost else None
                    return tile_group_capacity(cuda_free_bytes(self.device), per_tile,
                                               margin=512 * 1024**2,
                                               host_free=host_free, host_per_tile=host_cost)
        common = dict(upscale_amount=self.upscale_ratio, out_channels=self.output_channels,
                      output_device=output_device, group_limit=group_limit, execution_device=self.device)
        first = tiled_scale(samples, decode_fn, tile_x // 2, tile_y * 2, overlap, **common)
        if single_gpu_flag("memory_safeguards"):
            from backend.vae.transfer.vae_stripes import stripe_execution_supported, same_output_device
            if (stripe_execution_supported(samples, (self.upscale_ratio,), (self.upscale_ratio,))
                    and same_output_device(first.device, output_device)):
                tiled_scale(samples, decode_fn, tile_x * 2, tile_y // 2, overlap, **common, accumulate_into=first)
                tiled_scale(samples, decode_fn, tile_x, tile_y, overlap, **common, accumulate_into=first)
                return self.process_output(first.div_(3.0))
            first.add_(tiled_scale(samples, decode_fn, tile_x * 2, tile_y // 2, overlap, **common))
            first.add_(tiled_scale(samples, decode_fn, tile_x, tile_y, overlap, **common))
            return self.process_output(first.div_(3.0))
        return self.process_output((first
                                    + tiled_scale(samples, decode_fn, tile_x * 2, tile_y // 2, overlap, **common)
                                    + tiled_scale(samples, decode_fn, tile_x, tile_y, overlap, **common)) / 3.0)

    def decode_tiled_3d(self, samples, tile_t=None, tile_x=32, tile_y=32, overlap=(1, 8, 8), output_device=None):
        output_device = self.output_device if output_device is None else output_device
        # No implicit temporal subdivision of a causal sequence.
        tile_t = max(2, samples.shape[2]) if tile_t is None else tile_t
        from backend.single_gpu_fastpaths import single_gpu_flag
        from backend.vae.tiling.vae_tile_transfer import float_tile, own_staged_tile, stage_decode_tiles
        transfer_enabled = single_gpu_flag("vae_host_tile_transfer")
        staged = stage_decode_tiles(samples, self.device, self.vae_dtype, ((tile_t, tile_x, tile_y),),
                                    self.memory_used_decode, output_device, enabled = transfer_enabled)
        reused = staged is not samples
        samples = staged

        def decode_fn(a):
            value = a.to(device=self.device, dtype=self.vae_dtype)
            value = own_staged_tile(value, reused)
            return float_tile(self._decode_model(value), output_device, enabled=transfer_enabled)

        return self.process_output(tiled_scale_multidim(samples, decode_fn, tile=(tile_t, tile_x, tile_y), overlap=overlap, upscale_amount=self.upscale_ratio, out_channels=self.output_channels, index_formulas=self.upscale_index_formula, output_device=output_device))

    def encode_tiled_(self, pixel_samples, tile_x=512, tile_y=512, overlap=64, output_device=None):
        output_device = self.output_device if output_device is None else output_device
        from backend.single_gpu_fastpaths import single_gpu_flag
        from backend.vae.tiling.vae_tile_transfer import float_tile
        transfer_enabled = single_gpu_flag("vae_host_tile_transfer")

        def encode_fn(a):
            value = self._encode_model(self.process_input(a).to(self.vae_dtype).to(self.device))
            return float_tile(value, output_device, enabled=transfer_enabled)

        scale = 1 / self.downscale_ratio
        common = dict(upscale_amount=scale, out_channels=self.latent_channels, output_device=output_device)
        samples = tiled_scale(pixel_samples, encode_fn, tile_x, tile_y, overlap, **common)
        from backend.vae.transfer.vae_stripes import stripe_execution_supported, same_output_device
        if (stripe_execution_supported(pixel_samples, (scale,), (scale,))
                and same_output_device(samples.device, output_device)):
            tiled_scale(pixel_samples, encode_fn, tile_x * 2, tile_y // 2, overlap, **common, accumulate_into=samples)
            tiled_scale(pixel_samples, encode_fn, tile_x // 2, tile_y * 2, overlap, **common, accumulate_into=samples)
        else:
            samples += tiled_scale(pixel_samples, encode_fn, tile_x * 2, tile_y // 2, overlap, **common)
            samples += tiled_scale(pixel_samples, encode_fn, tile_x // 2, tile_y * 2, overlap, **common)
        return samples.div_(3.0)

    def encode_tiled_3d(self, samples, tile_t=None, tile_x=512, tile_y=512, overlap=(1, 64, 64), output_device=None):
        output_device = self.output_device if output_device is None else output_device
        tile_t = max(2, samples.shape[2]) if tile_t is None else tile_t
        from backend.single_gpu_fastpaths import single_gpu_flag
        from backend.vae.tiling.vae_tile_transfer import float_tile
        transfer_enabled = single_gpu_flag("vae_host_tile_transfer")

        def encode_fn(a):
            value = self._encode_model(self.process_input(a).to(self.vae_dtype).to(self.device))
            return float_tile(value, output_device, enabled=transfer_enabled)

        return tiled_scale_multidim(samples, encode_fn, tile=(tile_t, tile_x, tile_y), overlap=overlap, upscale_amount=self.downscale_ratio, out_channels=self.latent_channels, downscale=True, index_formulas=self.downscale_index_formula, output_device=output_device)

    @vae_residency_request
    def decode(self, samples_in: torch.Tensor, output_device=None, *, legacy_dtype=None):
        output_device = self.output_device if output_device is None else output_device
        from backend.vae.image_postprocessing import legacy_pixel_storage

        def finish(value):
            return legacy_pixel_storage(value, legacy_dtype) if legacy_dtype is not None else value

        if memory_management.VAE_ALWAYS_TILED:
            return finish(self.decode_tiled(samples_in, output_device=output_device, _adaptive=self._adaptive_tile_retry()))

        if self.temporal and samples_in.ndim == 5 and samples_in.shape[2] > 1 and torch.device(output_device).type == "cpu":
            from backend.model_specific.wan.video_memory import decode_to_host
            retry_stream = False
            try:
                streamed = decode_to_host(self, samples_in)
            except Exception as error:
                if not is_device_allocation_oom(error, self.device):
                    raise
                from traceback import clear_frames
                clear_frames(error.__traceback__)
                streamed = None
                retry_stream = True
            if retry_stream:
                # The failed causal history and exception frame have unwound.
                release_retry_memory(self.device)
                return finish(self.decode_tiled(samples_in, output_device=output_device, _adaptive=self._adaptive_tile_retry()))
            if streamed is not None:
                return finish(streamed).movedim(1, -1)

        pixel_samples = None
        completed = 0
        batch_number = 1
        _tile = False
        from backend.vae.vae_chunk_recovery import eligible as chunk_recovery_eligible, can_resume, finish_remaining
        resume = chunk_recovery_eligible(self, samples_in, output_device)
        placement_ready = False

        try:
            memory_used = self.memory_used_decode(samples_in.shape, self.vae_dtype)
            self._load_for_decode(samples_in, memory_used)
            placement_ready = True
            free_memory = memory_management.get_free_memory(self.device)
            batch_number = int(free_memory / memory_used)
            batch_number = max(1, batch_number)

            from backend.single_gpu_fastpaths import single_gpu_flag
            from backend.vae.transfer.vae_output_transfer import OutputTransfer
            enabled = (type(self) is VAE and torch.device(self.device).type == "cuda"
                       and torch.device(output_device).type == "cpu"
                       and (samples_in.ndim == 4 and not self.temporal or samples_in.ndim == 5 and self.temporal)
                       and batch_number < samples_in.shape[0]
                       and single_gpu_flag("vae_host_tile_transfer")
                       and getattr(self, "process_output", None) is VAE.process_output
                       and getattr(self._decode_model, "__func__", None) is _NATIVE_VAE_DECODE_MODEL)

            if enabled:
                from backend.vae.placement.vae_phase_placement import native_vae_kind
                enabled = native_vae_kind(self, samples_in, "vae_host_tile_transfer") is not None

            if enabled:
                def store(index, raw):
                    nonlocal pixel_samples, completed
                    out = finish(self.process_output(raw))
                    if pixel_samples is None:
                        if out.shape[0] == samples_in.shape[0]:
                            pixel_samples = out
                            completed = out.shape[0]
                            return
                        pixel_samples = torch.empty((samples_in.shape[0],) + tuple(out.shape[1:]), device=output_device, dtype=out.dtype)
                    pixel_samples[index : index + out.shape[0]] = out
                    completed = index + out.shape[0]
    
                def decode_chunk(index):
                    # A failed decode unwinds its input and intermediate
                    # owners before the ordinary retry below.
                    chunk = samples_in[index : index + batch_number].to(device=self.device, dtype=self.vae_dtype)
                    return self._decode_model(chunk)

                with OutputTransfer(self.device, enabled, memory_used * batch_number) as transfer:
                    for x in range(0, samples_in.shape[0], batch_number):
                        if not transfer.can_overlap():
                            transfer.enabled = False
                            previous = transfer.take()
                            if previous is not None:
                                store(*previous)
                            del previous
                        retry = False
                        try:
                            raw = decode_chunk(x)
                        except torch.cuda.OutOfMemoryError as error:
                            if not is_cuda_allocation_oom(error) or transfer.pending is None:
                                raise
                            # The preceding image already completed decoding.
                            # Drain its output and retry only this chunk, not
                            # every image via tiled VAE or a new denoiser run.
                            retry = True
                        if retry:
                            transfer.enabled = False
                            previous = transfer.take()
                            if previous is not None:
                                store(*previous)
                            del previous
                            release_retry_memory(self.device)
                            raw = decode_chunk(x)
                        previous = transfer.take()
                        if previous is not None:
                            store(*previous)
                        if not transfer.submit(x, raw):
                            store(x, raw.to(device=output_device, dtype=torch.float32))
                        del raw, previous
                    previous = transfer.take()
                    if previous is not None:
                        store(*previous)
                    del previous
            else:
                for x in range(0, samples_in.shape[0], batch_number):
                    samples = samples_in[x : x + batch_number].to(device=self.device, dtype=self.vae_dtype)
                    out = self.process_output(self._decode_model(samples).to(device=output_device, dtype=torch.float32))
                    out = finish(out)
                    if pixel_samples is None:
                        if out.shape[0] == samples_in.shape[0]:
                            pixel_samples = out
                            break
                        pixel_samples = torch.empty((samples_in.shape[0],) + tuple(out.shape[1:]), device=output_device, dtype=out.dtype)
                    pixel_samples[x : x + out.shape[0]] = out
                    completed = x + out.shape[0]
                    del out, samples
        except Exception as e:
            if not is_device_allocation_oom(e, self.device):
                raise e
            resume = resume and placement_ready and is_cuda_allocation_oom(e)
            memory_management.logger.warning("Encountered Out of Memory during VAE decoding; Retrying with Tiled VAE Decoding...")
            _tile = True

        if _tile:
            samples = None
            out = None
            # A failed optional copy may leave the current decode output in
            # this frame even after the transfer context drains its owners.
            raw = previous = None
            resume = resume and chunk_recovery_eligible(self, samples_in, output_device)
            keep = resume and can_resume(pixel_samples, completed, samples_in.shape[0])
            if not keep:
                pixel_samples, completed = None, 0
            release_retry_memory(self.device)
            if resume and min(batch_number, samples_in.shape[0] - completed) > 1:
                from backend.vae.vae_batch_retry import retry_native_batches

                def retry_chunk(chunk):
                    value = chunk.to(device=self.device, dtype=self.vae_dtype)
                    return finish(self.process_output(self._decode_model(value).to(device=output_device, dtype=torch.float32)))

                pixel_samples, completed, batch_number = retry_native_batches(
                    pixel_samples, completed, samples_in, batch_number, retry_chunk,
                    lambda: release_retry_memory(self.device))
                if completed == samples_in.shape[0]:
                    return pixel_samples.movedim(1, -1)
                keep = can_resume(pixel_samples, completed, samples_in.shape[0])
            if keep:
                memory_management.logger.info("VAE: retaining %d completed images; tiling remaining decode chunks", completed)
                def recover(chunk):
                    return finish(self.decode_tiled(chunk, output_device=output_device,
                                  _adaptive = self._adaptive_tile_retry())).movedim(-1, 1)
                try:
                    recovered = finish_remaining(pixel_samples, completed, samples_in, recover, batch_number)
                except torch.cuda.OutOfMemoryError as error:
                    if not is_cuda_allocation_oom(error):
                        raise
                    recovered = None
                if recovered is not None:
                    return recovered.movedim(1, -1)
                pixel_samples = None
                release_retry_memory(self.device)
            pixel_samples = None
            if self._adaptive_tile_retry():
                return finish(self.decode_tiled(samples_in, output_device=output_device, _adaptive=True))
            return finish(self.decode_tiled(samples_in, output_device=output_device))

        pixel_samples = pixel_samples.movedim(1, -1)
        return pixel_samples

    @vae_residency_request
    def decode_tiled(self, samples: torch.Tensor, tile_x: int = 64, tile_y: int = 64, overlap: int = 16, output_device=None, *, _adaptive=False):
        output_device = self.output_device if output_device is None else output_device
        estimate = self._tile_estimate(samples, output_device, encode=False,
                                       tile_t=max(2, samples.shape[2]) if self.temporal and samples.ndim == 5 else None)
        available = lambda: int(memory_management.get_free_memory(self.device) * 0.85)
        def prepare(x, y, o):
            memory_used = estimate(x, y) if estimate is not None else self.memory_used_decode(samples.shape, self.vae_dtype)
            self._load_for_decode(samples, memory_used)
            return fit_tiles(x, y, o, estimate, available()) if _adaptive and estimate is not None else (x, y, o)

        def run(x, y, o):
            if not self.temporal:
                return self.decode_tiled_(samples, tile_x=x, tile_y=y, overlap=o, output_device=output_device)
            return self.decode_tiled_3d(samples, tile_x=x, tile_y=y, overlap=(1, o, o), output_device=output_device)

        output = retry_tiles(run, tile_x, tile_y, overlap, estimate if _adaptive else None,
                             available, lambda error: is_device_allocation_oom(error, self.device),
                             lambda: release_retry_memory(self.device), prepare=prepare)
        return output.movedim(1, -1)

    @vae_residency_request
    def encode(self, pixel_samples: torch.Tensor, output_device=None):
        output_device = self.output_device if output_device is None else output_device
        if memory_management.VAE_ALWAYS_TILED:
            return self.encode_tiled(pixel_samples, output_device=output_device, _adaptive=self._adaptive_tile_retry())

        _samples = pixel_samples.movedim(-1, 1)
        if self.temporal and _samples.ndim < 5:
            _samples = _samples.movedim(1, 0).unsqueeze(0)
        from backend.vae.vae_chunk_recovery import eligible as chunk_recovery_eligible, can_resume, finish_remaining
        resume = (not self.temporal or pixel_samples.ndim == 5) and chunk_recovery_eligible(self, _samples, output_device, encode=True)
        completed = 0
        batch_number = 1
        samples = None
        placement_ready = False

        try:
            memory_used = self.memory_used_encode(_samples.shape, self.vae_dtype)
            self._load_for_phase(_samples, memory_used, encode=True)
            placement_ready = True
            free_memory = memory_management.get_free_memory(self.device)
            batch_number = int(free_memory / max(1, memory_used))
            batch_number = max(1, batch_number)
            samples = None
            for x in range(0, _samples.shape[0], batch_number):
                pixels_in = self.process_input(_samples[x : x + batch_number]).to(self.vae_dtype).to(self.device)
                out = self._encode_model(pixels_in).to(device=output_device, dtype=torch.float32)
                if samples is None:
                    if out.shape[0] == _samples.shape[0]:
                        samples = out
                        break
                    samples = torch.empty((_samples.shape[0],) + tuple(out.shape[1:]), device=output_device, dtype=out.dtype)
                samples[x : x + out.shape[0]] = out
                completed = x + out.shape[0]
                del out, pixels_in
            _tile = False
        except Exception as e:
            if not is_device_allocation_oom(e, self.device):
                raise e
            resume = resume and placement_ready and is_cuda_allocation_oom(e)
            memory_management.logger.warning("Encountered Out of Memory during VAE Encoding; Retrying with Tiled VAE Encoding...")
            _tile = True

        if _tile:
            pixels_in = None
            out = None
            resume = resume and chunk_recovery_eligible(self, _samples, output_device, encode=True)
            keep = resume and can_resume(samples, completed, pixel_samples.shape[0])
            if not keep:
                samples, completed = None, 0
            release_retry_memory(self.device)
            if resume and min(batch_number, _samples.shape[0] - completed) > 1:
                from backend.vae.vae_batch_retry import retry_native_batches

                def retry_chunk(chunk):
                    value = self.process_input(chunk).to(self.vae_dtype).to(self.device)
                    return self._encode_model(value).to(device=output_device, dtype=torch.float32)

                samples, completed, batch_number = retry_native_batches(
                    samples, completed, _samples, batch_number, retry_chunk,
                    lambda: release_retry_memory(self.device))
                if completed == _samples.shape[0]:
                    return samples
                keep = can_resume(samples, completed, _samples.shape[0])
            if keep:
                memory_management.logger.info("VAE: retaining %d completed images; tiling remaining encode chunks", completed)
                try:
                    recovered = finish_remaining(samples, completed, pixel_samples,
                        lambda chunk: self.encode_tiled(chunk, output_device=output_device,
                                                        _adaptive = self._adaptive_tile_retry()), batch_number)
                except torch.cuda.OutOfMemoryError as error:
                    if not is_cuda_allocation_oom(error):
                        raise
                    recovered = None
                if recovered is not None:
                    return recovered
                samples = None
                release_retry_memory(self.device)
            samples = None
            if self._adaptive_tile_retry():
                return self.encode_tiled(pixel_samples, output_device=output_device, _adaptive=True)
            return self.encode_tiled(pixel_samples, output_device=output_device)

        return samples

    @vae_residency_request
    def encode_tiled(self, pixel_samples: torch.Tensor, tile_x: int = 512, tile_y: int = 512, overlap: int = 64, output_device=None, *, _adaptive=False):
        output_device = self.output_device if output_device is None else output_device
        pixel_samples = pixel_samples.movedim(-1, 1)
        tile_t = None
        if self.temporal:
            if pixel_samples.ndim < 5:
                pixel_samples = pixel_samples.movedim(1, 0).unsqueeze(0)
            maximum = self.upscale_ratio[0](self.downscale_ratio[0](pixel_samples.shape[2]))
            pixel_samples = pixel_samples[:, :, :maximum]
            tile_t = max(2, pixel_samples.shape[2])

        estimate = self._tile_estimate(pixel_samples, output_device, encode=True, tile_t=tile_t)
        available = lambda: int(memory_management.get_free_memory(self.device) * 0.85)
        alignment = (max(1, int(self.downscale_ratio[-1] if self.temporal else self.downscale_ratio))
                     if _adaptive and estimate is not None else 1)
        def prepare(x, y, o):
            memory_used = estimate(x, y) if estimate is not None else self.memory_used_encode(pixel_samples.shape, self.vae_dtype)
            self._load_for_phase(pixel_samples, memory_used, encode=True)
            return (fit_tiles(x, y, o, estimate, available(), alignment=alignment, minimum=64)
                    if _adaptive and estimate is not None else (x, y, o))

        def run(x, y, o):
            if not self.temporal:
                return self.encode_tiled_(pixel_samples, tile_x=x, tile_y=y, overlap=o, output_device=output_device)
            return self.encode_tiled_3d(pixel_samples, tile_t=tile_t, tile_x=x, tile_y=y, overlap=(1, o, o), output_device=output_device)

        return retry_tiles(run, tile_x, tile_y, overlap, estimate if _adaptive else None,
                           available, lambda error: is_device_allocation_oom(error, self.device),
                           lambda: release_retry_memory(self.device),
                           alignment = alignment, minimum=64, prepare=prepare)

    @staticmethod
    def process_input(image: torch.Tensor):
        return image * 2.0 - 1.0

    @staticmethod
    def process_output(image: torch.Tensor):
        return image.add_(1.0).div_(2.0).clamp_(0.0, 1.0)


# Do not replay a replaced decode method after a speculative transfer OOM.
_NATIVE_VAE_DECODE_MODEL = VAE._decode_model
_NATIVE_VAE_PHASE_METHODS = tuple((name, getattr(VAE, name)) for name in
    ("encode", "decode", "_load_for_phase", "_load_for_decode", "_encode_model", "_decode_model"))
_NATIVE_VAE_TILED_METHODS = tuple((name, getattr(VAE, name)) for name in
    ("decode_tiled", "decode_tiled_", "encode_tiled", "encode_tiled_"))
_NATIVE_VAE_VIDEO_TILED_METHODS = tuple((name, getattr(VAE, name)) for name in
    ("decode_tiled_3d", "encode_tiled_3d"))
_NATIVE_VAE_PROCESS_INPUT = VAE.process_input
_NATIVE_VAE_PROCESS_OUTPUT = VAE.process_output
