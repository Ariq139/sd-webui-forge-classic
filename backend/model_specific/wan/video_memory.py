"""Wan endpoint and causal VAE memory paths.

These routines preserve the native first-frame / two-frame causal sequence.
They never split independent temporal tiles, discard feature history, or
approximate the encoded neutral frames.
"""
from contextlib import closing
from itertools import chain
import torch

from backend.vae.placement.vae_phase_placement import vae_residency_request


class EndpointClip:
    def __init__(self, length, height, width, first=None, last=None):
        self.length, self.height, self.width = length, height, width
        self.first, self.last = first, last
        if length < 1 or min(height, width) <= 0 or first is None and last is None:
            raise ValueError("Invalid endpoint clip")
        for value in (first, last):
            if value is not None and (value.ndim != 4 or tuple(value.shape[1:]) != (height, width, 3)
                                      or not 0 < len(value) <= length):
                raise ValueError("Invalid Wan endpoint shape")

    def read(self, start, end):
        if not 0 <= start < end <= self.length:
            raise ValueError("Invalid endpoint range")
        result = torch.full((end-start, self.height, self.width, 3), .5, dtype=torch.float32, device="cpu")
        for source, offset in ((self.first, 0), (self.last, self.length - len(self.last) if self.last is not None else 0)):
            if source is None:
                continue
            left, right = max(start, offset), min(end, offset + len(source))
            if left < right:
                result[left-start:right-start].copy_(source[left-offset:right-offset])
        return result

    def mask(self, temporal):
        # The legacy mask indexes the padded temporal lattice, including its
        # three prepended causal frames, not the raw pixel clip length.
        value = torch.zeros((temporal*4,), dtype=torch.float32)
        if self.first is not None:
            value[:len(self.first)+3] = 1
        if self.last is not None:
            value[-len(self.last):] = 1
        return value.reshape(1, temporal, 4, 1, 1).transpose(1, 2)


def native_video_vae(vae, geometry):
    from backend import memory_management as mm
    from backend.vae.placement.vae_phase_placement import native_vae_kind
    from backend.nn.wan_vae import WanVAE, _NATIVE_WAN_ENCODE, _NATIVE_WAN_DECODE
    from backend.sampling.invariant_cache import native_bound_method
    from backend.performance.performance_profile import execution_component_scope
    if mm.VAE_ALWAYS_TILED or vae.device.type != "cuda":
        return False
    with execution_component_scope(vae.device, "vae"):
        return (native_vae_kind(vae, geometry, "experimental_memory_optimizations") == "wan"
                and type(vae.first_stage_model) is WanVAE
                and native_bound_method(vae.first_stage_model.encode, _NATIVE_WAN_ENCODE)
                and native_bound_method(vae.first_stage_model.decode, _NATIVE_WAN_DECODE))


@vae_residency_request
def encode_endpoint_clip(vae, clip):
    """Return None when the exact streaming contract is unavailable.

    Reuse normal model placement and VAE stage capture. If a CUDA allocation
    fails, unwind the causal history and let the ordinary tiled path own retry.
    """
    from backend import memory_management as mm
    from backend.nn.wan_vae import count_cache_layers
    from backend.nn._wan_cache import feature_history
    from backend.vae.placement.vae_phase_placement import vae_stage_capture
    from backend.performance.performance_profile import execution_component_scope
    from backend.memory.recovery.memory_errors import is_device_allocation_oom
    from backend.memory.recovery.cuda_oom_recovery import release_retry_memory
    from backend.memory.pressure.video_budget import latent_extent, require_host_room

    # A zero-stride geometry descriptor is sufficient for placement/guards.
    geometry = torch.empty((1,), dtype=torch.float32, device="cpu").expand(1, 3, clip.length, clip.height, clip.width)
    if not native_video_vae(vae, geometry):
        return None
    if clip.length < 5 or (clip.length - 1) % 4:
        return None
    require_host_room(clip.height*clip.width*3*4*3, "Wan endpoint window")
    model = vae.first_stage_model

    def run():
        with execution_component_scope(vae.device, "vae"):
            memory = vae.memory_used_encode((1, 3, min(clip.length, 4), clip.height, clip.width), vae.vae_dtype)
            vae._load_for_phase(geometry, memory, encode=True)
            history = feature_history(model.encoder, count_cache_layers(model.encoder), vae.device)
            parts = []
            with vae_stage_capture(vae, geometry, encode=True, streaming=True):
                for start in chain((0,), range(1, clip.length, 2)):
                    end = min(clip.length, start + (1 if start == 0 else 2))
                    raw = clip.read(start, end).movedim(-1, 0).unsqueeze(0)
                    value = vae.process_input(raw).to(dtype=vae.vae_dtype, device=vae.device)
                    del raw
                    if model.encoder.conv1.in_channels == 4:
                        value = torch.cat((value, torch.ones_like(value[:, :1])), dim=1)
                    # The original encoder omits final=True on its first call.
                    if start == 0:
                        out = model.encoder(value, feat_cache=history, feat_idx=[0])
                    else:
                        out = model.encoder(value, feat_cache=history, feat_idx=[0], final=end == clip.length)
                    if out is not None:
                        parts.append(out)
                    del out, value
                del history
                encoded = torch.cat(parts, dim=2) if len(parts) > 1 else parts[0]
                parts.clear()
                result, _ = model.conv1(encoded).chunk(2, dim=1)
                if result.shape[2] != latent_extent(clip.length, 4):
                    raise RuntimeError("Wan streaming encoder returned invalid temporal geometry")
                return result.to(device=vae.output_device, dtype=torch.float32)
    try:
        return run()
    except Exception as error:
        if not is_device_allocation_oom(error, vae.device):
            raise
        from traceback import clear_frames
        clear_frames(error.__traceback__)
    release_retry_memory(vae.device)
    mm.logger.info("Wan endpoint streaming declined after allocation pressure; using normal VAE recovery")
    return None


def decoded_chunks(model, z):
    """The native Wan decoder's causal order, with immediate chunk retirement."""
    from backend.nn.wan_vae import count_cache_layers
    from backend.nn._wan_cache import feature_history
    iterations = 1 + z.shape[2] // 2
    history = feature_history(model.decoder, count_cache_layers(model.decoder), z.device) if iterations > 1 else None
    x = model.conv2(z)
    for i in range(iterations):
        start = 0 if i == 0 else 1 + 2*(i-1)
        end = 1 if i == 0 else start + 2
        # The existing Wan decoder returns a list of consecutive RGB chunks.
        chunks = model.decoder(x[:, :, start:end], feat_cache=history, feat_idx=[0])
        while chunks:
            chunk = chunks.pop(0)
            yield chunk
            del chunk


@vae_residency_request
def consume_decoded_video(vae, samples, consume):
    """Run a synchronous consumer inside the ordinary VAE placement scope.

    The consumer must not retain device tensors. Exceptions unwind the
    iterator and all causal cache state before the caller's tiled fallback.
    """
    from backend.performance.performance_profile import execution_component_scope
    from backend.vae.placement.vae_phase_placement import vae_stage_capture
    from backend.memory.pressure.video_budget import vae_stream_workspace
    if samples.ndim != 5 or samples.shape[0] != 1 or samples.shape[2] <= 1 or not native_video_vae(vae, samples):
        return None
    with execution_component_scope(vae.device, "vae"):
        memory = vae_stream_workspace(samples.shape, vae.memory_used_decode, vae.vae_dtype,
                                      channels=vae.output_channels)
        vae._load_for_decode(samples, memory)
        value = samples.to(device=vae.device, dtype=vae.vae_dtype)
        with vae_stage_capture(vae, samples, encode=False, streaming=True):
            with closing(decoded_chunks(vae.first_stage_model, value)) as chunks:
                return consume(chunks)


def decoded_chunk_to_host(chunk):
    """Transfer already-computed half precision before FP32 normalization."""
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.vae.tiling.vae_tile_transfer import float_tile
    if single_gpu_flag("vae_host_tile_transfer"):
        return float_tile(chunk, "cpu", enabled=True).to(device="cpu")
    return chunk.to(device="cpu", dtype=torch.float32)


def decode_to_host(vae, samples):
    """One output allocation on the host, not an entire clip on CUDA."""
    from backend.memory.pressure.video_budget import require_host_room, pixel_bytes
    shape = (1, vae.output_channels, 4*samples.shape[2]-3, samples.shape[3]*8, samples.shape[4]*8)
    def collect(chunks):
        require_host_room(pixel_bytes(shape[4], shape[3], shape[2], shape[1], 4), "decoded Wan clip")
        output = torch.empty(shape, dtype=torch.float32, device="cpu")
        offset = 0
        for chunk in chunks:
            raw = decoded_chunk_to_host(chunk)
            stop = offset + raw.shape[2]
            if stop > shape[2] or raw.shape[:2] != shape[:2] or raw.shape[3:] != shape[3:]:
                raise RuntimeError("Wan streaming decoder returned invalid geometry")
            output[:, :, offset:stop].copy_(vae.process_output(raw))
            offset = stop
            del raw
        if offset != shape[2]:
            raise RuntimeError("Wan streaming decoder returned incomplete video")
        return output
    return consume_decoded_video(vae, samples, collect)
