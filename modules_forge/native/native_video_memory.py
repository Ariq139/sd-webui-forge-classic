"""Live LTX policy, separate from Forge ModelPatcher ownership."""
import json
from pathlib import Path

from backend.memory.pressure.video_budget import (
    latent_extent, offload_plan, pixel_bytes, video_retry,
)


def _component_config(path):
    with open(path / "config.json", encoding="utf-8") as file:
        return json.load(file)


def checkpoint_estimates(model_path, element):
    """Read local metadata only. Unknown formats select conservative offload.

    File sizes are conservative for alternate variants/shards; they are not
    treated as exact allocator telemetry. Never download or load model tensors.
    """
    root = Path(model_path)
    largest, quantized = 0, False
    transformer = {}
    for name in ("transformer", "text_encoder", "vae", "audio_vae", "vocoder", "connectors"):
        directory = root / name
        if not directory.is_dir():
            continue
        try:
            config = _component_config(directory)
        except (OSError, ValueError):
            config = {}
        if name == "transformer":
            transformer = config
        quantized |= bool(config.get("quantization_config"))
        size = 0
        try:
            for artifact in directory.glob("*.safetensors"):
                size += artifact.stat().st_size
            if not size:
                for artifact in directory.glob("*.bin"):
                    size += artifact.stat().st_size
        except OSError:
            size = 0
        # A file may store FP8 or other narrow weights but be loaded dense.
        largest = max(largest, size * max(1, element))
    if not transformer or not largest:
        largest = 0
    return largest, quantized, transformer


def ltx_workspace(width, height, frames, element, config):
    temporal = latent_extent(frames, 8)
    tokens = ((width + 31)//32) * ((height + 31)//32) * temporal
    heads = int(config.get("num_attention_heads") or 0)
    head_dim = int(config.get("attention_head_dim") or 0)
    hidden = int(config.get("hidden_size") or heads * head_dim or 0)
    # Conservative floor including denoiser activations and float output.
    return max(pixel_bytes(width, height, frames) * 3,
               tokens * hidden * element * 16)


def choose_offload(model_path, requested, device, dtype, width, height, frames, quantization, two_stage):
    if device.type != "cuda":
        return ("model" if two_stage else "none"), 0
    from backend import memory_management as mm
    from backend.memory.pressure.physical_vram import sample_cuda_memory
    import torch
    pressure = mm.host_pressure_level(force=True)
    if requested != "automatic" and not video_retry.get():
        return requested, pressure
    element = torch.empty((), dtype=dtype, device="cpu").element_size()
    largest, prequantized, config = checkpoint_estimates(model_path, element)
    workspace = ltx_workspace(width, height, frames, element, config)
    try:
        memory = sample_cuda_memory(device)
        available, total = memory.available, memory.total
    except (RuntimeError, AttributeError, KeyError) as error:
        from backend.memory.recovery.memory_errors import fatal_cuda_error
        if fatal_cuda_error(error):
            raise
        available, total = 0, 0
    selected = offload_plan(requested, available=available, total=total,
        largest_component=largest, workspace=workspace, host_pressure=pressure,
        retry=video_retry.get(), quantized=prequantized or quantization != "Checkpoint",
        two_stage=two_stage)
    return selected, pressure


def refinement_workspace(video):
    # The 2x spatial upsampler produces four times the latent elements.
    # Charge both input and output plus an intermediate of output size.
    return video.numel() * video.element_size() * 9
