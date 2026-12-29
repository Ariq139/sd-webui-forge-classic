import os
from functools import lru_cache
from threading import Lock

import torch
from torch import nn

from modules import devices, paths, shared

sd_vae_approx_models = {}


class VAEApprox(nn.Module):
    def __init__(self, latent_channels=4):
        super(VAEApprox, self).__init__()
        self.conv1 = nn.Conv2d(latent_channels, 8, (7, 7))
        self.conv2 = nn.Conv2d(8, 16, (5, 5))
        self.conv3 = nn.Conv2d(16, 32, (3, 3))
        self.conv4 = nn.Conv2d(32, 64, (3, 3))
        self.conv5 = nn.Conv2d(64, 32, (3, 3))
        self.conv6 = nn.Conv2d(32, 16, (3, 3))
        self.conv7 = nn.Conv2d(16, 8, (3, 3))
        self.conv8 = nn.Conv2d(8, 3, (3, 3))

    def forward(self, x):
        extra = 11
        x = nn.functional.interpolate(x, (x.shape[2] * 2, x.shape[3] * 2))
        x = nn.functional.pad(x, (extra, extra, extra, extra))

        for layer in [self.conv1, self.conv2, self.conv3, self.conv4, self.conv5, self.conv6, self.conv7, self.conv8]:
            x = layer(x)
            x = nn.functional.leaky_relu(x, 0.1)

        return x


def download_model(model_path, model_url):
    if not os.path.exists(model_path):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)

        print(f"Downloading VAEApprox model to: {model_path}")
        torch.hub.download_url_to_file(model_url, model_path)


def model():
    if not shared.sd_model.is_webui_legacy_model():
        return None

    if shared.sd_model.is_sdxl:
        model_name = "vaeapprox-sdxl.pt"
    else:
        model_name = "model.pt"

    loaded_model = sd_vae_approx_models.get(model_name)

    if loaded_model is None:
        model_path = os.path.join(paths.models_path, "VAE-approx", model_name)
        if not os.path.exists(model_path):
            model_path = os.path.join(paths.script_path, "models", "VAE-approx", model_name)

        if not os.path.exists(model_path):
            model_path = os.path.join(paths.models_path, "VAE-approx", model_name)
            download_model(model_path, "https://github.com/AUTOMATIC1111/stable-diffusion-webui/releases/download/v1.0.0-pre/" + model_name)

        loaded_model = VAEApprox(latent_channels=shared.sd_model.forge_objects.vae.latent_channels)
        loaded_model.load_state_dict(torch.load(model_path, map_location="cpu" if devices.device.type != "cuda" else None))
        loaded_model.eval()
        loaded_model.to(devices.device, devices.dtype)
        sd_vae_approx_models[model_name] = loaded_model

    return loaded_model


@lru_cache(maxsize=1, typed=False)
def latent_format(latent_format):
    factors = torch.tensor(latent_format.latent_rgb_factors, device="cpu").transpose(0, 1)

    if getattr(latent_format, "latent_rgb_factors_bias", None) is None:
        bias = None
    else:
        bias = torch.tensor(latent_format.latent_rgb_factors_bias, device="cpu")

    if getattr(latent_format, "latent_rgb_factors_reshape", None) is None:
        reshape = None
    else:
        reshape = latent_format.latent_rgb_factors_reshape

    return factors, bias, reshape


def cheap_approximation(sample: torch.Tensor):
    factors, bias, reshape = latent_format(shared.sd_model.model_config.latent_format)

    if reshape is not None:
        sample = reshape(sample)

    if sample.ndim == 5:
        samples = torch.unbind(sample[0], dim=1)
        images = []
        for sample in samples:
            latent_image = torch.nn.functional.linear(sample.movedim(0, -1), factors.to(sample), bias=bias.to(sample) if bias is not None else None)
            images.append(latent_image.permute(2, 0, 1))
        z = torch.stack(images).unsqueeze(0).squeeze(1)

    else:
        sample = sample[0]
        latent_image = torch.nn.functional.linear(sample.movedim(0, -1), factors.to(sample), bias=bias.to(sample) if bias is not None else None)
        z = latent_image.permute(2, 0, 1).unsqueeze(0)

    return z


_NATIVE_CHEAP_APPROXIMATION = cheap_approximation
_NATIVE_LATENT_FORMAT = latent_format


def try_cheap_approximation_batch(samples):
    """Only the native linear RGB transform, without model-specific reshapes."""
    if (type(samples) is not torch.Tensor or samples.ndim != 4 or not samples.is_cuda
            or not 1 < samples.shape[0] <= 8 or torch.is_grad_enabled()
            or torch.cuda.is_current_stream_capturing()):
        return None
    factors, bias, reshape = latent_format(shared.sd_model.model_config.latent_format)
    if reshape is not None or factors.shape != (3, samples.shape[1]):
        return None
    return torch.nn.functional.linear(samples.movedim(1, -1), factors.to(samples),
                                      bias = None if bias is None else bias.to(samples))


# A single process-wide slot prevents an interrupted/restarted job from
# accumulating background preview work. The worker owns CPU tensors only.
_preview_lock = Lock()
_preview_executor = None
_preview_work = None


@torch.inference_mode()
def _rgb_preview_cpu(samples, factors, bias):
    from PIL import Image

    rgb = torch.nn.functional.linear(samples.float().movedim(1, -1), factors, bias)
    rgb = rgb.mul_(0.5).add_(0.5).mul_(255).round_().clamp_(0, 255).to(torch.uint8)
    return [Image.fromarray(row) for row in rgb.numpy()]


def submit_rgb_preview(samples, grid):
    """Return (admitted, future). An occupied slot drops the intermediate frame."""
    global _preview_executor, _preview_work
    if (shared.opts.show_progress_type != "RGB" or type(samples) is not torch.Tensor
            or samples.ndim != 4 or not samples.is_cuda or not samples.numel()
            or samples.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()
            or cheap_approximation is not _NATIVE_CHEAP_APPROXIMATION
            or latent_format is not _NATIVE_LATENT_FORMAT):
        return False, None

    from backend import stream
    if stream.current_stream is not None and torch.cuda.current_stream(samples.device) != stream.current_stream:
        return False, None

    from modules import sd_samplers, sd_samplers_common as common, script_callbacks
    if (sd_samplers.sample_to_image is not common._NATIVE_SAMPLE_TO_IMAGE
            or sd_samplers.samples_to_image_grid is not common._NATIVE_SAMPLES_TO_IMAGE_GRID
            or common.single_sample_to_image is not common._NATIVE_SINGLE_SAMPLE_TO_IMAGE
            or common.samples_to_images_tensor is not common._NATIVE_SAMPLES_TO_IMAGES_TENSOR
            or grid and script_callbacks.callback_map.get("callbacks_image_grid")):
        return False, None
    source = samples if grid else samples[:1]
    if source.shape[0] > 4 or source.numel() * 4 > 4 * 1024**2:
        return False, None
    factors, bias, reshape = latent_format(shared.sd_model.model_config.latent_format)
    if reshape is not None or factors.shape != (3, source.shape[1]):
        return False, None

    with _preview_lock:
        if _preview_work is not None and not _preview_work.done():
            return True, None
        from concurrent.futures import ThreadPoolExecutor

        # Copy on the producer thread before sampling can modify its latent.
        # The worker neither uses CUDA nor reads the current model/options.
        snapshot = source.detach().to("cpu", copy=True, non_blocking=False).contiguous()
        matrix = factors.to(dtype=torch.float32, device="cpu", copy=True)
        offset = bias.to(dtype=torch.float32, device="cpu", copy=True) if bias is not None else None
        if _preview_executor is None:
            _preview_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="forge-preview")
        _preview_work = _preview_executor.submit(_rgb_preview_cpu, snapshot, matrix, offset)
        return True, _preview_work
