from abc import abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backend.patcher.clip import CLIP
    from backend.patcher.unet import UnetPatcher
    from backend.patcher.vae import VAE
    from modules_forge.packages.huggingface_guess.model_list import BASE

import torch
from safetensors.torch import save_file

from backend import memory_management, utils
from backend.args import dynamic_args
from backend.misc.image_resize import resize_reference
from backend.modules.k_prediction import PredictionDiscreteFlow, PredictionFlux


class ForgeObjects:
    def __init__(self, unet, clip, vae, clipvision):
        self.unet: "UnetPatcher" = unet
        self.clip: "CLIP" = clip
        self.vae: "VAE" = vae
        self.clipvision = clipvision

    def shallow_copy(self):
        return ForgeObjects(self.unet, self.clip, self.vae, self.clipvision)


class ForgeDiffusionEngine:
    matched_guesses = []

    def __init__(self, estimated_config: "BASE", huggingface_components: dict[str, "torch.nn.Module"]):
        huggingface_components["vae"].latent_format = estimated_config.latent_format

        self.model_config: "BASE" = estimated_config
        self.is_inpaint: bool = estimated_config.inpaint_model()

        self.forge_objects: "ForgeObjects" = None
        self.forge_objects_original: "ForgeObjects" = None
        self.forge_objects_after_applying_lora: "ForgeObjects" = None

        self.current_lora_hash = str([])

        self.tiling_enabled = False
        self.use_distilled_cfg_scale = False
        self.use_shift = False
        self.is_sd1 = False
        self.is_sdxl = False
        self.is_wan = False  # affects the usage of WanVAE (B, C, T, H, W)

        self.ini_latent: "torch.Tensor" = None  # image from img2img input
        self.ref_latents: list["torch.Tensor"] = []  # images from ImageStitch

    def _get_predictor(self) -> PredictionDiscreteFlow | PredictionFlux:
        if self.model_config.model_type.name == "FLOW":
            return PredictionDiscreteFlow(self.model_config)
        else:
            return PredictionFlux(self.model_config)

    def clear_raw_conditioning_cache(self):
        from backend.text_processing.token_cache import clear_raw_token_cache
        clear_raw_token_cache()

    def set_clip_skip(self, clip_skip):
        pass

    def get_first_stage_encoding(self, x):
        return x

    @abstractmethod
    def get_learned_conditioning(self, prompt: list[str]):
        raise NotImplementedError

    @abstractmethod
    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        raise NotImplementedError

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor, *, multiple: int = -1):
        if multiple < 1:
            return self._encode_first_stage(x)

        reference = resize_reference(x[:1], multiple)
        if dynamic_args.is_referencing:
            self.store_reference(self._encode_first_stage(reference).cpu())
            return

        samples = self._encode_first_stage(x)
        latent = samples[:1].clone() if reference.shape[-2:] == x.shape[-2:] else self._encode_first_stage(reference)
        self.store_reference(latent.cpu())
        return samples

    def _encode_first_stage(self, x: torch.Tensor):
        if self.is_wan:  # otherwise image batch turns into video...
            samples: list[torch.Tensor] = []
            for i in range(x.size(0)):
                start_image = x[i : i + 1].movedim(1, -1).mul(0.5).add(0.5)
                sample = self.forge_objects.vae.encode(start_image, output_device=x.device)
                sample = self.forge_objects.vae.first_stage_model.process_in(sample)
                samples.append(sample)
            return torch.cat(samples, dim=0).to(x)
        else:
            start_image = x.movedim(1, -1).mul(0.5).add(0.5)
            sample = self.forge_objects.vae.encode(start_image, output_device=x.device)
            sample = self.forge_objects.vae.first_stage_model.process_in(sample)
            return sample.to(x)

    @torch.inference_mode()
    def decode_first_stage_pixels(self, x: torch.Tensor, output_device=None):
        """Native float32 VAE output in [0, 1], with the public image layout."""
        output_device = x.device if output_device is None else output_device
        sample = self.forge_objects.vae.first_stage_model.process_out(x)
        sample = self.forge_objects.vae.decode(sample, output_device=output_device)
        if sample.ndim == 5:
            sample = sample.movedim(-1, (2 if self.is_wan else 1))
        elif sample.ndim == 4:
            sample = sample.movedim(-1, 1)
        else:
            raise RuntimeError(f"Decoded image has unsupported shape {tuple(sample.shape)}")
        return sample

    @torch.inference_mode()
    def decode_first_stage(self, x: torch.Tensor, output_device=None):
        output_device = x.device if output_device is None else output_device
        from backend.single_gpu_fastpaths import single_gpu_flag
        if (single_gpu_flag("memory_safeguards") and type(x) is torch.Tensor
                and x.ndim == 4 and x.dtype in (torch.float16, torch.bfloat16)
                and getattr(output_device, "type", None) == "cpu"):
            from backend.patcher.vae import VAE
            from backend.vae.image_postprocessing import can_decode_direct_pixels
            if can_decode_direct_pixels(self, x, ForgeDiffusionEngine, VAE):
                vae = self.forge_objects.vae
                # Preserve the native signed-output rounding, but assemble
                # each completed decode chunk in its final host dtype.
                latent = vae.first_stage_model.process_out(x)
                sample = vae.decode(latent, output_device=output_device, legacy_dtype=x.dtype)
                if sample.ndim != 4:
                    raise RuntimeError(f"Decoded image has unsupported shape {tuple(sample.shape)}")
                return sample.movedim(-1, 1)
        sample = ForgeDiffusionEngine.decode_first_stage_pixels(self, x, output_device=output_device)
        sample = sample.mul_(2.0).sub_(1.0)
        return sample.to(device=output_device, dtype=x.dtype)

    def is_webui_legacy_model(self):
        return self.is_sd1 or self.is_sdxl

    @property
    def first_stage_model(self):
        try:
            return self.forge_objects.vae.first_stage_model
        except Exception:
            return None

    @property
    def cond_stage_model(self):
        try:
            return self.forge_objects.clip.cond_stage_model
        except Exception:
            return None

    def clear_references(self):
        # called by ImageStitch
        self.ref_latents.clear()
        memory_management.soft_empty_cache(force=True)

    def store_reference(self, reference: torch.Tensor):
        if dynamic_args.is_referencing:
            self.ref_latents.append(reference)
        else:
            self.ini_latent = reference

    def set_shift(self, shift: float) -> float:
        if not self.use_shift:
            return None

        self.forge_objects.unet.model.predictor.set_parameters(shift=shift)
        memory_management.logger.debug(f"Shift: {shift}")
        return shift

    def save_unet(self, filename: str) -> str:
        sd = utils.get_state_dict_after_quant(self.forge_objects.unet.model.diffusion_model)
        save_file(sd, filename)
        return filename

    def save_checkpoint(self, filename: str) -> str:
        sd = {}

        sd.update(self.model_config.process_unet_state_dict_for_saving(utils.get_state_dict_after_quant(self.forge_objects.unet.model.diffusion_model)))
        sd.update(self.model_config.process_clip_state_dict_for_saving(utils.get_state_dict_after_quant(self.forge_objects.clip.cond_stage_model)))
        sd.update(self.model_config.process_vae_state_dict_for_saving(utils.get_state_dict_after_quant(self.forge_objects.vae.first_stage_model)))

        save_file(sd, filename)
        return filename
