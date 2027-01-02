import torch
from huggingface_guess import model_list

from backend import memory_management
from backend.memory.recovery.cuda_oom_recovery import native_text_oom_retry
from backend.args import dynamic_args
from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
from backend.misc.image_resize import adaptive_resize, resize_reference
from backend.patcher.clip import CLIP
from backend.patcher.unet import UnetPatcher
from backend.patcher.vae import VAE
from backend.text_processing.wan_engine import UMT5XXLEngine, _NATIVE_UMT5_CALL
from backend.utils import resize_to_batch_size

# get_learned_conditioning is not called in the Refiner pass;
# so we store the desired shift value for the low_noise model
refiner_shift: float = None


class Wan(ForgeDiffusionEngine):
    sampling_latent_dim = 3
    video_temporal_stride = 4
    video_architecture = "wan"
    pixel_space_sampling = False
    legacy_model_flags = ("wan",)
    matched_guesses = [model_list.WAN21_T2V, model_list.WAN21_I2V]

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)

        clip = CLIP(model_dict={"umt5xxl": huggingface_components["text_encoder"]}, tokenizer_dict={"umt5xxl": huggingface_components["tokenizer"]})

        vae = VAE(model=huggingface_components["vae"], is_wan=True)

        k_predictor = self._get_predictor()

        unet = UnetPatcher.from_model(model=huggingface_components["transformer"], diffusers_scheduler=None, k_predictor=k_predictor, config=estimated_config)

        self.text_processing_engine_t5 = UMT5XXLEngine(
            text_encoder=clip.cond_stage_model.umt5xxl,
            tokenizer=clip.tokenizer.umt5xxl,
        )

        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

        self.is_wan = True
        self.use_shift = True

        global refiner_shift
        if refiner_shift is not None:
            super().set_shift(refiner_shift)
            refiner_shift = None

        del self.ini_latent
        del self.ref_latents

        self.start_image: torch.Tensor = None
        """first frame; cleared automatically every generation"""
        self.end_image: torch.Tensor = None
        """last frame; cleared manually by ImageStitch"""

    def supports_single_video_source(self):
        # Preserve the audited native engine's optimized img2img path.
        return type(self) is Wan

    def supports_streamed_video_decode(self):
        return type(self) is Wan

    def validate_video_request(self, mode):
        # Only this adapter owns the native endpoint-concat contract.
        if type(self) is not Wan:
            raise ValueError("The loaded checkpoint is not a supported Wan video model.")
        expected = 36 if mode == "Image to video" else 16
        if self.forge_objects.unet.model.diffusion_model.in_dim != expected:
            raise ValueError("Select a Wan image-to-video checkpoint (36 channels)." if expected == 36
                             else "Select a Wan text-to-video checkpoint (16 channels).")

    def clear_video_conditioning(self):
        self.start_image = None
        self.end_image = None
        dynamic_args.concat_latent = None

    def set_shift(self, shift: float):
        global refiner_shift
        applied_shift = super().set_shift(shift)
        refiner_shift = shift
        # processing.py records Shift/Hires Shift only when a value is returned.
        return applied_shift

    def clear_references(self):
        # called by ImageStitch
        self.clear_video_conditioning()
        memory_management.soft_empty_cache(force=True)

    @native_text_oom_retry
    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: list[str]):
        from backend.text_processing.embedding_residency import text_encoder_scope
        engine = self.text_processing_engine_t5
        patcher = self.forge_objects.clip.patcher
        with text_encoder_scope(patcher, engine.text_encoder, "umt5xxl"):
            if type(engine) is UMT5XXLEngine and type(engine).__call__ is _NATIVE_UMT5_CALL:
                return engine(prompt, patcher=patcher)
            return engine(prompt)

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        token_count = len(self.text_processing_engine_t5.tokenize(prompt))
        return token_count, max(510, token_count)

    @torch.inference_mode()
    def image_to_video(self, length: int, latent_shape: list[int]):
        # https://github.com/Comfy-Org/ComfyUI/blob/v0.20.1/comfy_extras/nodes_wan.py#L209

        frame = self.start_image if self.start_image is not None else self.end_image
        if frame is None:
            raise SystemError("No images passed to Wan I2V...?")

        frame = resize_reference(frame)
        h, w = frame.shape[-2:]

        if self.start_image is not None:
            start_image = frame.movedim(1, -1)
        if self.end_image is not None:
            end_image = frame if self.start_image is None else adaptive_resize(self.end_image, w, h, "bilinear", "center")
            end_image = end_image.movedim(1, -1)

        if self.start_image is not None and self.end_image is not None:
            memory_management.logger.info("[Wan] FirstLastFrameToVideo")
        elif self.start_image is not None and self.end_image is None:
            memory_management.logger.info("[Wan] ImageToVideo")
        else:
            memory_management.logger.info("[Wan] LastFrameToVideo")

        from backend.model_specific.wan.video_memory import EndpointClip, encode_endpoint_clip
        from backend.memory.pressure.video_budget import pixel_bytes, require_host_room
        clip = EndpointClip(length, h, w,
                            start_image if self.start_image is not None else None,
                            end_image if self.end_image is not None else None)
        image = encode_endpoint_clip(self.forge_objects.vae, clip)
        if image is None:
            # The ordinary VAE still owns unsupported/explicitly tiled paths.
            require_host_room(pixel_bytes(w, h, length) * 2, "Wan dense endpoint conditioning")
            image = self.forge_objects.vae.encode(clip.read(0, length))

        extra_channels: int = 20
        latent_dim: int = 16

        for i in range(0, image.shape[1], latent_dim):
            image[:, i : i + latent_dim] = self.forge_objects.vae.first_stage_model.process_in(image[:, i : i + latent_dim])
        image = resize_to_batch_size(image, latent_shape[0])

        if image.shape[-2:] != tuple(latent_shape[-2:]):
            image = adaptive_resize(image, latent_shape[-1], latent_shape[-2], "bilinear", "disabled")

        if image.shape[1] > (extra_channels - 4):
            image = image[:, : (extra_channels - 4)]

        # Endpoint masks are spatially constant, so only the temporal
        # lattice needs storage before copying into the final CPU owner.
        mask = clip.mask(latent_shape[2])
        require_host_room(latent_shape[0] * extra_channels * image.shape[2] *
                          latent_shape[-2] * latent_shape[-1] * image.element_size(), "Wan conditioning latent")
        if image.shape[2] != latent_shape[2]:
            raise RuntimeError("Wan conditioning latent and requested clip geometry differ")
        # The sampling-scoped transfer cache requires a versioned source.
        # Allocate the CPU owner outside inference mode; preserve its exact
        # dtype and values so a refiner with a different dtype can still cast
        # from the original conditioning, not a rounded GPU cache entry.
        with torch.inference_mode(False), torch.no_grad():
            z = torch.empty((latent_shape[0], extra_channels, image.shape[2], *latent_shape[-2:]),
                            device="cpu", dtype=image.dtype)
            z[:, :4].copy_(mask)
            z[:, 4:].copy_(image)
        dynamic_args.concat_latent = z

        self.start_image = None

    def set_end_image(self, image: torch.Tensor, length: int):
        assert self.forge_objects.unet.model.diffusion_model.in_dim == 36
        self.end_image = image.cpu()
        if length > 1:
            h, w = image.shape[-2:]
            self.image_to_video(length, [1, 16, (length - 1) // 4 + 1, h // 8, w // 8])

    @torch.inference_mode()
    def encode_video_start(self, x: torch.Tensor, length: int):
        """One actual source frame, not one replicated RGB tensor per frame."""
        if x.ndim != 4 or x.shape[0] != 1 or length < 5 or (length-1) % 4:
            raise ValueError("Invalid Wan first-frame geometry")
        if self.forge_objects.unet.model.diffusion_model.in_dim != 36 or dynamic_args.is_referencing:
            raise ValueError("First-frame conditioning requires a native Wan I2V request")
        _, _, h, w = x.shape
        self.start_image = x[0].mul(.5).add(.5).unsqueeze(0).cpu()
        latent = torch.zeros((1, 16, (length-1)//4+1, h//8, w//8), device=self.forge_objects.vae.device)
        self.image_to_video(length, list(latent.shape))
        return self.forge_objects.vae.first_stage_model.process_in(latent).to(x)

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor):
        b, _, h, w = x.shape
        x = x[0].mul(0.5).add(0.5).unsqueeze(0)  # enforce batch_size of 1

        if dynamic_args.is_referencing:
            if b == 1:
                # FirstLastFrameToVideo
                self.end_image = x.cpu()
                assert self.forge_objects.unet.model.diffusion_model.in_dim == 36
                return
            else:
                # LastFrameToVideo
                self.end_image = x.cpu()
                assert self.forge_objects.unet.model.diffusion_model.in_dim == 36

        else:
            if b == 1:
                # img2img
                sample = self.forge_objects.vae.encode(x.movedim(1, -1), output_device=x.device)
                sample = self.forge_objects.vae.first_stage_model.process_in(sample)
                assert self.forge_objects.unet.model.diffusion_model.in_dim == 16
                return sample.to(x)
            else:
                # FirstFrameToVideo
                self.start_image = x.cpu()
                assert self.forge_objects.unet.model.diffusion_model.in_dim == 36

        latent = torch.zeros([1, 16, ((b - 1) // 4) + 1, h // 8, w // 8], device=self.forge_objects.vae.device)
        self.image_to_video(b, list(latent.shape))
        sample = self.forge_objects.vae.first_stage_model.process_in(latent)
        return sample.to(x)
