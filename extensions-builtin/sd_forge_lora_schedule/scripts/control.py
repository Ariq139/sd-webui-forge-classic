"""Built-in scheduled LoRA callback; registration happens at activation."""
from backend.patcher.base import OnlineLoRAPatch
from modules import lora_schedule, scripts
from modules.script_callbacks import CFGDenoiserParams, on_cfg_denoiser


class LoRAControl(scripts.Script):
    _forge_lora_control = True

    def title(self):
        return "LoRA Control Integrated"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        return None

    @classmethod
    def adjust_lora(cls, params: CFGDenoiserParams):
        if not lora_schedule.blocks_parallel() or params.denoiser is None:
            return
        p = params.denoiser.p
        lora_schedule.adjust(p, p.sd_model.forge_objects.unet, params.sampling_step,
                             params.total_sampling_steps, OnlineLoRAPatch)


# Schedules do not change conditioning branches or the latent batch shape,
# but mutable online strengths cannot be used by independent replicas.
LoRAControl.adjust_lora.__func__._forge_preserves_cfg1_memory_plan = True
LoRAControl.adjust_lora.__func__._forge_parallel_batch_safe = lambda: not lora_schedule.blocks_parallel()
on_cfg_denoiser(LoRAControl.adjust_lora)
