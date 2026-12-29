from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.processing import StableDiffusionProcessing

import networks

from backend.args import dynamic_args
from backend.patcher.base import OnlineLoRAPatch
from modules import extra_networks, lora_schedule, scripts, shared


class ExtraNetworkLora(extra_networks.ExtraNetwork):
    remove_symbols = str.maketrans("", "", ":,")

    def __init__(self):
        super().__init__("lora")
        self.errors = {}

    def activate(self, p: "StableDiffusionProcessing", params_list: list["extra_networks.ExtraNetworkParams"]):
        additional: str = shared.opts.sd_lora
        if additional != "None" and additional in networks.available_networks and not any(x for x in params_list if x.items[0] == additional):
            p.all_prompts = [x + f"<lora:{additional}:{shared.opts.extra_networks_default_multiplier}>" for x in p.all_prompts]
            params_list.append(extra_networks.ExtraNetworkParams(items=[additional, shared.opts.extra_networks_default_multiplier]))

        scheduled = lora_schedule.begin_activation(p, params_list, online=dynamic_args.online_lora,
                                                   nunchaku=dynamic_args.nunchaku)
        names: list[str] = []
        te_multipliers: list[float] = []
        unet_multipliers: list[float] = []

        try:
            for params in params_list:
                assert params.items

                names.append(params.positional[0])

                te_multiplier = (0.0 if lora_schedule.is_schedule(params.positional[1]) else float(params.positional[1])) if len(params.positional) > 1 else 1.0
                te_multiplier = float(params.named.get("te", te_multiplier))

                unet_multiplier = float(params.positional[2]) if len(params.positional) > 2 else te_multiplier
                unet_multiplier = float(params.named.get("unet", unet_multiplier))

                te_multipliers.append(te_multiplier)
                unet_multipliers.append(unet_multiplier)

            self.errors.update({name: networks.failed_networks[name] for name in names if name in networks.failed_networks})
            failed = networks.load_networks(names, te_multipliers, unet_multipliers)
            self.errors.update(failed)
            if scheduled:
                lora_schedule.bind_activation(p, scheduled, networks.loaded_networks, failed,
                    p.sd_model.forge_objects_after_applying_lora.unet, OnlineLoRAPatch)
        except scripts.ScriptInputError:
            raise
        except Exception as exc:
            if scheduled:
                raise scripts.ScriptInputError(f"LoRA Control: adapter activation failed: {exc}") from exc
            raise

        if shared.opts.lora_add_hashes_to_infotext:
            if not getattr(p, "is_hr_pass", False) or not hasattr(p, "lora_hashes"):
                p.lora_hashes = {}

            for item in networks.loaded_networks:
                if item.network_on_disk.shorthash and item.mentioned_name:
                    p.lora_hashes[item.mentioned_name.translate(self.remove_symbols)] = item.network_on_disk.shorthash

            if p.lora_hashes:
                p.extra_generation_params["Lora hashes"] = ", ".join(f"{k}: {v}" for k, v in p.lora_hashes.items())

    def deactivate(self, p: "StableDiffusionProcessing"):
        if self.errors:
            summary = ", ".join(f"{k} ({v})" for k, v in self.errors.items())
            networks.logger.warning(f"Skipped LoRAs: {summary}")
            p.comment(f"LoRAs with Error: {summary}")
            self.errors.clear()
