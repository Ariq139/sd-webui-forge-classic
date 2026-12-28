"""Built-in UI adapter for the local Forge prompt randomizer."""
import re
from pathlib import Path

import gradio as gr

from backend.args import dynamic_args
from forge_prompt_randomizer import BalancedSampler, Expander, ExpansionError, has_template, parse_seed
from modules import infinite_generation, scripts, shared
from modules.paths_internal import data_path
from modules.ui_components import InputAccordion


class ForgePromptRandomizer(scripts.Script):
    def title(self):
        return "Prompt Randomizer Integrated"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        with InputAccordion(False, label=self.title(), elem_id=self.elem_id("enabled")) as self.enabled:
            self.prompt_seed = gr.Textbox(label="Prompt seed", value="-1", elem_id=self.elem_id("seed"),
                                          info="-1 uses image seeds; a fixed integer uses a separate prompt sequence.")
            distribution = gr.Radio(label="Distribution", choices=("Balanced", "Random"), value="Balanced",
                                    elem_id=self.elem_id("distribution"),
                                    info="Balanced spreads choices across the request, including repeated image seeds. Random preserves per-image seeded choices.")
            gr.Markdown("Choices: `{red|blue}`, weighted: `{3::red|blue}`, multi-select: `{2$$hat|scarf|coat}`, "
                        "ranges: `{1-3$$hat|scarf|coat}`, nested choices and `__folder/name__` wildcard files. "
                        "Files go in the data directory's `wildcards/` folder. For still images; do not enable another prompt randomizer at the same time.")
        return [self.enabled, self.prompt_seed, distribution]

    def before_process(self, p, enabled=False, prompt_seed="-1", distribution="Random"):
        if enabled:
            p._forge_prompt_randomizer_offset = 0
            p._forge_prompt_randomizer_balanced = None

    def process(self, p, enabled=False, prompt_seed="-1", distribution="Random"):
        if not enabled:
            return
        try:
            if distribution not in ("Balanced", "Random"):
                raise ExpansionError("Unknown prompt distribution")
            self._expand(p, parse_seed(prompt_seed), distribution)
        except ExpansionError as exc:
            raise scripts.ScriptInputError(f"Prompt Randomizer: {exc}") from exc
        except Exception as exc:
            raise scripts.ScriptInputError("Prompt Randomizer: unable to expand request; check the server log") from exc

    @staticmethod
    def _expand(p, seed, distribution="Random"):
        # WAN's video batch size represents frames, not independent images.
        if shared.sd_model.is_wan and dynamic_args.wan and p.batch_size > 1:
            raise ExpansionError("Video frame batches are not supported")
        fields = ["all_prompts", "all_negative_prompts"]
        if getattr(p, "enable_hr", False):
            fields += ["all_hr_prompts", "all_hr_negative_prompts"]
        raw = [list(getattr(p, field)) for field in fields]
        count = max(len(raw[0]), p.batch_size if p.infinite_generation else 0)
        if not 0 < count <= 4096 or any(not values for values in raw):
            raise ExpansionError("Unsupported prompt count or empty prompt array")
        if any(len(values) > count for values in raw):
            raise ExpansionError("Prompt arrays disagree on image count")
        offset = getattr(p, "_forge_prompt_randomizer_offset", 0)
        if not any(has_template(text) for values in raw for text in values):
            p._forge_prompt_randomizer_offset = offset + count
            return

        templates = [infinite_generation.fit_batch(values, count, "") for values in raw]
        image_seeds = infinite_generation.fit_batch(p.all_seeds, count, p.seed,
                                                    step=0 if p.subseed_strength else 1,
                                                    cycle=isinstance(p.seed, list))
        expander = Expander(Path(data_path) / "wildcards")
        balanced = None
        if distribution == "Balanced":
            # Seed once per request, not once per image. Nested sites advance
            # only when visited and retain their decks across infinite cycles.
            balanced = getattr(p, "_forge_prompt_randomizer_balanced", None)
            if balanced is None:
                balanced = BalancedSampler(int(image_seeds[0]) if seed == -1 else seed)
        expanded = [[] for field in fields]
        total = 0
        channels = ("positive", "negative", "hires-positive", "hires-negative")
        for index in range(count):
            actual_seed = int(image_seeds[index]) if seed == -1 else seed + offset + index
            for channel, values in enumerate(templates):
                text = values[index]
                if channel >= 2 and text == templates[channel - 2][index]:
                    # Inherited HR prompts must use the exact first-pass choice.
                    value = expanded[channel - 2][index]
                elif has_template(text):
                    value = expander.expand(text, actual_seed, channels[channel], balanced=balanced)
                else:
                    value = text
                total += len(value)
                if total > 16 * 1024**2:
                    raise ExpansionError("Expanded request size limit exceeded")
                expanded[channel].append(value)

        if not p.disable_extra_networks:
            from modules.processing import _extra_network_signature

            signatures = {}

            def signature(text):
                if text not in signatures:
                    signatures[text] = _extra_network_signature(text)
                return signatures[text]

            for original, values in zip(templates[::2], expanded[::2]):
                if not any("<" in text for text in original + values):
                    continue
                before = [signature(text) for text in original]
                after = [signature(text) for text in values]
                if original == values:
                    continue
                for source, result, old_tags, new_tags in zip(original, values, before, after):
                    if source != result and old_tags != new_tags and re.search(r"<lora:[^:>]+:\[", result):
                        raise ExpansionError("Randomized scheduled LoRA tags are not supported")
                for start in range(0, count, p.batch_size):
                    if len(set(after[start:start + p.batch_size])) > 1:
                        raise ExpansionError("Randomized extra-network tags require Batch Size 1 when adapters differ")

        # Commit all arrays together only after every expansion validates.
        for field, values in zip(fields, expanded):
            setattr(p, field, values)
        p.main_prompt, p.main_negative_prompt = expanded[0][0], expanded[1][0]
        p._forge_prompt_randomizer_offset = offset + count
        p.extra_generation_params["Prompt randomizer"] = "Image seed" if seed == -1 else f"Fixed seed {seed}"
        if balanced is not None:
            p._forge_prompt_randomizer_balanced = balanced
            p.extra_generation_params["Prompt distribution"] = "Balanced"
            p.extra_generation_params["Prompt distribution seed"] = balanced.seed
