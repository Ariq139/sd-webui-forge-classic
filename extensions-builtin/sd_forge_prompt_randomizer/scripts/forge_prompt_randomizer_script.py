"""Built-in UI adapter for the local Forge prompt randomizer."""
import re
from pathlib import Path

import gradio as gr

from backend.args import dynamic_args
from forge_prompt_randomizer import MAX_TEXT, BalancedSampler, Expander, ExpansionError, has_template, parse_seed
from modules import infinite_generation, scripts, shared
from modules.infotext_utils import PasteField
from modules.paths_internal import data_path
from modules.ui_components import InputAccordion


def _style_sources(p, count, fields):
    """Recover raw native inputs only when their styled form still matches."""
    if not getattr(p, "styles", None):
        return None
    database = shared.prompt_styles
    styles = tuple([style or "" for style in values] for values in
                   (database.get_style_prompts(p.styles), database.get_negative_style_prompts(p.styles)))
    sources = []
    for field in fields:
        raw = getattr(p, field.removeprefix("all_").removesuffix("s"), None)
        if not isinstance(raw, (str, list)):
            return None
        sources.append(infinite_generation.fit_batch(raw if isinstance(raw, list) else [raw], count, ""))
    return sources, styles


def _expand_styled_wildcard(expander, raw, merged, styles, seed, channel, balanced):
    from modules.styles import apply_styles_to_prompt, compose_style_preset

    if "__" not in raw or not styles or apply_styles_to_prompt(raw, styles) != merged:
        return None
    # Resolve raw wildcard content before appending/wrapping selected styles.
    # A preset emitted from a chosen wildcard branch consumes the style
    # insertion point instead of duplicating the default appended styles.
    resolved, used = None, False

    def resolved_styles():
        nonlocal resolved
        if resolved is None:
            resolved = [expander.expand(style, seed, f"{channel}:style:{i}", balanced=balanced)
                        if has_template(style) else style for i, style in enumerate(styles)]
        return resolved

    def place():
        nonlocal used
        used = True
        return compose_style_preset(resolved_styles())

    value = expander.expand(raw, seed, channel, balanced=balanced, preset=place)
    return value if used else apply_styles_to_prompt(value, resolved_styles(), placement=False)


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
                        "ranges: `{1-3$$hat|scarf|coat}`, nested wildcard paths `__folder/{a|b}__`, and `{2$$__colors__}`. "
                        "Files go in the data directory's `wildcards/` folder. For still images; do not enable another prompt randomizer at the same time.")
        # Infotext contains resolved prompts, not executable templates. Do
        # not leave the randomizer armed when restoring a saved image.
        self.infotext_fields = [PasteField(self.enabled, lambda _: False)]
        return [self.enabled, self.prompt_seed, distribution]

    def before_process(self, p, enabled=False, prompt_seed="-1", distribution="Random"):
        if hasattr(p, "_forge_prompt_randomizer_group_loras"):
            p._forge_prompt_randomizer_group_loras = False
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
            if getattr(p, "_forge_prompt_randomizer_group_loras", False):
                p._forge_prompt_randomizer_group_loras = False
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
        style_sources = _style_sources(p, count, fields)
        resolved_base = getattr(p, "_forge_prompt_randomizer_resolved_base", False)
        total = 0
        channels = ("positive", "negative", "hires-positive", "hires-negative")
        for index in range(count):
            actual_seed = int(image_seeds[index]) if seed == -1 else seed + offset + index
            for channel, values in enumerate(templates):
                text = values[index]
                if resolved_base and channel < 2:
                    value = text
                elif channel >= 2 and text == templates[channel - 2][index]:
                    # Inherited HR prompts must use the exact first-pass choice.
                    value = expanded[channel - 2][index]
                elif has_template(text):
                    value = None
                    if style_sources is not None:
                        sources, styles = style_sources
                        value = _expand_styled_wildcard(expander, sources[channel][index], text, styles[channel % 2],
                                                       actual_seed, channels[channel], balanced)
                    if value is None:
                        value = expander.expand(text, actual_seed, channels[channel], balanced=balanced)
                else:
                    value = text
                if len(value) > MAX_TEXT:
                    raise ExpansionError("Expanded prompt size limit exceeded")
                total += len(value)
                if total > 16 * 1024**2:
                    raise ExpansionError("Expanded request size limit exceeded")
                expanded[channel].append(value)

        group_loras = False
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
                    if source != result and (old_tags or new_tags):
                        if old_tags != new_tags and re.search(r"<lora:[^:>]+:\[", result):
                            raise ExpansionError("Randomized scheduled LoRA tags are not supported")
                        group_loras = True

        # Commit all arrays together only after every expansion validates.
        for field, values in zip(fields, expanded):
            setattr(p, field, values)
        p.main_prompt, p.main_negative_prompt = expanded[0][0], expanded[1][0]
        p._forge_prompt_randomizer_offset = offset + count
        p._forge_prompt_randomizer_group_loras = group_loras
        p.extra_generation_params["Prompt randomizer"] = "Image seed" if seed == -1 else f"Fixed seed {seed}"
        if balanced is not None:
            p._forge_prompt_randomizer_balanced = balanced
            p.extra_generation_params["Prompt distribution"] = "Balanced"
            p.extra_generation_params["Prompt distribution seed"] = balanced.seed
