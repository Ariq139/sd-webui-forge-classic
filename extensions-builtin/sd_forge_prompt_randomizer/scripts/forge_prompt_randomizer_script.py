"""Built-in UI adapter for the local Forge prompt randomizer."""
from pathlib import Path

import gradio as gr

from backend.args import dynamic_args
from forge_prompt_randomizer import MAX_TEXT, BalancedSampler, Expander, ExpansionError, expand_affixes, has_template, parse_seed
from forge_wildcard_editor import build_wildcard_editor
from modules import infinite_generation, scripts, shared
from modules.infotext_utils import PasteField
from modules.paths_internal import data_path
from modules.ui_components import FormRow, InputAccordion, ToolButton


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


def _expand_styled_wildcard(expander, raw, merged, styles, seed, channel, balanced, *, true_random=False):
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
            resolved = [expander.expand(style, seed, f"{channel}:style:{i}", balanced=balanced, true_random=true_random)
                        if has_template(style) else style for i, style in enumerate(styles)]
        return resolved

    def place():
        nonlocal used
        used = True
        return compose_style_preset(resolved_styles())

    value = expander.expand(raw, seed, channel, balanced=balanced, preset=place, true_random=true_random)
    return value if used else apply_styles_to_prompt(value, resolved_styles(), placement=False)


class ForgePromptRandomizer(scripts.Script):
    def title(self):
        return "Prompt Randomizer Integrated"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        with InputAccordion(False, label=self.title(), elem_id=self.elem_id("enabled")) as self.enabled:
            with gr.Column(variant="compact", elem_classes=["forge-prompt-randomizer"]):
                with FormRow(variant="compact"):
                    distribution = gr.Radio(label="Distribution", choices=("Balanced", "Random", "True random"), value="Balanced",
                                            elem_id=self.elem_id("distribution"),
                                            info="Balanced spreads choices; Random is seeded; True random uses fresh entropy.")
                with FormRow(variant="compact"):
                    self.prompt_seed = gr.Textbox(label="Prompt seed", value="-1", elem_id=self.elem_id("seed"),
                                                  info="-1 follows the image seed. A fixed seed creates a separate sequence.")
                    reset_seed = ToolButton(value="\U0001f3b2", tooltip="Follow image seeds", elem_id=self.elem_id("reset_seed"))
                with gr.Accordion("Prompt prefix / suffix", open=False):
                    gr.Markdown("Optional templates around styled prompts. Explicit Hires.fix prompts use their own expansion; inherited prompts reuse the first pass.",
                                elem_classes=["forge-randomizer-note"])
                    with gr.Tabs():
                        with gr.Tab("Positive"):
                            positive_prefix = gr.Textbox(label="Positive prefix", lines=2, value="", elem_id=self.elem_id("positive_prefix"), placeholder="Before the positive prompt")
                            positive_suffix = gr.Textbox(label="Positive suffix", lines=2, value="", elem_id=self.elem_id("positive_suffix"), placeholder="After the positive prompt")
                        with gr.Tab("Negative"):
                            negative_prefix = gr.Textbox(label="Negative prefix", lines=2, value="", elem_id=self.elem_id("negative_prefix"), placeholder="Before the negative prompt")
                            negative_suffix = gr.Textbox(label="Negative suffix", lines=2, value="", elem_id=self.elem_id("negative_suffix"), placeholder="After the negative prompt")
                build_wildcard_editor(Path(data_path) / "wildcards", self.elem_id)
                with gr.Accordion("Template syntax", open=False):
                    gr.Markdown(
                        "| Syntax | Example |\n"
                        "| --- | --- |\n"
                        "| Choice | `{red\\|blue}` |\n"
                        "| Weighted | `{3::red\\|blue}` |\n"
                        "| Multiple | `{2$$hat\\|scarf\\|coat}` |\n"
                        "| Range | `{1-3$$hat\\|scarf\\|coat}` |\n"
                        "| Wildcard | `__folder/name__` |\n"
                        "| Nested | `__folder/{a\\|b}__` |\n"
                        "| Wildcard multiple | `{2$$__colors__}` |\n\n"
                        "Files live in the data directory's `wildcards/` folder. Still images only; enable just one prompt randomizer.",
                        elem_classes=["forge-randomizer-note"])
            events = dict(queue=False, show_progress="hidden", api_name=False)
            distribution.change(lambda mode: (gr.update(interactive=mode != "True random"),
                                              gr.update(interactive=mode != "True random")),
                                inputs=[distribution], outputs=[self.prompt_seed, reset_seed], **events)
            reset_seed.click(lambda: "-1", outputs=[self.prompt_seed], **events)
        # Infotext contains resolved prompts, not executable templates. Do
        # not leave the randomizer armed when restoring a saved image.
        self.infotext_fields = [PasteField(self.enabled, lambda _: False)]
        return [self.enabled, self.prompt_seed, distribution, positive_prefix, positive_suffix, negative_prefix, negative_suffix]

    def before_process(self, p, enabled=False, prompt_seed="-1", distribution="Random",
                       positive_prefix="", positive_suffix="", negative_prefix="", negative_suffix=""):
        if hasattr(p, "_forge_prompt_randomizer_group_loras"):
            p._forge_prompt_randomizer_group_loras = False
        if enabled:
            p._forge_prompt_randomizer_offset = 0
            p._forge_prompt_randomizer_balanced = None

    def process(self, p, enabled=False, prompt_seed="-1", distribution="Random",
                positive_prefix="", positive_suffix="", negative_prefix="", negative_suffix=""):
        if not enabled:
            return
        try:
            if distribution not in ("Balanced", "Random", "True random"):
                raise ExpansionError("Unknown prompt distribution")
            seed = 0 if distribution == "True random" else parse_seed(prompt_seed)
            self._expand(p, seed, distribution, positive_prefix, positive_suffix, negative_prefix, negative_suffix)
        except ExpansionError as exc:
            raise scripts.ScriptInputError(f"Prompt Randomizer: {exc}") from exc
        except Exception as exc:
            raise scripts.ScriptInputError("Prompt Randomizer: unable to expand request; check the server log") from exc

    @staticmethod
    def _expand(p, seed, distribution="Random", positive_prefix="", positive_suffix="",
                negative_prefix="", negative_suffix=""):
        true_random = distribution == "True random"
        affixes = ((positive_prefix, positive_suffix), (negative_prefix, negative_suffix))
        if any(not isinstance(fragment, str) or len(fragment) > MAX_TEXT
               for pair in affixes for fragment in pair):
            raise ExpansionError("Prompt affix size limit exceeded")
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
        if not (any(has_template(text) for values in raw for text in values)
                or any(fragment.strip(" ,\t\r\n") for pair in affixes for fragment in pair)):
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
            actual_seed = 0 if true_random else int(image_seeds[index]) if seed == -1 else seed + offset + index
            for channel, values in enumerate(templates):
                text = values[index]
                if resolved_base and channel < 2:
                    value = text
                elif channel >= 2 and text == templates[channel - 2][index]:
                    # Inherited HR prompts must use the exact first-pass choice.
                    value = expanded[channel - 2][index]
                else:
                    if has_template(text):
                        value = None
                        if style_sources is not None:
                            sources, styles = style_sources
                            value = _expand_styled_wildcard(expander, sources[channel][index], text, styles[channel % 2],
                                                           actual_seed, channels[channel], balanced, true_random=true_random)
                        if value is None:
                            value = expander.expand(text, actual_seed, channels[channel],
                                                    balanced=balanced, true_random=true_random)
                    else:
                        value = text
                    prefix, suffix = affixes[channel % 2]
                    value = expand_affixes(expander, value, prefix, suffix, actual_seed, channels[channel],
                                           balanced=balanced, true_random=true_random)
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
                        group_loras = True

        # Commit all arrays together only after every expansion validates.
        for field, values in zip(fields, expanded):
            setattr(p, field, values)
        p.main_prompt, p.main_negative_prompt = expanded[0][0], expanded[1][0]
        p._forge_prompt_randomizer_offset = offset + count
        p._forge_prompt_randomizer_group_loras = group_loras
        p.extra_generation_params.pop("Prompt distribution", None)
        p.extra_generation_params.pop("Prompt distribution seed", None)
        p.extra_generation_params["Prompt randomizer"] = (
            "True random (OS entropy)" if true_random else "Image seed" if seed == -1 else f"Fixed seed {seed}"
        )
        if true_random:
            p.extra_generation_params["Prompt distribution"] = "True random"
        if balanced is not None:
            p._forge_prompt_randomizer_balanced = balanced
            p.extra_generation_params["Prompt distribution"] = "Balanced"
            p.extra_generation_params["Prompt distribution seed"] = balanced.seed
