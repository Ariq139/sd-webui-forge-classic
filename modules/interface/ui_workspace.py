"""Persist an audited subset of native generation fields per browser.

Never persist files, canvas data URLs, global model selection, output paths,
override settings or arbitrary extension controls. Restore through Gradio
outputs rather than synthesizing DOM input events or submitting generation.
"""
import json
import math

import gradio as gr
from gradio.context import Context


_COMMON = {
    "prompt", "neg_prompt", "styles", "batch_count", "batch_size",
    "cfg_scale", "distilled_cfg_scale", "width", "height", "sampling",
    "scheduler", "steps", "seed", "subseed_show", "subseed",
    "subseed_strength", "seed_resize_from_w", "seed_resize_from_h",
    "denoising_strength",
}
_TXT = {
    "txt2img_hr-checkbox", "txt2img_hr_scale", "txt2img_hr_upscaler",
    "txt2img_hires_steps", "txt2img_hr_resize_x", "txt2img_hr_resize_y",
    "hr_sampler", "hr_scheduler", "hires_prompt", "hires_neg_prompt",
    "hr_checkpoint", "hr_vae_te",
    "txt2img_hr_cfg", "txt2img_hr_distilled_cfg",
}
_IMG = {
    "img2img_scale", "resize_mode", "img2img_image_cfg_scale",
    "img2img_mask_blur", "img2img_mask_alpha", "img2img_mask_mode",
    "img2img_inpainting_fill", "img2img_inpaint_full_res",
    "img2img_inpaint_full_res_padding",
}
_ALLOWED_TYPES = (gr.Textbox, gr.Number, gr.Slider, gr.Checkbox, gr.Radio, gr.Dropdown)
_INVALID = object()
MAX_DRAFT = 256 * 1024


def select_fields(tab, inputs):
    allowed = {f"{tab}_{key}" for key in _COMMON}
    allowed |= _TXT if tab == "txt2img" else _IMG
    allowed |= {f"script_{tab}_prompt_randomizer_integrated_{key}" for key in
                ("enabled-checkbox", "seed", "distribution", "positive_prefix", "positive_suffix",
                 "negative_prefix", "negative_suffix")}
    fields = {}
    positions = []
    for index, component in enumerate(inputs):
        key = getattr(component, "elem_id", None)
        if key in allowed and key not in fields and isinstance(component, _ALLOWED_TYPES):
            fields[key] = component
            positions.append((index, key))
    return fields, positions


def validated_value(component, value):
    if isinstance(component, gr.Textbox):
        return value if isinstance(value, str) and len(value.encode("utf-8")) <= 65536 else _INVALID
    if isinstance(component, gr.Checkbox):
        return value if type(value) is bool else _INVALID
    if isinstance(component, (gr.Slider, gr.Number)):
        if type(value) not in (int, float):
            return _INVALID
        try:
            if not math.isfinite(value):
                return _INVALID
        except OverflowError:
            return _INVALID
        minimum, maximum = getattr(component, "minimum", None), getattr(component, "maximum", None)
        if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
            return _INVALID
        if getattr(component, "precision", None) == 0 and int(value) != value:
            return _INVALID
        if isinstance(component, gr.Slider):
            step = getattr(component, "step", None)
            if step and minimum is not None:
                index = (value - minimum) / step
                if abs(index - round(index)) > 1e-5:
                    return _INVALID
        return value
    if isinstance(component, (gr.Radio, gr.Dropdown)):
        choices = [choice[1] if isinstance(choice, (tuple, list)) else choice
                   for choice in component.choices]
        if getattr(component, "multiselect", False):
            return value if type(value) is list and len(value) <= 128 and all(isinstance(item, (str, int, float, bool)) and item in choices for item in value) else _INVALID
        return value if type(value) in (str, int, float, bool) and value in choices else _INVALID
    return _INVALID


def restore_fields(raw, fields, session=None, *, restore_inactive=False):
    data = {}
    nonce = ""
    if isinstance(raw, str) and len(raw.encode("utf-8")) <= MAX_DRAFT:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and isinstance(parsed.get("fields"), dict):
                data = parsed["fields"]
                nonce = parsed.get("nonce", "")
        except (ValueError, TypeError):
            pass
    output = []
    for key, component in fields.items():
        try:
            if session is not None:
                # Gradio 5.29 stores preset-updated component definitions in
                # SessionState, not necessarily the original component object.
                component = session[component._id]
                if (not isinstance(component, _ALLOWED_TYPES)
                        or not restore_inactive and (getattr(component, "interactive", None) is False
                                                     or getattr(component, "visible", True) is False)):
                    output.append(gr.skip())
                    continue
            value = validated_value(component, data[key]) if key in data else _INVALID
        except (KeyError, ValueError, TypeError, OverflowError, UnicodeError):
            value = _INVALID
        output.append(gr.skip() if value is _INVALID else value)
    return (*output, nonce if isinstance(nonce, str) and len(nonce) <= 64 else "")


def register_workspace(tab, inputs, dummy, *, named_fields=None, restore_inactive=False,
                       restore_context=(), restore_outputs=(), prepare_restore=None):
    """Capture an audited draft; optional derived outputs share its restore nonce.

    Explicit named fields are supplied by native pages with different geometry.
    The existing image-tab allowlists and validation remain the default.
    """
    if named_fields is None:
        fields, positions = select_fields(tab, inputs)
    else:
        fields = {key: component for key, component in named_fields.items()
                  if isinstance(component, _ALLOWED_TYPES)}
        positions = [(index, key) for index, component in enumerate(inputs)
                     for key, field in fields.items() if component is field]
    if not fields:
        return []
    for key, component in fields.items():
        component.change(
            fn=None, js=f"(value) => forgeWorkspaceField({json.dumps(tab)}, {json.dumps(key)}, value)",
            inputs = [component], outputs=[], queue=False, show_progress=False, api_name=False,
        )
    restore = gr.Button("Restore workspace", elem_id=f"{tab}_workspace_restore",
                        elem_classes=["forge-workspace-hidden"])
    validated = gr.Textbox(visible=False)
    root = Context.root_block
    outputs = [*fields.values(), *restore_outputs]

    def validate_draft(raw, request: gr.Request, *context):
        # Only this browser session's live schema is valid for restoration.
        if not request.session_hash or root is None:
            return json.dumps({"nonce": "", "values": [gr.skip() for _ in outputs]})
        session = root.state_holder[request.session_hash]
        *values, nonce = restore_fields(raw, fields, session, restore_inactive=restore_inactive)
        if prepare_restore is not None:
            try:
                restored = dict(zip(fields, values))
                extra = prepare_restore(restored, *context)
                values = [*(restored[key] for key in fields), *extra]
                if len(values) != len(outputs):
                    raise ValueError("Invalid workspace restore output count")
            except (ValueError, TypeError, OverflowError, OSError):
                values = [gr.skip() for _ in outputs]
        return json.dumps({"nonce": nonce, "values": values})

    restore.click(
        fn = validate_draft,
        js=f"(...args) => [forgeWorkspaceDraftRequest({json.dumps(tab)}), ...args.slice(1)]",
        inputs = [dummy, *restore_context], outputs=[validated], queue=False,
        show_progress=False, api_name=False, trigger_mode="once",
    ).then(
        fn=None, js=f"(payload) => forgeWorkspaceApply({json.dumps(tab)}, payload, {len(outputs)})",
        inputs = [validated], outputs=outputs, queue=False, show_progress=False, api_name=False,
    )
    return positions
