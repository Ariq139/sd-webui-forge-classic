import json

import pytest

gr = pytest.importorskip("gradio")
from modules.ui_workspace import select_fields, restore_fields, validated_value, _INVALID


def test_native_fields_only_and_restore_exact_values():
    with gr.Blocks():
        prompt = gr.Textbox(elem_id="txt2img_prompt")
        steps = gr.Slider(1, 150, value=20, step=1, elem_id="txt2img_steps")
        count = gr.Slider(0, 128, value=1, step=1, elem_id="txt2img_batch_count")
        sampler = gr.Dropdown(["Euler", "DPM++ 2M"], elem_id="txt2img_sampling")
        styles = gr.Dropdown(["A", "B"], multiselect=True, elem_id="txt2img_styles")
        image = gr.Image(elem_id="txt2img_image")
        directory = gr.Textbox(elem_id="img2img_batch_input_dir")
        secret = gr.Textbox(elem_id="extension_password")
        fields, positions = select_fields("txt2img", [prompt, steps, count, sampler, styles, image, directory, secret])
    assert positions == [(i, field.elem_id) for i, field in enumerate([prompt, steps, count, sampler, styles])]
    raw = json.dumps(dict(nonce="r1", fields={prompt.elem_id:"a prompt", steps.elem_id:30, count.elem_id:50, sampler.elem_id:"DPM++ 2M", styles.elem_id:["A"]}))
    assert restore_fields(raw, fields) == ("a prompt", 30, 50, "DPM++ 2M", ["A"], "r1")


def test_invalid_and_changed_schema_values_are_skipped():
    with gr.Blocks():
        slider = gr.Slider(0, 128, step=1, elem_id="txt2img_batch_count")
        dropdown = gr.Dropdown(["Euler"], elem_id="txt2img_sampling")
        radio = gr.Radio(["Just Resize", "Crop"], type="index", elem_id="resize_mode")
        number = gr.Number(precision=0, elem_id="txt2img_seed")
    assert validated_value(slider, 129) is _INVALID
    assert validated_value(slider, 2.5) is _INVALID
    assert validated_value(dropdown, "removed") is _INVALID
    assert validated_value(radio, "Crop") == "Crop"
    assert validated_value(radio, 1) is _INVALID
    assert validated_value(number, float("nan")) is _INVALID
    assert validated_value(number, 1.2) is _INVALID
    assert restore_fields("not json", {"slider": slider}) == (gr.skip(), "")


def test_native_restore_registration_has_no_generation_dependency():
    from modules.ui_workspace import register_workspace
    with gr.Blocks() as demo:
        prompt = gr.Textbox(elem_id="txt2img_prompt")
        dummy = gr.Textbox(visible=False)
        positions = register_workspace("txt2img", [dummy, prompt], dummy)
    assert positions == [(1, "txt2img_prompt")]
    restore = [fn for fn in demo.fns.values() if fn.fn is not None]
    assert len(restore) == 1
    assert restore[0].queue is False
    assert restore[0].outputs[0] is not prompt
    apply = [fn for fn in demo.fns.values() if fn.fn is None and prompt in fn.outputs]
    assert len(apply) == 1 and "forgeWorkspaceApply" in apply[0].js


def test_restore_uses_session_updated_ranges_and_choices():
    with gr.Blocks():
        size = gr.Slider(1, 8, step=1, elem_id="txt2img_batch_size")
        sampler = gr.Dropdown(["Euler"], elem_id="txt2img_sampling")
        cfg = gr.Slider(1, 24, step=0.5, elem_id="txt2img_cfg_scale")
        frames = gr.Slider(9, 241, step=8, value=121)
        updated_sampler = gr.Dropdown(["New Sampler"])
        disabled_cfg = gr.Slider(1, 24, step=0.5, value=1, interactive=False)
    fields = {item.elem_id: item for item in (size, sampler, cfg)}
    session = {size._id: frames, sampler._id: updated_sampler, cfg._id: disabled_cfg}
    raw = json.dumps({"nonce": "current", "fields": {
        size.elem_id: 121, sampler.elem_id: "New Sampler", cfg.elem_id: 6}})
    assert restore_fields(raw, fields, session) == (121, "New Sampler", gr.skip(), "current")
    raw = json.dumps({"nonce": "current", "fields": {size.elem_id: 8, sampler.elem_id: "Euler"}})
    assert restore_fields(raw, fields, session) == (gr.skip(), gr.skip(), gr.skip(), "current")
