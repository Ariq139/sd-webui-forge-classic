"""Small opt-in workflow actions using the ordinary generation controls.

The panels register against preset hydration, including custom video presets.
They do not add generation arguments or invoke the sampler.
"""
import json

import gradio as gr

from modules.generation.video_workflow import duration_text, frame_range, frames_for_seconds, frames_from_duration, video_duration, align_video_frames, legacy_video_controls, video_default_fps, video_profile


_panels = []


def reset():
    _panels.clear()


def preset_components():
    return [component for _, components in _panels for component in components]


def preset_updates(architecture, cadence, capabilities, *, preset_name, legacy_video=False):
    geometry = frame_range(architecture, cadence) if legacy_video else None
    result = []
    for kind, _ in _panels:
        if kind == "image":
            result.append(gr.update(visible=geometry is None and capabilities["img2img"] and capabilities["img2img_denoising"]))
            continue
        if kind == "video_motion":
            result.append(gr.update(visible=geometry is not None and capabilities["img2img"] and capabilities["img2img_denoising"]))
            continue
        if kind == "mask_control":
            result.append(gr.update(visible=capabilities.get("inpaint", True) and capabilities["img2img"]))
            continue
        tab = kind
        visible = geometry is not None and capabilities[tab] and capabilities[f"{tab}_batch_size"]
        spec = json.dumps([architecture, preset_name, *geometry]) if visible else ""
        profile = video_profile(architecture)
        if profile is not None and profile.adapter == "wan":
            guide = ("Open the Video tab for integrated first and last frames. ImageStitch remains available for legacy generation. "
                     "Use Refiner for models with separate high-noise and low-noise checkpoints."
                     if tab == "img2img" else "Use a compatible text-to-video checkpoint. For split high/low-noise models, configure Refiner.")
        elif profile is not None and profile.adapter == "ltx2":
            guide = "Choose the complete LTX Diffusers model. Audio, FPS and advanced workflows are on the LTX Video page."
        else:
            guide = "Use a video-capable checkpoint and its recommended sampling settings."
        result.extend((gr.update(visible=visible), spec, guide))
    return result


def _fps(architecture):
    from modules.shared import opts
    # Shared Wan and other native Forge video paths currently export at 16
    # FPS. The LTX pipeline uses its separate, persisted output FPS.
    return float(video_default_fps(architecture, opts))


def _spec(raw):
    if not raw:
        return None
    try:
        architecture, preset_name, minimum, maximum, step = json.loads(raw)
        from modules.shared import opts
        from modules_forge.main_entry import selected_preset_name
        if (architecture != opts.forge_preset or preset_name != selected_preset_name()
                or not legacy_video_controls(architecture, opts)):
            return None
        # The values are only used for UI shortcuts. Still refuse malformed
        # schemas and a stale browser preset instead of setting image batches.
        if not all(type(v) is int for v in (minimum, maximum, step)):
            return None
        if minimum < 1 or maximum < minimum or step < 1:
            return None
        return _fps(architecture), minimum, maximum, step
    except (TypeError, ValueError, OverflowError):
        return None


def _shared_summary(raw, value):
    spec = _spec(raw)
    return duration_text(value, *spec) if spec else ""


def _shared_apply(raw, seconds):
    spec = _spec(raw)
    if spec is None:
        return gr.skip(), gr.skip(), "Select a video preset before choosing a duration."
    try:
        frames = frames_for_seconds(seconds, *spec)
    except (TypeError, ValueError, OverflowError):
        return gr.skip(), gr.skip(), "Invalid video duration or FPS."
    return frames, frames / spec[0], duration_text(frames, *spec)


def build_shared_video(tab, frames):
    with gr.Group(visible=False, elem_id=f"{tab}_video_workflow") as group:
        if tab == "txt2img":
            gr.Markdown("**Text to video** · Describe the scene, motion and camera movement. Set the clip length, resolution and sampling settings, then Generate.")
        else:
            gr.Markdown("**Image to video** · Use the img2img tab with a starting image. Describe the motion you want, set the length and resolution, then Generate. Use a checkpoint that supports image conditioning.")
        guide = gr.Markdown()
        navigate = gr.Button("Open Video tab", size="sm")
        gr.Markdown("Use the dedicated **Video** tab for integrated frame inputs and unrestricted frame-count editing.")
        duration = gr.Number(label="Duration (seconds)", minimum=0.001, value=5, step=.001,
                             info="Uses this legacy slider's range. For longer clips use Video.")
        summary = gr.Markdown()
        config = gr.Textbox(value="", visible=False)
    _panels.append((tab, (group, config, guide)))
    navigate.click(fn=None, js="() => { switch_main_tab('video'); return []; }",
                   inputs=[], outputs=[], queue=False, show_progress="hidden", api_name=False)
    for trigger in (duration.input, duration.submit):
        trigger(_shared_apply, inputs=[config, duration], outputs=[frames, duration, summary],
                queue=False, show_progress="hidden", api_name=False)
    def sync(raw, value):
        spec = _spec(raw)
        return (value / spec[0], _shared_summary(raw, value)) if spec else (gr.skip(), "")
    for control in (config, frames):
        control.change(sync, inputs=[config, frames], outputs=[duration, summary],
                       queue=False, show_progress="hidden", api_name=False)


def build_strength(denoise):
    with gr.Group(elem_id="img2img_edit_strength_workflow") as group:
        gr.Markdown("**Edit strength** — choose a starting point, or adjust Denoising Strength above.")
        with gr.Row(elem_classes=["forge-workflow-actions"]):
            buttons = [(value, gr.Button(label, size="sm")) for label, value in
                       (("Subtle · 0.25", 0.25), ("Restyle · 0.55", 0.55), ("Strong · 0.85", 0.85))]
        gr.Markdown("Lower values preserve more of the source. Instruction-based edit models may need high denoising; use their recommended settings.")
    _panels.append(("image", (group,)))
    for value, button in buttons:
        button.click(lambda value=value: value, outputs=[denoise],
                     queue=False, show_progress="hidden", api_name=False)
    with gr.Group(visible=False, elem_id="img2img_video_motion_workflow") as motion:
        gr.Markdown("**Video denoising** — video models such as Wan generally need full denoising. This shortcut leaves the sampler and other settings unchanged.")
        full_motion = gr.Button("Use full denoising · 1.0", size="sm")
    _panels.append(("video_motion", (motion,)))
    full_motion.click(lambda: 1.0, outputs=[denoise], queue=False, show_progress="hidden", api_name=False)


def register_mask_control(component):
    _panels.append(("mask_control", (component,)))


def bind_inpaint_actions(group, retouch, replace, denoise, fill):
    _panels.append(("image", (group,)))
    for button, strength, content in ((retouch, 0.35, "original"), (replace, 0.85, "latent noise")):
        button.click(lambda strength=strength, content=content: (strength, content),
                     outputs=[denoise, fill], queue=False, show_progress="hidden", api_name=False)


def build_direct_video(frames, fps, *, save_frames):
    try:
        initial_duration = video_duration("ltx2", align_video_frames("ltx2", frames.value), fps.value)
    except ValueError:
        initial_duration = 5.0
    duration = gr.Number(label="Duration (seconds)", minimum=0.001, step=.001,
                         value=initial_duration)
    summary = gr.Markdown()

    def sync(value, rate):
        try:
            seconds = video_duration("ltx2", value, rate)
            return seconds, f"{int(value)} frames · {seconds:.3f} s at {int(rate)} FPS."
        except ValueError as error:
            return gr.skip(), str(error)

    def apply(seconds, rate):
        try:
            value = frames_from_duration("ltx2", seconds, rate)
            save_frames(value)
            actual, message = sync(value, rate)
            return value, actual, message
        except ValueError as error:
            return gr.skip(), gr.skip(), str(error)

    def align(value, rate):
        try:
            value = align_video_frames("ltx2", value)
            save_frames(value)
            actual, message = sync(value, rate)
            return value, actual, message
        except ValueError as error:
            return gr.skip(), gr.skip(), str(error)

    for trigger in (duration.input, duration.submit):
        trigger(apply, inputs=[duration, fps], outputs=[frames, duration, summary],
                queue=False, show_progress="hidden", api_name=False)
    for trigger in (frames.input, frames.submit):
        trigger(align, inputs=[frames, fps], outputs=[frames, duration, summary],
                queue=False, show_progress="hidden", api_name=False)
    for control in (frames, fps):
        control.change(sync, inputs=[frames, fps], outputs=[duration, summary],
                       queue=False, show_progress="hidden", api_name=False)
