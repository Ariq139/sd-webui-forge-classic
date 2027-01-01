"""Unified, preset-aware video generation page. Uses the existing GPU queue."""
import json
import html
from uuid import uuid4

import gradio as gr

from modules.generation.video_workflow import (
    IMAGE_TO_VIDEO, TEXT_TO_VIDEO, align_video_frames, frames_from_duration,
    select_video_inputs, validate_video_frames, video_duration, video_fps, video_geometry,
)

_fields = {}


def preset_components():
    return list(_fields.values())


def preset_updates(architecture, preset_name, checkpoint, defaults, *, preserve_values=False):
    """Hydrate only the browser UI; model selection remains in quicksettings."""
    from modules import shared
    supported = video_geometry(architecture) is not None
    wan, ltx = architecture == "wan", architecture == "ltx2"
    config = json.dumps([architecture, preset_name, checkpoint]) if supported else ""
    info = ("**Wan** · Select the matching T2V or I2V checkpoint. Both endpoints are optional in I2V; at least one is required."
            if wan else "**LTX** · Select a complete compatible Diffusers model. I2V uses a starting image; last-frame conditioning is unavailable."
            if ltx else "Select a Wan or LTX video preset using the global preset and checkpoint selectors.")
    updates = {
        "config": config, "guide": info, "body": gr.update(visible=supported),
        "wan": gr.update(visible=wan), "wan_output": gr.update(visible=wan),
        "ltx": gr.update(visible=ltx),
        "last": gr.update(visible=wan),
    }
    if supported and not preserve_values:
        sampling = defaults.t2i
        fps = int(getattr(shared.opts, "ltx2_fps", 24)) if ltx else 16
        frames = align_video_frames(architecture, sampling.batch_size or (121 if ltx else 81))
        if frames <= video_geometry(architecture)[0]:
            frames = align_video_frames(architecture, fps * 5)
        updates.update(
            width=sampling.width, height=sampling.height, frames=frames,
            fps=gr.update(value=fps, maximum=60 if ltx else None),
            duration=video_duration(architecture, frames, fps),
            steps=sampling.step, cfg=sampling.cfg,
            shift=sampling.shift or 5.0,
            sampler=sampling.sampler, scheduler=sampling.scheduler,
            summary=_summary(architecture, frames, fps),
        )
    return [updates.get(key, gr.skip()) for key in _fields]


def _summary(architecture, frames, fps):
    actual = video_duration(architecture, frames, fps)
    return f"{int(frames)} frames · {actual:.3f} s at {int(fps)} FPS. Frame alignment: {video_geometry(architecture)[1]}n+1."


def _architecture(raw):
    try:
        arch, name, checkpoint = json.loads(raw)
        if video_geometry(arch) is None:
            raise ValueError
        return arch
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Select a supported video preset first.") from None


def _duration_edit(raw, seconds, fps):
    try:
        arch = _architecture(raw)
        frames = frames_from_duration(arch, seconds, fps)
        return frames, video_duration(arch, frames, fps), _summary(arch, frames, fps)
    except ValueError as error:
        return gr.skip(), gr.skip(), str(error)


def _frames_edit(raw, frames, fps):
    try:
        arch = _architecture(raw)
        frames = align_video_frames(arch, frames)
        return frames, video_duration(arch, frames, fps), _summary(arch, frames, fps)
    except ValueError as error:
        return gr.skip(), gr.skip(), str(error)


def _assert_preset(raw):
    from modules import shared, shared_items
    from modules_forge import main_entry
    architecture = _architecture(raw)
    _, name, checkpoint = json.loads(raw)
    current = main_entry.checkpoint_value_for_preset(
        architecture, main_entry.checkpoint_choices(
            architecture, shared_items.list_checkpoint_tiles(shared.opts.sd_checkpoint_dropdown_use_short)))
    if (architecture != shared.opts.forge_preset or name != main_entry.selected_preset_name()
            or checkpoint != current or not current):
        raise ValueError("The active preset or checkpoint changed. Select the desired model again before generating.")
    return architecture


def _source_size(first, last, mode, raw):
    if mode != IMAGE_TO_VIDEO:
        return gr.skip(), gr.skip()
    from modules import images
    try:
        arch = _architecture(raw)
        source = first if first is not None else last if arch == "wan" else None
        if source is None:
            return gr.skip(), gr.skip()
        source = images.fix_image(source)
        multiple = 32 if arch == "ltx2" else 16
        return tuple(max(64, round(side / multiple) * multiple) for side in source.size)
    except ValueError:
        return gr.skip(), gr.skip()


def create_ui():
    from modules import shared, shared_items, sd_samplers, sd_schedulers
    from modules.call_queue import wrap_gradio_gpu_call
    from modules.interface import ui_ltx2_video as ltx
    from modules_forge import main_thread
    from modules_forge.native.native_requests import PageJobOwner
    from modules_forge.native.native_validation import actual_seed
    from modules.generation.video_generation import generate_wan

    _fields.clear()
    opts = shared.opts
    owner = PageJobOwner()
    events = dict(queue=False, show_progress="hidden", api_name=False)

    with gr.Blocks(analytics_enabled=False) as interface:
        session = gr.State(value=lambda: uuid4().hex)
        config = gr.Textbox(value="", visible=False)
        guide = gr.Markdown("Select a Wan or LTX video preset.")
        with gr.Group(visible=False, elem_id="forge_video_controls") as body:
            with gr.Row():
                with gr.Column(scale=2, min_width=280):
                    mode = gr.Radio([TEXT_TO_VIDEO, IMAGE_TO_VIDEO], value=TEXT_TO_VIDEO,
                                    label="Video mode", elem_id="forge_video_mode")
                    with gr.Group(visible=False) as endpoints:
                        gr.Markdown("Add a first frame, a last frame, or both (where supported).")
                        with gr.Row():
                            first = gr.Image(label="First frame", type="pil", sources=["upload", "clipboard"],
                                             height=220, min_width=140, elem_id="forge_video_first")
                            last = gr.Image(label="Last frame (optional)", type="pil", sources=["upload", "clipboard"],
                                            height=220, min_width=140, elem_id="forge_video_last")
                        source_size = gr.Button("Use source size", size="sm")
                    prompt = gr.Textbox(label="Prompt", lines=5, elem_id="forge_video_prompt",
                                        placeholder="Describe the subject, movement, scene and camera direction.")
                    negative = gr.Textbox(label="Negative prompt", lines=3, elem_id="forge_video_negative")
                    with gr.Row():
                        width = gr.Number(label="Width", value=768, minimum=64, step=16, precision=0)
                        height = gr.Number(label="Height", value=512, minimum=64, step=16, precision=0)
                    with gr.Row():
                        duration = gr.Number(label="Duration (seconds)", value=5.0625, minimum=0.001)
                        frames = gr.Number(label="Frames", value=81, minimum=1, precision=0,
                                           info="Aligned to the selected model. No fixed maximum.")
                        fps = gr.Number(label="FPS", value=16, minimum=1, precision=0)
                    summary = gr.Markdown()
                    with gr.Row():
                        steps = gr.Number(label="Steps", value=20, minimum=1, precision=0)
                        cfg = gr.Number(label="CFG", value=3.5, minimum=0)
                        seed = gr.Textbox(label="Seed (-1 = random)", value="-1")

                    with gr.Group(visible=False) as wan_group:
                        with gr.Row():
                            sampler = gr.Dropdown([s.name for s in sd_samplers.visible_samplers()],
                                                  value="Euler", label="Sampler")
                            scheduler = gr.Dropdown([s.label for s in sd_schedulers.schedulers],
                                                    value="Simple", label="Scheduler")
                            shift = gr.Number(label="Shift", value=5, minimum=0)
                        with gr.Accordion("Wan conditioning and refiner", open=False):
                            denoise = gr.Slider(label="I2V denoising strength", minimum=0, maximum=1, step=.01, value=1,
                                                info="Applies when a first frame is present; 1.0 is recommended.")
                            def refiner_choices():
                                return ["None", *shared_items.list_checkpoint_tiles(opts.sd_checkpoint_dropdown_use_short)]
                            refiner = gr.Dropdown(choices=refiner_choices(), value="None", label="Refiner / low-noise checkpoint")
                            refresh_refiner = gr.Button("Refresh refiner list", size="sm")
                            refresh_refiner.click(lambda value: gr.update(choices=(choices := refiner_choices()),
                                                    value=value if value in choices else "None"), inputs=[refiner], outputs=[refiner], **events)
                            switch_at = gr.Slider(label="Refiner switch", minimum=0, maximum=1, step=.025, value=.875,
                                                  info="Uses the existing Refiner switch convention from Settings.")
                            refiner_cfg = gr.Number(label="Refiner CFG (0 = inherit)", value=0, minimum=0, maximum=24)
                            gr.Markdown("LoRA prompt syntax uses native extra networks. Other image-tab scripts are not automatically enabled here.")
                    with gr.Group(visible=False) as ltx_group:
                        with gr.Accordion("LTX performance and memory", open=False):
                            offload = gr.Radio(ltx.OFFLOAD_CHOICES, value=ltx._option("ltx2_offload", "model"), label="CPU offload")
                            attention = gr.Dropdown(ltx.ATTENTION_BACKEND_CHOICES, value=ltx._option("ltx2_attention_backend", "automatic"), label="Attention backend")
                            precision = gr.Radio(["automatic", "bfloat16", "float16"], value=ltx._option("ltx2_precision", "automatic"), label="Precision")
                            auto_tile = gr.Checkbox(value=ltx._auto_vae_tiling_value(), label="Automatic VAE tiling")
                            tile = gr.Checkbox(value=ltx._option("ltx2_tile_vae", True), interactive=not ltx._auto_vae_tiling_value(), label="Force VAE tiling")
                            auto_tile.change(lambda value: gr.update(interactive=not value), inputs=[auto_tile], outputs=[tile], **events)
                            prompt_cache = gr.Checkbox(value=ltx._option("ltx2_prompt_cache", True), label="Prompt cache")
                            compile_enabled = gr.Checkbox(value=ltx._option("ltx2_compile", False), label="Compile denoiser")
                        with gr.Accordion("LTX workflow and audio", open=False):
                            workflow = gr.Dropdown(ltx.native_recipes.LTX_MODES, value=ltx._option("ltx2_workflow", "Full"),
                                                   label="Workflow", info="Two-stage workflows double the base resolution; use a matching checkpoint.")
                            quantization = gr.Dropdown(ltx.native_recipes.QUANTIZATION_MODES, value=ltx._option("ltx2_quantization", "Checkpoint"), label="Native quantization")
                            upsampler = gr.Textbox(value=ltx._option("ltx2_upsampler_path", ""), label="Local latent upsampler")
                            refine_lora = gr.Textbox(value=ltx._option("ltx2_refine_lora", ""), label="Refinement LoRA")
                            include_audio = gr.Checkbox(value=ltx._option("ltx2_include_audio", True), label="Include generated audio")
                            with gr.Row():
                                stg = gr.Number(value=ltx._option("ltx2_stg", 1.0), minimum=0, label="Video STG")
                                modality = gr.Number(value=ltx._option("ltx2_modality", 3.0), minimum=0, label="Video modality")
                                rescale = gr.Number(value=ltx._option("ltx2_guidance_rescale", .7), minimum=0, maximum=1, label="Guidance rescale")
                            with gr.Row():
                                audio_cfg = gr.Number(value=ltx._option("ltx2_audio_guidance", 7.0), minimum=0, label="Audio CFG")
                                audio_stg = gr.Number(value=ltx._option("ltx2_audio_stg", 1.0), minimum=0, label="Audio STG")
                                audio_modality = gr.Number(value=ltx._option("ltx2_audio_modality", 3.0), minimum=0, label="Audio modality")
                            blocks = gr.Textbox(value=ltx._option("ltx2_guidance_blocks", "28"), label="Spatio-temporal guidance blocks")
                            cross = gr.Dropdown(["Automatic", "LTX-2.3", "LTX-2.0"], value=ltx._option("ltx2_cross_timestep_mode", "Automatic"), label="Cross timestep mode")
                    with gr.Accordion("Output", open=False):
                        gr.Markdown("Videos are saved using the existing output-directory settings. LTX exports MP4 with optional audio.")
                        with gr.Group(visible=False) as wan_output:
                            save_frames = gr.Checkbox(value=opts.video_save_frames, label="Save individual frames",
                                                      info="Also requires image saving to be enabled in Settings.")
                            with gr.Row():
                                container = gr.Radio(["mp4", "mkv"], value=opts.video_container, label="Container")
                                crf = gr.Number(value=opts.video_crf, minimum=0, maximum=51, precision=0, label="CRF")
                            with gr.Row():
                                encoding = gr.Dropdown(["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"],
                                                       value=opts.video_preset, label="Encoding preset")
                                profile = gr.Dropdown(["baseline", "main", "high"], value=opts.video_profile, label="Profile")
                    gr.Markdown("Wan uses the global model, VAE, text encoder and VRAM settings. Long clips may require substantially more memory.")
                with gr.Column(scale=2, min_width=280):
                    generate = gr.Button("Generate video", variant="primary", elem_id="forge_video_generate")
                    interrupt = gr.Button("Interrupt", variant="stop")
                    player = gr.Video(label="Generated video", autoplay=opts.video_player_auto,
                                      include_audio=True, elem_id="forge_video_player")
                    status = gr.HTML(elem_id="forge_video_status")
                    gr.Markdown("The last completed clip stays visible if a later request fails or is interrupted.")

        _fields.update(config=config, guide=guide, body=body, wan=wan_group, ltx=ltx_group,
                       wan_output=wan_output, last=last, width=width, height=height, frames=frames,
                       fps=fps, duration=duration, steps=steps, cfg=cfg, shift=shift,
                       sampler=sampler, scheduler=scheduler, summary=summary)
        mode.change(lambda value: gr.update(visible=value == IMAGE_TO_VIDEO),
                    inputs=[mode], outputs=[endpoints], **events)
        source_size.click(_source_size, inputs=[first, last, mode, config], outputs=[width, height], **events)
        duration.input(_duration_edit, inputs=[config, duration, fps], outputs=[frames, duration, summary], **events)
        frames.input(_frames_edit, inputs=[config, frames, fps], outputs=[frames, duration, summary], **events)
        fps.input(_frames_edit, inputs=[config, frames, fps], outputs=[frames, duration, summary], **events)

        core = [mode, first, last, prompt, negative, width, height, frames, fps, steps, cfg, seed]
        wan_controls = [shift, sampler, scheduler, denoise, refiner, switch_at, refiner_cfg,
                        save_frames, container, crf, encoding, profile]
        ltx_controls = [offload, attention, precision, auto_tile, tile, prompt_cache, compile_enabled,
                        stg, modality, audio_cfg, audio_stg, audio_modality, rescale, blocks,
                        include_audio, cross, workflow, quantization, upsampler, refine_lora]

        def run_page(session_id, raw, *values):
            architecture = _assert_preset(raw)
            (mode, first, last, prompt, negative, width, height, frames, fps, steps, cfg, seed) = values[:len(core)]
            # Last input is hidden for LTX; ignore stale Wan images on model switch.
            if architecture == "ltx2":
                last = None
            first, last = select_video_inputs(architecture, mode, first, last)
            frames = validate_video_frames(architecture, frames)
            fps = video_fps(architecture, fps)
            seed = actual_seed(seed)
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Enter a video prompt.")
            wan_values = values[len(core):len(core) + len(wan_controls)]
            ltx_values = values[len(core) + len(wan_controls):]

            def work():
                # Run only on the serialized model worker; no UI callback
                # can inject references into another request.
                _assert_preset(raw)
                if architecture == "wan":
                    keys = ("shift", "sampler", "scheduler", "denoising", "refiner", "switch_at",
                            "refiner_cfg", "save_frames", "container", "crf", "preset", "profile")
                    return generate_wan(mode=mode, first=first, last=last, prompt=prompt,
                                        negative_prompt=negative, width=width, height=height,
                                        frames=frames, fps=fps, steps=steps, cfg=cfg, seed=seed,
                                        **dict(zip(keys, wan_values)))
                (offload, attention, precision, auto_tile, tile, prompt_cache, compile_enabled,
                 stg, modality, audio_cfg, audio_stg, audio_modality, rescale, blocks,
                 include_audio, cross, workflow, quantization, upsampler, refine_lora) = ltx_values
                return ltx.generate(ltx._model_path(), ltx._prunavaed_value() or "",
                                    offload, attention, precision, auto_tile, tile, prompt_cache, compile_enabled,
                                    prompt, negative, first, width, height, frames, fps, steps, cfg,
                                    stg, modality, audio_cfg, audio_stg, audio_modality, rescale, blocks,
                                    seed, include_audio, cross, workflow, quantization, upsampler, refine_lora)

            with owner.active(session_id):
                result = main_thread.run_and_wait_result(work)
                if result is None:
                    raise RuntimeError("Video generation failed.")
                path, message = result
                return path or gr.skip(), "<p>" + html.escape(str(message)).replace("\n", "<br>") + "</p>"

        # Main entry owns selection; the shared worker owns generation.
        wrapped = wrap_gradio_gpu_call(run_page, extra_outputs=[gr.skip()])
        generate.click(wrapped, inputs=[session, config, *core, *wan_controls, *ltx_controls],
                       outputs=[player, status], api_name=False)
        interrupt.click(lambda token: owner.interrupt(token, shared.state.interrupt),
                        inputs=[session], outputs=[], **events)
    return interface
