"""Unified, preset-aware video generation page. Uses the existing GPU queue."""
import json
import html
import os
import re
from uuid import uuid4

import gradio as gr

from modules.generation.video_workflow import (
    IMAGE_TO_VIDEO, TEXT_TO_VIDEO, align_video_frames, frames_from_duration,
    select_video_inputs, validate_video_frames, video_duration, video_fps, video_geometry,
    video_profile, video_default_fps, aligned_video_size, video_setting_preset,
    VIDEO_SETTING_PRESETS,
)

_fields = {}


def reset():
    _fields.clear()


def preset_components():
    return list(_fields.values())


def preset_updates(architecture, preset_name, checkpoint, defaults, *, preserve_values=False):
    """Hydrate only the browser UI; model selection remains in quicksettings."""
    if not _fields:
        return []
    from modules import shared
    profile = video_profile(architecture)
    adapter = profile.adapter if profile is not None else None
    wan, ltx = adapter == "wan", adapter == "ltx2"
    supported = wan or ltx
    config = json.dumps([architecture, preset_name, checkpoint]) if supported else ""
    info = ("**Wan** · Use a matching T2V or I2V checkpoint. I2V requires at least one endpoint. FPS sets playback speed."
            if wan else "**LTX** · Use a complete compatible Diffusers model. I2V uses a first frame. FPS controls generation and playback."
            if ltx else "Select a Wan or LTX video preset using the global preset and checkpoint selectors.")
    updates = {
        "config": config, "guide": info, "body": gr.update(visible=supported),
        "wan": gr.update(visible=wan), "wan_output": gr.update(visible=wan),
        "ltx": gr.update(visible=ltx),
        "last": gr.update(visible=supported and profile.last_frame),
    }
    if supported and not preserve_values:
        sampling = defaults.t2i
        try:
            fps = video_fps(architecture, video_default_fps(architecture, shared.opts))
        except ValueError:
            fps = profile.default_fps
        try:
            frames = align_video_frames(architecture, sampling.batch_size or profile.default_frames)
        except ValueError:
            frames = align_video_frames(architecture, fps * 5)
        if frames <= video_geometry(architecture)[0]:
            frames = align_video_frames(architecture, fps * 5)
        updates.update(
            width=gr.update(value=sampling.width, step=profile.resolution_multiple),
            height=gr.update(value=sampling.height, step=profile.resolution_multiple), frames=frames,
            fps=fps,
            duration=video_duration(architecture, frames, fps),
            steps=sampling.step, cfg=sampling.cfg,
            shift=sampling.shift or 5.0,
            sampler=sampling.sampler, scheduler=sampling.scheduler,
            summary=_summary(architecture, frames, fps),
        )
    return [updates.get(key, gr.skip()) for key in _fields]


def _summary(architecture, frames, fps):
    actual = video_duration(architecture, frames, fps)
    minimum, step = video_geometry(architecture)
    return f"{int(frames)} frames · {actual:.3f} s at {int(fps)} FPS. Frame alignment: {minimum}+{step}n."


def _architecture(raw):
    try:
        arch, name, checkpoint = json.loads(raw)
        profile = video_profile(arch)
        if profile is None or profile.adapter not in ("wan", "ltx2"):
            raise ValueError
        return arch
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Select a supported video preset first.") from None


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


def _history_entries(raw):
    from modules.interface.ui_result_recovery import recover_video
    try:
        tokens = json.loads(raw) if isinstance(raw, str) and len(raw) <= 4096 else []
    except (ValueError, TypeError):
        tokens = []
    if not isinstance(tokens, list):
        return []
    entries = []
    for token in dict.fromkeys(value for value in tokens[:32]
                               if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value)):
        path = recover_video(token)
        if path is not None:
            entries.append((token, path))
    return entries


def _history_update(entries):
    return gr.update(choices=[(os.path.basename(path), token) for token, path in entries],
                     value=entries[0][0] if entries else None)


def _apply_settings_preset(name, raw, width, height, frames, fps):
    if name not in VIDEO_SETTING_PRESETS:
        return (gr.skip(),) * 7
    try:
        architecture = _architecture(raw)
        seconds = video_duration(architecture, align_video_frames(architecture, frames), fps)
        width, height, frames, fps, duration = video_setting_preset(
            architecture, name, width, height, seconds)
    except (TypeError, ValueError, OverflowError) as error:
        raise gr.Error(str(error)) from None
    # The selector is an action; the actual dimensions/FPS are the saved
    # settings. The user can apply the same preset again after manual edits.
    return width, height, frames, fps, duration, _summary(architecture, frames, fps), gr.update(value="Custom")


def _source_size(first, last, mode, raw):
    if mode != IMAGE_TO_VIDEO:
        return gr.skip(), gr.skip()
    from modules import images
    try:
        arch = _architecture(raw)
        profile = video_profile(arch)
        source = first if first is not None else last if profile.last_frame else None
        if source is None:
            return gr.skip(), gr.skip()
        source = images.fix_image(source)
        multiple = profile.resolution_multiple
        return tuple(max(64, round(side / multiple) * multiple) for side in source.size)
    except ValueError:
        return gr.skip(), gr.skip()


def create_ui():
    from modules import shared, shared_items, sd_samplers, sd_schedulers
    from modules.call_queue import wrap_gradio_gpu_call
    from modules.ui_components import FormRow, ResizeHandleRow, ToolButton
    from modules.interface import ui_ltx2_video as ltx
    from modules_forge import main_entry, main_thread
    from modules_forge.native.native_requests import PageJobOwner
    from modules_forge.native.native_validation import actual_seed
    from modules.generation.video_generation import generate_wan

    _fields.clear()
    opts = shared.opts
    owner = PageJobOwner()
    events = dict(queue=False, show_progress="hidden", api_name=False)

    with gr.Blocks(analytics_enabled=False, elem_id="forge_video_page") as interface:
        session = gr.State(value=lambda: uuid4().hex)
        config = gr.Textbox(value="", visible=False)
        basis = gr.Textbox(value="frames", visible=False)
        # Keep only opaque server-issued receipts in the browser. Never
        # restore raw paths or media payloads from a workspace draft.
        history_refs = gr.Textbox(value="[]", elem_id="forge_video_history_refs",
                                  elem_classes=["forge-workspace-hidden"])
        history_refs.do_not_save_to_config = True
        guide = gr.Markdown("Select a video preset and checkpoint above.", elem_classes=["forge-video-guide"])
        with gr.Group(visible=False, elem_id="forge_video_controls") as body:
            with ResizeHandleRow(equal_height=False, elem_id="forge_video_split"):
                with gr.Column(scale=1, min_width=280, variant="compact", elem_id="forge_video_settings"):
                    with gr.Group(elem_classes=["forge-video-section"]):
                        with FormRow(variant="compact"):
                            mode = gr.Radio([TEXT_TO_VIDEO, IMAGE_TO_VIDEO], value=TEXT_TO_VIDEO,
                                            label="Mode", elem_id="forge_video_mode")
                            clear_prompts = ToolButton(value="\U0001f5d1", tooltip="Clear positive and negative prompts", elem_id="forge_video_clear_prompts")
                        with gr.Row(elem_classes=["prompt-row"]):
                            prompt = gr.Textbox(label="Prompt", lines=4, max_lines=12,
                                                elem_classes=["prompt"], elem_id="forge_video_prompt",
                                                placeholder="Describe the subject, movement, scene and camera direction.")
                        with gr.Row(elem_classes=["prompt-row"]):
                            negative = gr.Textbox(label="Negative prompt", lines=2, max_lines=8,
                                                  elem_classes=["prompt"], elem_id="forge_video_negative",
                                                  placeholder="What to avoid (when supported by the model).")
                        with gr.Group(visible=False, elem_classes=["forge-video-endpoints"]) as endpoints:
                            with FormRow(variant="compact"):
                                first = gr.Image(label="First frame", type="pil", sources=["upload", "clipboard"],
                                                 height=180, min_width=140, format="png", elem_id="forge_video_first")
                                last = gr.Image(label="Last frame (optional)", type="pil", sources=["upload", "clipboard"],
                                                height=180, min_width=140, format="png", elem_id="forge_video_last")
                            source_size = gr.Button("Use source size", size="sm",
                                                    tooltip="Match the source image to the selected model's resolution alignment.")
                    with gr.Group(elem_classes=["forge-video-section"]):
                        gr.Markdown("**Resolution & length**", elem_classes=["forge-section-title"])
                        settings_preset = gr.Dropdown(choices=["Custom", *VIDEO_SETTING_PRESETS], value="Custom",
                                                      label="Apply video preset", interactive=True,
                                                      info="Approximate 16:9 base resolution and FPS; keeps clip duration and portrait/landscape orientation. Dimensions and frames align to the model. LTX 2x workflows double the base size.")
                        settings_preset.do_not_save_to_config = True
                        with FormRow(variant="compact"):
                            width = gr.Number(label="Width", value=768, minimum=64, step=16, precision=0)
                            height = gr.Number(label="Height", value=512, minimum=64, step=16, precision=0)
                            swap_size = ToolButton(value="\u21c4", tooltip="Swap width and height", elem_id="forge_video_swap_size")
                        with FormRow(variant="compact"):
                            duration = gr.Number(label="Duration (seconds)", value=5.0625, minimum=0.001,
                                                 step=.001, elem_id="forge_video_duration")
                            frames = gr.Number(label="Frames", value=81, minimum=1, precision=0,
                                               elem_id="forge_video_frames")
                            fps = gr.Number(label="FPS", value=16, minimum=1, precision=0, elem_id="forge_video_fps")
                        summary = gr.Markdown(elem_id="forge_video_summary", elem_classes=["forge-video-summary"])
                    with gr.Group(elem_classes=["forge-video-section"]):
                        gr.Markdown("**Sampling**", elem_classes=["forge-section-title"])
                        with FormRow(variant="compact"):
                            steps = gr.Number(label="Steps", value=20, minimum=1, precision=0)
                            cfg = gr.Number(label="CFG", value=3.5, minimum=0)
                        with FormRow(variant="compact"):
                            seed = gr.Textbox(label="Seed (-1 = random)", value="-1")
                            random_seed = ToolButton(value="\U0001f3b2", tooltip="Use a random seed", elem_id="forge_video_random_seed")

                    with gr.Group(visible=False, elem_classes=["forge-video-section"]) as wan_group:
                        with FormRow(variant="compact"):
                            sampler = gr.Dropdown([s.name for s in sd_samplers.visible_samplers()],
                                                  value="Euler", label="Sampler")
                            scheduler = gr.Dropdown([s.label for s in sd_schedulers.schedulers],
                                                    value="Simple", label="Scheduler")
                            shift = gr.Number(label="Shift", value=5, minimum=0)
                        with gr.Accordion("Conditioning & refiner", open=False):
                            denoise = gr.Slider(label="I2V denoising strength", minimum=0, maximum=1, step=.01, value=1,
                                                info="Applies when a first frame is present; 1.0 is recommended.")
                            def refiner_choices():
                                return ["None", *shared_items.list_checkpoint_tiles(opts.sd_checkpoint_dropdown_use_short)]
                            with FormRow(variant="compact"):
                                refiner = gr.Dropdown(choices=refiner_choices(), value="None", label="Refiner / low-noise checkpoint")
                                refresh_refiner = ToolButton(value="\U0001f504", tooltip="Refresh refiner list")
                            def refresh_refiners(value):
                                choices = refiner_choices()
                                return gr.update(choices=choices, value=value if value in choices else "None")
                            refresh_refiner.click(refresh_refiners, inputs=[refiner], outputs=[refiner], **events)
                            main_entry.on_refresh_checkpoint(refresh_refiners, inputs=[refiner], outputs=[refiner])
                            switch_at = gr.Slider(label="Refiner switch", minimum=0, maximum=1, step=.025, value=.875,
                                                  info="Switch point follows the existing sigma/step setting.")
                            refiner_cfg = gr.Number(label="Refiner CFG (0 = inherit)", value=0, minimum=0, maximum=24)
                            gr.Markdown("Native LoRA prompt tags are supported. Image-tab scripts are not run here.", elem_classes=["forge-video-note"])
                    with gr.Group(visible=False, elem_classes=["forge-video-section"]) as ltx_group:
                        with gr.Accordion("Performance & memory", open=False):
                            offload = gr.Radio(ltx.LTX_OFFLOAD_CHOICES, value=ltx._option("ltx2_offload", "automatic"), label="CPU offload")
                            attention = gr.Dropdown(ltx.ATTENTION_BACKEND_CHOICES, value=ltx._option("ltx2_attention_backend", "automatic"), label="Attention backend")
                            precision = gr.Radio(["automatic", "bfloat16", "float16"], value=ltx._option("ltx2_precision", "automatic"), label="Precision")
                            auto_tile = gr.Checkbox(value=ltx._auto_vae_tiling_value(), label="Automatic VAE tiling")
                            tile = gr.Checkbox(value=ltx._option("ltx2_tile_vae", True), interactive=not ltx._auto_vae_tiling_value(), label="Force VAE tiling")
                            auto_tile.change(lambda value: gr.update(interactive=not value), inputs=[auto_tile], outputs=[tile], **events)
                            prompt_cache = gr.Checkbox(value=ltx._option("ltx2_prompt_cache", True), label="Prompt cache")
                            compile_enabled = gr.Checkbox(value=ltx._option("ltx2_compile", False), label="Compile denoiser")
                        with gr.Accordion("Workflow & audio", open=False):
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
                    with gr.Accordion("Export", open=False):
                        gr.Markdown("Uses your configured output folder. LTX exports MP4 with optional audio.", elem_classes=["forge-video-note"])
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
                    with gr.Accordion("Progressive generation & resume", open=False):
                        progressive = gr.Checkbox(label="Progressive video (experimental)", value=False,
                                                  info="Generate in bounded sections. Wan requires I2V. Section seams and drift are possible.")
                        section_frames = gr.Number(label="Frames per section (including shared endpoint)", value=33, minimum=5, precision=0, interactive=False,
                                                   info="Includes the shared endpoint. Total clip length is unchanged.")
                        job_identifier = gr.Textbox(label="Saved job ID", value=lambda: uuid4().hex,
                                                   elem_id="forge_video_progressive_job",
                                                   info="Keep this ID to resume with the original settings and source images.")
                        with gr.Row(elem_classes=["forge-workflow-actions"]):
                            new_job = gr.Button("New ID", size="sm", tooltip="Create a new job identifier")
                            resume_job = gr.Button("Resume", size="sm", elem_id="forge_video_resume",
                                                   tooltip="Resume the saved job using its original settings")
                            discard = gr.Button("Discard", size="sm", tooltip="Delete saved section history, not completed videos")
                        gr.Markdown("Select the original model before resuming. Discard removes scratch data only. LTX section audio may contain discontinuities.", elem_classes=["forge-video-note"])
                with gr.Column(scale=1, min_width=280, variant="compact", elem_id="forge_video_results"):
                    with gr.Row(elem_id="forge_video_generate_box", elem_classes=["forge-video-actions"]):
                        generate = gr.Button("Generate", variant="primary", elem_id="forge_video_generate", scale=3)
                        interrupt = gr.Button("Interrupt", variant="stop", elem_id="forge_video_interrupt", scale=1,
                                              tooltip="Interrupt this video job")
                    with gr.Group(elem_classes=["forge-video-preview"]):
                        player = gr.Video(label="Generated video", autoplay=opts.video_player_auto,
                                          include_audio=True, elem_id="forge_video_player")
                        status = gr.HTML(value="<p>Ready to generate.</p>", elem_id="forge_video_status")
                        with FormRow(variant="compact"):
                            # Nonce-guarded browser restoration updates choices locally.
                            # The Python replay callback validates receipt membership
                            # and file identity instead of trusting the dropdown schema.
                            history = gr.Dropdown(label="Completed clips", choices=[], interactive=True,
                                                  allow_custom_value=True,
                                                  info="Workspace history while recovery receipts remain valid.")
                            play_history = gr.Button("Play", size="sm", tooltip="Open the selected saved clip")
                        history.do_not_save_to_config = True
                    gr.Markdown("The last completed clip stays visible on interruption or failure. Source images are not stored in browser workspaces.",
                                elem_classes=["forge-video-note"], elem_id="forge_video_workspace_anchor")

        _fields.update(config=config, guide=guide, body=body, wan=wan_group, ltx=ltx_group,
                       wan_output=wan_output, last=last, width=width, height=height, frames=frames,
                       fps=fps, duration=duration, steps=steps, cfg=cfg, shift=shift,
                       sampler=sampler, scheduler=scheduler, summary=summary)
        clear_prompts.click(lambda: ("", ""), outputs=[prompt, negative], **events)
        swap_size.click(lambda w, h: (h, w), inputs=[width, height], outputs=[width, height], **events)
        random_seed.click(lambda: "-1", outputs=[seed], **events)
        progressive.change(lambda enabled: gr.update(interactive=enabled), inputs=[progressive], outputs=[section_frames], **events)
        mode.change(lambda value: gr.update(visible=value == IMAGE_TO_VIDEO),
                    inputs=[mode], outputs=[endpoints], **events)
        source_size.click(_source_size, inputs=[first, last, mode, config], outputs=[width, height], **events)
        settings_preset.input(_apply_settings_preset, inputs=[settings_preset, config, width, height, frames, fps],
                              outputs=[width, height, frames, fps, duration, summary, settings_preset], **events)
        length_inputs = [config, frames, duration, fps]
        for control, authority in ((duration, "duration"), (frames, "frames"), (fps, "frames")):
            control.input(fn=None, js=f"(raw, f, d, fps) => forgeVideoLengthInput(raw, f, d, fps, {json.dumps(authority)})",
                          inputs=length_inputs, outputs=[frames if authority == "duration" else duration, summary], **events)
            control.submit(fn=None, js=f"(raw, f, d, fps) => forgeVideoLengthCommit(raw, f, d, fps, {json.dumps(authority)})",
                    inputs=length_inputs, outputs=[frames, duration, summary], **events)

        def play_completed(token, raw):
            path = next((path for key, path in _history_entries(raw) if key == token), None)
            if path is None:
                gr.Warning("This clip's recovery receipt expired or the saved file changed. Check your output folder.")
                return gr.skip()
            return path
        history.input(play_completed, inputs=[history, history_refs], outputs=[player], **events)
        play_history.click(play_completed, inputs=[history, history_refs], outputs=[player], **events)

        core = [mode, first, last, prompt, negative, width, height, frames, fps, steps, cfg, seed]
        wan_controls = [shift, sampler, scheduler, denoise, refiner, switch_at, refiner_cfg,
                        save_frames, container, crf, encoding, profile]
        ltx_controls = [offload, attention, precision, auto_tile, tile, prompt_cache, compile_enabled,
                        stg, modality, audio_cfg, audio_stg, audio_modality, rescale, blocks,
                        include_audio, cross, workflow, quantization, upsampler, refine_lora]

        def result_updates(result, refs, identifier=None):
            if result is None:
                message = main_thread.last_exception or "Video generation failed."
                if identifier:
                    message += f" | Saved job ID: {identifier} (resume if a checkpoint exists)"
                result = None, message
            path, message = result
            status_html = "<p>" + html.escape(str(message)).replace("\n", "<br>") + "</p>"
            if not path:
                return gr.skip(), gr.skip(), gr.skip(), status_html
            from modules.interface.ui_result_recovery import remember_video, recovery_ttl
            token = remember_video(path, ttl=recovery_ttl(opts.forge_recovery_minutes))
            entries = [(key, value) for key, value in _history_entries(refs) if value != os.path.realpath(path)]
            if token is not None:
                entries.insert(0, (token, os.path.realpath(path)))
            entries = entries[:32]
            return path, _history_update(entries), json.dumps([key for key, _ in entries]), status_html

        def run_page(session_id, raw, authority, seconds, refs, progressive_mode, section_size, identifier, *values):
            if raw == "forge-workspace-no-submit" or session_id == "forge-workspace-no-submit":
                return (gr.skip(),) * 4
            architecture = _assert_preset(raw)
            (mode, first, last, prompt, negative, width, height, frames, fps, steps, cfg, seed) = values[:len(core)]
            profile = video_profile(architecture)
            adapter = profile.adapter
            # Ignore stale hidden endpoints when switching video adapters.
            if not profile.last_frame:
                last = None
            first, last = select_video_inputs(architecture, mode, first, last)
            fps = video_fps(architecture, fps)
            frames = (frames_from_duration(architecture, seconds, fps) if authority == "duration"
                      else align_video_frames(architecture, frames))
            frames = validate_video_frames(architecture, frames)
            seed = actual_seed(seed)
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Enter a video prompt.")
            wan_values = values[len(core):len(core) + len(wan_controls)]
            ltx_values = values[len(core) + len(wan_controls):]
            new = None
            if progressive_mode:
                from modules.video.progressive.plan import VideoRequest
                from modules.video.progressive.resume import job_id
                from modules.video.progressive.continuation import continuation_policy
                from modules_forge.native.native_requests import positive_integer
                identifier = job_id(identifier)
                section_size = positive_integer(section_size, "Section frames")
                width, height = positive_integer(width, "Width"), positive_integer(height, "Height")
                if profile.progressive_overlap != 1:
                    raise ValueError("This video adapter has no audited progressive continuation.")
                multiple = profile.resolution_multiple
                if min(width, height) < 64 or width % multiple or height % multiple:
                    raise ValueError(f"Dimensions must be at least 64 and divisible by {multiple}.")
                if adapter == "wan":
                    if profile.progressive_requires_endpoint and mode != IMAGE_TO_VIDEO:
                        raise ValueError("Wan progressive generation requires an I2V checkpoint and endpoint image(s).")
                    keys = ("shift", "sampler", "scheduler", "denoising", "refiner", "switch_at",
                            "refiner_cfg", "save_frames", "container", "crf", "preset", "profile")
                    settings = dict(zip(keys, wan_values))
                    if settings["save_frames"]:
                        raise ValueError("Disable individual frame saving for progressive generation.")
                    settings.update(prompt=prompt, negative_prompt=negative, width=width, height=height,
                                    fps=fps, steps=steps, cfg=cfg)
                    request = VideoRequest(frames, width, height, fps, seed)
                    continuation_policy(request, section_size, profile.step, backward=first is None)
                elif adapter == "ltx2":
                    keys = ("offload", "attention_backend", "precision", "auto_vae_tiling", "tile_vae", "prompt_cache",
                            "compile_enabled", "stg", "modality", "audio_guidance", "audio_stg", "audio_modality",
                            "guidance_rescale", "guidance_blocks", "include_audio", "cross_timestep_mode", "workflow",
                            "quantization", "upsampler_path", "refine_lora")
                    settings = dict(zip(keys, ltx_values))
                    settings.update(model_path=ltx._model_path(), prunavaed_path=ltx._prunavaed_value() or "",
                                    prompt=prompt, negative_prompt=negative, width=width, height=height,
                                    fps=fps, steps=steps, guidance=cfg)
                    scale = 2 if settings["workflow"].endswith("2x") else 1
                    request = VideoRequest(frames, width*scale, height*scale, fps, seed)
                    continuation_policy(request, section_size, profile.step)
                else:
                    raise ValueError("Unsupported progressive video adapter.")
                new = (architecture, settings, request, section_size, first, last)

            def work():
                # Run only on the serialized model worker; no UI callback
                # can inject references into another request.
                _assert_preset(raw)
                if new is not None:
                    from modules.video.progressive.jobs import run_job
                    return run_job(identifier, raw, new=new)
                if adapter == "wan":
                    keys = ("shift", "sampler", "scheduler", "denoising", "refiner", "switch_at",
                            "refiner_cfg", "save_frames", "container", "crf", "preset", "profile")
                    return generate_wan(mode=mode, first=first, last=last, prompt=prompt,
                                        negative_prompt=negative, width=width, height=height,
                                        frames=frames, fps=fps, steps=steps, cfg=cfg, seed=seed,
                                        **dict(zip(keys, wan_values)))
                if adapter != "ltx2":
                    raise ValueError("Unsupported video adapter.")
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
                return result_updates(result, refs, identifier if new is not None else None)

        def resume_page(session_id, raw, identifier, refs):
            if raw == "forge-workspace-no-submit" or session_id == "forge-workspace-no-submit":
                return (gr.skip(),) * 4
            _assert_preset(raw)
            from modules.video.progressive.resume import job_id
            identifier = job_id(identifier)
            def work():
                _assert_preset(raw)
                from modules.video.progressive.jobs import run_job
                return run_job(identifier, raw)
            with owner.active(session_id):
                return result_updates(main_thread.run_and_wait_result(work), refs, identifier)

        def discard_checkpoint(identifier):
            if not identifier:
                return gr.skip()
            from modules.video.progressive.jobs import discard_job
            try:
                return "<p>" + html.escape(discard_job(identifier)) + "</p>"
            except (ValueError, OSError, RuntimeError) as error:
                return "<p>" + html.escape(str(error)) + "</p>"

        new_job.click(lambda: uuid4().hex, outputs=[job_identifier], **events)
        resume_job.click(wrap_gradio_gpu_call(resume_page, extra_outputs=[gr.skip(), gr.skip(), gr.skip()]),
                         inputs=[session, config, job_identifier, history_refs],
                         outputs=[player, history, history_refs, status], js="(...args) => forgeVideoResumeArgs(args.slice(0, 4))",
                         api_name=False)
        discard.click(discard_checkpoint, inputs=[job_identifier], outputs=[status],
                      js="(id) => [id && confirm('Discard the saved request and all section history? Completed movies will not be deleted.') ? id : '']",
                      **events)

        # Main entry owns selection; the shared worker owns generation.
        wrapped = wrap_gradio_gpu_call(run_page, extra_outputs=[gr.skip(), gr.skip(), gr.skip()])
        inputs = [session, config, basis, duration, history_refs, progressive, section_frames, job_identifier,
                  *core, *wan_controls, *ltx_controls]

        # Paths (upsampler/LoRA), source images, global model selection and
        # file outputs are not draft fields. Stable keys don't depend on
        # label wording or Gradio's component IDs.
        from modules.interface.ui_workspace import register_workspace
        video_fields = {
            "mode": mode, "prompt": prompt, "negative": negative, "width": width, "height": height,
            "frames": frames, "duration": duration, "fps": fps, "basis": basis,
            "steps": steps, "cfg": cfg, "seed": seed,
            "shift": shift, "sampler": sampler, "scheduler": scheduler, "denoise": denoise,
            "refiner": refiner, "switch_at": switch_at, "refiner_cfg": refiner_cfg,
            "save_frames": save_frames, "container": container, "crf": crf, "encoding": encoding,
            "profile": profile, "offload": offload, "attention": attention, "precision": precision,
            "auto_tile": auto_tile, "tile": tile, "prompt_cache": prompt_cache, "compile": compile_enabled,
            "stg": stg, "modality": modality, "audio_cfg": audio_cfg, "audio_stg": audio_stg,
            "audio_modality": audio_modality, "rescale": rescale, "blocks": blocks,
            "include_audio": include_audio, "cross": cross, "workflow": workflow, "quantization": quantization,
            "progressive": progressive, "section_frames": section_frames, "progressive_job": job_identifier,
            "history_refs": history_refs,
        }
        video_fields = {"forge_video_" + key: component for key, component in video_fields.items()}

        def prepare_workspace(restored, raw, current_mode, w, h, count, seconds, rate,
                              progressive_enabled, automatic_tile, section_size):
            architecture = _architecture(raw)
            profile = video_profile(architecture)

            def effective(name, default):
                value = restored["forge_video_" + name]
                return default if isinstance(value, dict) else value

            def put(name, value):
                restored["forge_video_" + name] = value

            def fallback(fn, value, default):
                try:
                    return fn(value)
                except (TypeError, ValueError, OverflowError):
                    return fn(default)

            w, h = effective("width", w), effective("height", h)
            try:
                w, h = aligned_video_size(architecture, w, h)
            except (TypeError, ValueError, OverflowError):
                w, h = aligned_video_size(architecture, 768, 512)
            count = fallback(lambda value: align_video_frames(architecture, value),
                             effective("frames", count), profile.default_frames)
            rate = fallback(lambda value: video_fps(architecture, value),
                            effective("fps", rate), profile.default_fps)
            if effective("basis", "frames") == "duration":
                count = fallback(lambda value: frames_from_duration(architecture, value, rate),
                                 effective("duration", seconds), count / rate)
            put("basis", "frames")
            for key, value in (("width", w), ("height", h), ("frames", count), ("fps", rate),
                               ("duration", video_duration(architecture, count, rate))):
                put(key, value)
            enabled = effective("progressive", progressive_enabled)
            automatic = effective("auto_tile", automatic_tile)
            section_size = fallback(lambda value: align_video_frames(architecture, value),
                                    effective("section_frames", section_size), 33)
            # Restore the value and interaction state together.
            put("section_frames", gr.update(value=section_size, interactive=enabled))
            put("tile", gr.update(interactive=not automatic, **(
                {"value": restored["forge_video_tile"]} if type(restored["forge_video_tile"]) is bool else {})))
            identifier = effective("progressive_job", "")
            if not isinstance(identifier, str) or re.fullmatch(r"[0-9a-f]{32}", identifier) is None:
                put("progressive_job", gr.skip())
            entries = _history_entries(effective("history_refs", "[]"))
            put("history_refs", json.dumps([key for key, _ in entries]))
            return (gr.update(visible=effective("mode", current_mode) == IMAGE_TO_VIDEO),
                    _summary(architecture, count, rate), _history_update(entries))

        workspace_dummy = gr.Textbox(visible=False)
        workspace_positions = register_workspace(
            "video", inputs, workspace_dummy, named_fields=video_fields, restore_inactive=True,
            restore_context=[config, mode, width, height, frames, duration, fps, progressive, auto_tile, section_frames],
            restore_outputs=[endpoints, summary, history], prepare_restore=prepare_workspace)
        positions = {name: inputs.index(component) for name, component in
                     (("basis", basis), ("duration", duration), ("frames", frames), ("fps", fps))}
        generate.click(wrapped, inputs=inputs, outputs=[player, history, history_refs, status],
                       js=f"(...args) => forgeVideoSubmitArgs(args.slice(0, {len(inputs)}), {json.dumps(positions)}, {json.dumps(workspace_positions)})",
                       api_name=False)
        interrupt.click(lambda token: owner.interrupt(token, shared.state.interrupt),
                        inputs=[session], outputs=[], **events)
    return interface
