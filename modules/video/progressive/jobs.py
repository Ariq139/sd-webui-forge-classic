"""Persistent Video-page jobs, model identity and native adapter selection."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile

from PIL import Image, ImageOps

from .audio import audio_export
from .continuation import WanContinuation, LTXContinuation
from .plan import VideoRequest, integer
from .resume import atomic_manifest, fingerprint, job_id, locked_job
from .runner import run_progressive


def jobs_root():
    from modules import paths
    return Path(paths.data_path) / "progressive-video"


def _file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_stamp(value):
    """File identity/metadata, not a full multi-gigabyte weight rehash."""
    if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
        raise ValueError("Select an available local model or component")
    root = Path(value).resolve(strict=True)
    digest = hashlib.sha256()
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
    for path in files:
        stat = path.stat()
        digest.update(json.dumps([str(path.relative_to(root)), str(path.resolve()),
                                  stat.st_size, stat.st_mtime_ns], separators=(",", ":")).encode())
    return [str(root), digest.hexdigest()]


def _progressive_profile(architecture):
    from modules.generation.video_workflow import video_profile
    profile = video_profile(architecture)
    if profile is None or profile.progressive_overlap != 1 or profile.adapter not in ("wan", "ltx2"):
        raise ValueError("Unsupported progressive video profile")
    return profile


def model_identity(architecture, settings):
    from modules import shared, sd_models
    adapter = _progressive_profile(architecture).adapter
    if adapter == "wan":
        checkpoint = sd_models.get_closet_checkpoint_match(shared.opts.sd_model_checkpoint)
        if checkpoint is None:
            raise ValueError("Select a Wan I2V checkpoint")
        refiner = settings.get("refiner")
        refiner_info = sd_models.get_closet_checkpoint_match(refiner) if refiner and refiner != "None" else None
        if refiner and refiner != "None" and refiner_info is None:
            raise ValueError("Saved refiner checkpoint is unavailable")
        return dict(checkpoint=_model_stamp(checkpoint.filename),
                    refiner=_model_stamp(refiner_info.filename) if refiner_info else None,
                    modules=[_model_stamp(value) for value in shared.opts.forge_additional_modules],
                    dtype=str(shared.opts.forge_unet_storage_dtype))
    if adapter != "ltx2":
        raise ValueError("Unsupported progressive architecture")
    from modules.interface import ui_ltx2_video as ltx
    from modules_forge.native.native_models import resolve_model_path
    model = resolve_model_path(settings["model_path"])
    decoder = ltx._resolve_prunavaed_path(settings["prunavaed_path"])
    if Path(resolve_model_path(ltx._model_path())).resolve() != Path(model).resolve() or (
            ltx._resolve_prunavaed_path(ltx._prunavaed_value() or "") != decoder):
        raise ValueError("Select the saved LTX model and decoder before resuming")
    result = dict(checkpoint=_model_stamp(model), decoder=_model_stamp(decoder) if decoder else None)
    if settings["workflow"].endswith("2x"):
        upsampler = settings["upsampler_path"]
        if upsampler:
            result["upsampler"] = _model_stamp(resolve_model_path(upsampler))
        if not settings["workflow"].startswith("Distilled"):
            result["refinement_lora"] = _model_stamp(settings["refine_lora"])
    return result


def _source_write(root, name, image):
    if image is None:
        return None
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB")
    target = root / (name + ".png")
    fd, temporary = tempfile.mkstemp(prefix=".source-", suffix=".png", dir=root)
    try:
        with os.fdopen(fd, "wb") as stream:
            image.save(stream, format="PNG")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return _file_hash(target)


def _source_read(root, name, digest):
    if digest is None:
        return None
    path = root / (name + ".png")
    if path.is_symlink() or _file_hash(path) != digest:
        raise ValueError("Saved endpoint image is missing or changed")
    with Image.open(path) as image:
        return image.copy()


def _load_request(root):
    path = root / "request.json"
    if path.is_symlink() or path.stat().st_size > 1024*1024:
        raise ValueError("Invalid saved progressive request")
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("Unsupported saved progressive request")
    return data


def _new_request(root, raw, architecture, settings, request, section_frames, first, last):
    profile = _progressive_profile(architecture)
    if profile.progressive_requires_endpoint and (first is None and last is None or settings.get("save_frames")):
        raise ValueError("Progressive Wan needs an I2V checkpoint, endpoint image(s), and individual frame saving disabled")
    data = dict(version=1, preset=json.loads(raw), architecture=architecture,
                settings=settings, request=dict(frames=request.frames, width=request.width, height=request.height,
                                               fps=request.fps, seed=request.seed),
                section_frames=section_frames, model=model_identity(architecture, settings))
    if (root / "manifest.json").exists():
        raise ValueError("Saved progressive request metadata is missing; refusing to overwrite history")
    data["first"] = _source_write(root, "first", first)
    data["last"] = _source_write(root, "last", last)
    atomic_manifest(root / "request.json", data)
    return data


def _audio_rate(settings):
    from modules_forge.native.native_models import resolve_model_path
    path = Path(resolve_model_path(settings["model_path"])) / "vocoder" / "config.json"
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream).get("output_sampling_rate", 24000)
    integer(value, "vocoder audio sample rate")
    return value


def _commands(architecture, settings, request):
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise ValueError("Progressive video requires FFmpeg on PATH")
    base = [executable, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{request.width}x{request.height}",
            "-r", str(request.fps), "-i", "-"]
    if _progressive_profile(architecture).adapter == "wan":
        extension = settings["container"]
        if extension not in ("mp4", "mkv"):
            raise ValueError("Invalid video container")
        options = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(settings["crf"]),
                   "-preset", settings["preset"], "-profile:v", settings["profile"]]
        if extension == "mp4":
            options += ["-movflags", "+faststart"]
        return base+options, extension, None
    options = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart"]
    if settings["include_audio"]:
        return base, "mp4", audio_export(options)
    return base+options, "mp4", None


def check_cancelled():
    from modules import shared
    if shared.state.interrupted or shared.state.skipped or shared.state.stopping_generation:
        raise InterruptedError("Progressive generation interrupted")


def progress_report(value):
    from modules import shared
    shared.state.textinfo = (f"Progressive section {value.completed_sections}/{value.total_sections} committed "
                             f"({value.completed_frames}/{value.total_frames} frames)")


def run_job(identifier, raw, *, new=None):
    """Call on the serialized model worker. New is reused on CUDA retry."""
    from backend.memory.pressure.video_budget import video_retry
    from modules import shared
    identifier = job_id(identifier)
    root = jobs_root()
    with locked_job(root, identifier, create=new is not None) as folder:
        if (folder / ".discarded").exists():
            raise ValueError("This checkpoint was discarded; create a new job ID")
        check_cancelled()
        if (folder / "request.json").exists():
            if new is not None and not video_retry.get():
                raise ValueError("This job ID is already saved. Use Resume or create a new job ID.")
            data = _load_request(folder)
        elif new is not None:
            data = _new_request(folder, raw, *new)
        else:
            raise ValueError("Saved progressive request not found")
        architecture, settings = data["architecture"], data["settings"]
        if data["preset"] != json.loads(raw) or model_identity(architecture, settings) != data["model"]:
            raise ValueError("Select the original preset, checkpoint, VAE/text encoders and refiner to resume")
        request = VideoRequest(**data["request"])
        first = _source_read(folder, "first", data["first"])
        last = _source_read(folder, "last", data["last"])
        profile = _progressive_profile(architecture)
        if profile.adapter == "wan":
            adapter = WanContinuation(settings, first, last, data["section_frames"])
        elif profile.adapter == "ltx2":
            adapter = LTXContinuation(settings, first, data["section_frames"],
                                      audio_rate=_audio_rate(settings) if settings["include_audio"] else 24000)
        else:
            raise ValueError("Unsupported saved progressive architecture")
        command, extension, export = _commands(architecture, settings, request)
        output_dir = Path(shared.opts.outdir_samples or shared.opts.outdir_videos).absolute()
        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / f"progressive-{identifier}.{extension}"
        try:
            report = run_progressive(request, adapter, command, output, scratch_dir=root,
                                     resume_root=folder, signature=fingerprint(data),
                                     prepare_export=export, check_cancelled=check_cancelled,
                                     progress=progress_report)
        except InterruptedError:
            return None, f"Interrupted. Resume job {identifier} to continue from the last committed section."
        warning = ""
        try:
            atomic_manifest(output.with_suffix(".native.json"), dict(data, progressive=True,
                            output_frames=report.frames, sections=report.sections, job_id=identifier))
        except (OSError, ValueError):
            warning = " | Warning: output metadata could not be saved."
        return report.path, (f"Saved {report.frames} frames in {report.sections} sections | "
                             f"Seed: {report.seed} | Job ID: {identifier}. "
                             "Checkpoint retained until discarded." + warning)


def discard_job(identifier):
    """Never delete output videos. Keep a lock tombstone to prevent ID reuse."""
    with locked_job(jobs_root(), job_id(identifier)) as folder:
        if not (folder / "request.json").is_file() and not (folder / ".discarded").exists():
            raise ValueError("Saved progressive job not found")
        (folder / ".discarded").touch()
        for path in folder.iterdir():
            if path.name in (".lock", ".discarded"):
                continue
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()
    return "Saved request and scratch history discarded. Completed movie files are unchanged."
