"""Opt-in Forge agent tools over JSON-response MCP; stdio is a thin HTTP proxy.

Keep generation, model placement and CUDA ownership in the existing Forge API.
Only trusted operators may enable this endpoint.
"""
import argparse
import base64
import binascii
import json
import logging
import os
import re
import secrets
import stat
import sys
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from http.client import HTTPException as HttpClientError
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request as URLRequest, build_opener
from urllib.error import HTTPError, URLError

logger = logging.getLogger(__name__)
MIB = 1024**2
MAX_REQUEST = 32 * MIB
MAX_IMAGE = 12 * MIB
MAX_INLINE = 8 * MIB
MAX_RESULTS = 256 * MIB
MAX_JOBS = 16
MAX_PENDING = 4
RESULT_TTL = 3600
MODERN = "2026-07-28"
LEGACY = ("2025-11-25", "2025-06-18", "2025-03-26")
VERSIONS = (MODERN, *LEGACY)
SERVER = {"name": "forge-neo", "version": "1.0.0"}
CAPABILITIES = {"tools": {}, "resources": {}}
INSTRUCTIONS = ("Use the active Forge preset/checkpoint. Generation returns a job_id; "
                "poll get_progress, then call get_result. Cancel only jobs you own. "
                "Keep result handles private; they expire and do not survive restart.")
MEDIA_URI = re.compile(r"forge://media/([0-9a-f]{32})/([0-9]{1,3})")
JOB_ID = re.compile(r"[0-9a-f]{32}")
TERMINAL = {"completed", "failed", "cancelled"}


class AgentError(ValueError):
    """A short, safe error for the agent, without a local traceback or path."""


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def rpc_error(identifier, code, message, data=None):
    error = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": identifier, "error": error}


def tool_result(value, *, media=(), error=False):
    return {"content": [{"type": "text", "text": json_text(value)}, *media],
            "structuredContent": value, "isError": error}


def token_from_environment():
    token = os.environ.get("FORGE_MCP_TOKEN", "")
    if len(token) < 32 or not re.fullmatch(r"[A-Za-z0-9._~+/=-]+", token):
        raise RuntimeError("Set FORGE_MCP_TOKEN to a random ASCII secret of at least 32 characters.")
    return token


def tool_definitions():
    # The stdio proxy does not import Pydantic, FastAPI, Torch, or Forge.
    from typing import Literal
    from pydantic import BaseModel, ConfigDict, Field
    from modules.generation.video_workflow import VIDEO_PROFILES
    video_engines = tuple(name for name, profile in VIDEO_PROFILES.items() if profile.adapter in ("wan", "ltx2"))

    class Args(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)

    class Prompt(Args):
        prompt: str = Field(min_length=1, max_length=16000)
        negative_prompt: str = Field(default="", max_length=16000)
        width: int = Field(default=768, ge=64, le=2048)
        height: int = Field(default=768, ge=64, le=2048)
        steps: int = Field(default=20, ge=1, le=150)
        cfg: float = Field(default=4.0, ge=0, le=24, allow_inf_nan=False)
        seed: int = Field(default=-1, ge=-1, lt=2**63)

    class ImageArgs(Prompt):
        count: int = Field(default=1, ge=1, le=4)
        sampler: str | None = Field(default=None, max_length=128)
        scheduler: str | None = Field(default=None, max_length=128)

        shift: float | None = Field(default=None, gt=0, le=24, allow_inf_nan=False,
                                   description="Sampling shift; omitted uses the selected image preset.")

    class EditArgs(ImageArgs):
        image: str = Field(max_length=MAX_REQUEST, description="Base64 image or an owned forge://media/... image reference.")
        mask: str | None = Field(default=None, max_length=MAX_REQUEST)
        denoising: float = Field(default=0.75, ge=0, le=1, allow_inf_nan=False)

    class VideoArgs(Prompt):
        engine: Literal[video_engines]
        frames: int = Field(default=33, ge=5, le=241)
        fps: int | None = Field(default=None, ge=1, le=60, description="Wan export FPS; LTX uses the selected preset.")
        first: str | None = Field(default=None, max_length=MAX_REQUEST)
        last: str | None = Field(default=None, max_length=MAX_REQUEST, description="Wan last-frame conditioning.")
        sampler: str | None = Field(default=None, max_length=128)
        scheduler: str | None = Field(default=None, max_length=128)
        shift: float | None = Field(default=None, ge=0, le=24, allow_inf_nan=False)
        denoising: float = Field(default=1.0, ge=0, le=1, allow_inf_nan=False)
        refiner: str | None = Field(default=None, max_length=512, description="Exact installed checkpoint title for Wan expert switching.")
        switch_at: float = Field(default=0.5, gt=0, lt=1, allow_inf_nan=False)
        switch_unit: Literal["steps", "sigma"] = Field(default="steps", description="Fraction of denoiser evaluations, or an absolute sigma threshold.")
        refiner_cfg: float = Field(default=0.0, ge=0, le=24, allow_inf_nan=False)

    class UpscaleArgs(Args):
        image: str = Field(max_length=MAX_REQUEST)
        upscaler: str = Field(min_length=1, max_length=128)
        scale: float = Field(default=2.0, ge=1, le=4, allow_inf_nan=False)

    class JobArgs(Args):
        job_id: str = Field(pattern=r"^[0-9a-f]{32}$")

    class ResultArgs(JobArgs):
        index: int | None = Field(default=None, ge=0, le=999,
                                  description="Include this image inline when it fits; otherwise return media references.")

    definitions = (
        ("list_models", Args, "List installed checkpoints, modules and generation choices; show the active preset.", True),
        ("list_loras", Args, "List installed LoRA names and aliases. Use normal LoRA prompt tags.", True),
        ("get_memory", Args, "Inspect existing Forge RAM and VRAM statistics.", True),
        ("generate_image", ImageArgs, "Submit text-to-image (or active Ideogram preset). Returns a job handle.", False),
        ("edit_image", EditArgs, "Submit img2img or masked inpainting. No input URLs or local paths.", False),
        ("generate_video", VideoArgs, "Submit Wan or LTX-2 video with the matching active preset. Optional base64/reference conditioning.", False),
        ("upscale_image", UpscaleArgs, "Submit an image to an installed upscaler.", False),
        ("get_progress", JobArgs, "Poll your submitted job, including queue and generation status.", True),
        ("cancel_job", JobArgs, "Request cooperative cancellation of your submitted job only.", False),
        ("get_result", ResultArgs, "Get your completed media handles; optionally return a small image inline.", True),
    )
    return {name: (model, {"name": name, "description": description,
                           "inputSchema": model.model_json_schema(),
                           "annotations": {"readOnlyHint": readonly, "openWorldHint": False,
                                           "destructiveHint": False, "idempotentHint": readonly}})
            for name, model, description, readonly in definitions}


def file_identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def open_media_fd(path):
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    return os.open(path, flags)


def image_shift(opts, architecture, kind):
    from modules_forge.presets import load_presets, use_shift
    defaults, presets = load_presets(set(), log=False, legacy_options=opts.data)
    preset = presets.get(getattr(opts, "forge_preset_name", ""))
    if preset is None or preset.arch != architecture:
        preset = defaults.get(architecture)
    if preset is None or not (preset.shift or use_shift(architecture)):
        return None
    sampling = preset.i2i if kind == "edit_image" else preset.t2i
    return sampling.shift


@dataclass
class Media:
    mime: str
    size: int
    data: bytes | None = None
    path: Path | None = None
    identity: tuple | None = None

    def open(self):
        if self.data is not None:
            return BytesIO(self.data)
        try:
            fd = open_media_fd(self.path)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or file_identity(info) != self.identity:
                    raise AgentError("The generated media has changed or expired.")
                handle = os.fdopen(fd, "rb")
            except BaseException:
                os.close(fd)
                raise
        except OSError:
            raise AgentError("The generated media is no longer available.") from None
        return handle

    def inline(self, limit=MAX_INLINE):
        if self.size > limit:
            raise AgentError("Media exceeds the inline limit; use its authenticated download.")
        with self.open() as handle:
            data = handle.read(limit + 1)
        if len(data) != self.size:
            raise AgentError("Media changed during retrieval.")
        return base64.b64encode(data).decode("ascii")


def image_media(encoded):
    from PIL import Image
    if not isinstance(encoded, (str, bytes)) or len(encoded) > (MAX_IMAGE * 4 // 3 + 8):
        raise AgentError("Image exceeds the encoded size limit.")
    try:
        if isinstance(encoded, str) and encoded.startswith("data:image/"):
            header, encoded = encoded.split(",", 1)
            if header not in ("data:image/png;base64", "data:image/jpeg;base64", "data:image/webp;base64"):
                raise ValueError
        data = base64.b64decode(encoded, validate=True)
        if len(data) > MAX_IMAGE:
            raise ValueError
        with Image.open(BytesIO(data)) as image:
            mime = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}.get(image.format)
            if (mime is None or image.width > 4096 or image.height > 4096
                    or image.width * image.height > 4096**2 or getattr(image, "is_animated", False)):
                raise ValueError
            image.verify()
    except (ValueError, TypeError, OSError, SyntaxError, binascii.Error, Image.DecompressionBombError):
        raise AgentError("Supply a valid PNG, JPEG or WebP image within the size limits.") from None
    return Media(mime, len(data), data=data)


def video_media(filename, directory):
    try:
        root = Path(directory).resolve(strict=True)
        path = Path(filename).resolve(strict=True)
        if not path.is_relative_to(root) or path.suffix.lower() != ".mp4":
            raise ValueError
        fd = open_media_fd(path)
        try:
            # Use the same descriptor stat API for registration and retrieval.
            # Windows Path.stat and os.fstat can report different timestamps.
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or not info.st_size
                    or path.resolve(strict=True) != path):
                raise ValueError
        finally:
            os.close(fd)
    except (OSError, ValueError, TypeError):
        raise AgentError("The video workflow did not publish an available MP4.") from None
    return Media("video/mp4", info.st_size, path=path, identity=file_identity(info))


@dataclass
class Job:
    id: str
    preset: str
    checkpoint: str
    kind: str
    status: str = "queued"
    created: float = field(default_factory=time.monotonic)
    finished: float | None = None
    cancel_requested: bool = False
    media: tuple = ()
    error: str | None = None

    @property
    def task_id(self):
        return "native-mcp-" + self.id


class AgentJobs:
    """One bounded submitter to the existing Forge queue, not a new sampler."""
    def __init__(self, api):
        from modules_forge.native.native_requests import NativeTaskOwner
        self.api = api
        self.owner = NativeTaskOwner()
        self.lock = threading.RLock()
        self.jobs = OrderedDict()
        self.pending = deque()
        self.worker = None
        self.active = None
        self.closed = False
        self.tools = tool_definitions()

    def _prune(self, extra=0, new_job=False):
        now = time.monotonic()
        for key, job in tuple(self.jobs.items()):
            if job.finished is not None and now - job.finished >= RESULT_TTL:
                self.jobs.pop(key)
        size = sum(item.size for job in self.jobs.values() for item in job.media if item.data is not None)
        for key, job in tuple(self.jobs.items()):
            if size + extra <= MAX_RESULTS and len(self.jobs) + int(new_job) <= MAX_JOBS:
                break
            if job.status in TERMINAL:
                size -= sum(item.size for item in job.media if item.data is not None)
                self.jobs.pop(key)
        if size + extra > MAX_RESULTS or len(self.jobs) + int(new_job) > MAX_JOBS:
            raise AgentError("The bounded agent job/result store is full.")

    def _job(self, identifier):
        self._prune()
        if not isinstance(identifier, str) or not JOB_ID.fullmatch(identifier) or identifier not in self.jobs:
            raise AgentError("Unknown or expired job handle.")
        return self.jobs[identifier]

    def _media(self, uri):
        match = MEDIA_URI.fullmatch(uri) if isinstance(uri, str) else None
        if match is None:
            raise AgentError("Unknown media reference.")
        with self.lock:
            job = self._job(match[1])
            index = int(match[2])
            if job.status != "completed" or index >= len(job.media):
                raise AgentError("Media is not available.")
            return job.media[index]

    def input_image(self, value):
        if value is None:
            return None
        if value.startswith("forge://"):
            media = self._media(value)
            if not media.mime.startswith("image/"):
                raise AgentError("The reference is not an image.")
            return media.inline(MAX_IMAGE)
        # No network fetch, path lookup, or user-supplied URL.
        return image_media(value).inline(MAX_IMAGE)

    def submit(self, name, args):
        from modules.shared import opts
        for key in ("image", "mask", "first", "last"):
            if key in args:
                args[key] = self.input_image(args[key])
        if "width" in args and (args["width"] % 16 or args["height"] % 16):
            raise AgentError("Use dimensions divisible by 16.")
        with self.lock:
            if self.closed:
                raise AgentError("The agent endpoint is shutting down.")
            if len(self.pending) + int(self.active is not None) >= MAX_PENDING:
                raise AgentError("The agent generation queue is full.")
            self._prune(new_job=True)
            identifier = secrets.token_hex(16)
            while identifier in self.jobs:
                identifier = secrets.token_hex(16)
            job = Job(identifier, str(opts.forge_preset), str(opts.sd_model_checkpoint), name)
            self.jobs[job.id] = job
            self.pending.append((job, args))
            if self.worker is None:
                self.worker = threading.Thread(target=self._work, name="forge-mcp", daemon=True)
                self.worker.start()
            return {"job_id": job.id, "status": job.status, "preset": job.preset}

    def _work(self):
        from modules.api.api import _AGENT_TASK
        while True:
            with self.lock:
                if self.closed or not self.pending:
                    self.worker = None
                    return
                job, args = self.pending.popleft()
                if job.cancel_requested:
                    continue
                # Reserve before publishing running state. The same owner
                # checks the cancellation bit after acquiring Forge's queue.
                reservation = self.owner.reserve(job.task_id)
                reservation.__enter__()
                self.active = job
                job.status = "running"
            token = _AGENT_TASK.set((job.task_id, self.owner, job.preset, job.checkpoint))
            media = ()
            error = None
            poisoned = False
            try:
                media = tuple(self._generate(job, args))
                if not media:
                    raise AgentError("Generation produced no completed media.")
            except AgentError as exc:
                error = str(exc)
            except BaseException as exc:
                # Don't send arbitrary exception text or local paths to agents.
                from backend.memory_errors import fatal_cuda_error
                poisoned = fatal_cuda_error(exc) or not isinstance(exc, Exception)
                error = ("Forge encountered an unrecoverable error; inspect the log and restart."
                         if poisoned else "Forge generation failed (" + type(exc).__name__ + "). See the local log.")
                logger.exception("Agent generation %s failed", job.id)
            finally:
                _AGENT_TASK.reset(token)
                with self.lock:
                    reservation.__exit__(None, None, None)
                    try:
                        if poisoned:
                            # Stop accepting work on a poisoned CUDA owner.
                            self.closed = True
                            for waiting, _ in self.pending:
                                waiting.status = "cancelled"
                                waiting.finished = time.monotonic()
                            self.pending.clear()
                            job.status, job.error = "failed", error
                        elif job.cancel_requested:
                            job.status = "cancelled"
                        elif error is not None:
                            job.status, job.error = "failed", error
                        else:
                            self._prune(extra=sum(item.size for item in media if item.data is not None))
                            job.media, job.status = media, "completed"
                    except AgentError as exc:
                        job.status, job.error = "failed", str(exc)
                    finally:
                        job.finished = time.monotonic()
                        self.active = None
                # Drop request image data and response owners before the next wait.
                del args, media, job

    def _generate(self, job, args):
        from modules.api import models, native_models
        from modules.shared import opts
        name = job.kind
        if str(opts.forge_preset) != job.preset or str(opts.sd_model_checkpoint) != job.checkpoint:
            raise AgentError("The active preset/checkpoint changed while the job was waiting; submit again.")
        if name == "upscale_image":
            upscalers = {item["name"] for item in self.api.get_upscalers()}
            if args["upscaler"] not in upscalers or args["upscaler"] == "None":
                raise AgentError("Choose an installed upscaler.")
            from PIL import Image
            with Image.open(BytesIO(base64.b64decode(args["image"]))) as image:
                if max(image.size) * args["scale"] > 4096:
                    raise AgentError("Agent upscale output is limited to 4096 pixels per side.")
            response = self.api.extras_single_image_api(models.ExtrasSingleImageRequest(
                image=args["image"], upscaler_1=args["upscaler"], upscaling_resize=args["scale"]))
            return [image_media(response.image)]
        if name == "generate_video":
            return self._video(job, args)
        from modules_forge.presets import native_pipeline_profile
        native = native_pipeline_profile(job.preset)
        if native is not None and native.media_kind == "video":
            raise AgentError("Use generate_video for the selected video preset.")
        if native is not None:
            if native.marker != "Ideogram4":
                raise AgentError("No agent image adapter is registered for this native pipeline.")
            if name != "generate_image" or args["negative_prompt"] or args["sampler"] or args["scheduler"] or args["shift"] is not None:
                raise AgentError("The native Ideogram tool supports text-to-image, not edit or custom sampler controls.")
            response = self.api.native_ideogram(native_models.IdeogramRequest(
                task_id=job.task_id, prompt=args["prompt"], width=args["width"], height=args["height"],
                steps=args["steps"], guidance=args["cfg"], seed=args["seed"], num_images=args["count"]))
            return [image_media(item) for item in response["images"]]

        payload = {key: args[key] for key in ("prompt", "negative_prompt", "width", "height", "steps", "seed")}
        payload.update(cfg_scale=args["cfg"], batch_size=1, n_iter=args["count"],
                       force_task_id=job.task_id, send_images=True, save_images=False)
        if args["sampler"]:
            payload["sampler_name"] = args["sampler"]
        if args["scheduler"]:
            payload["scheduler"] = args["scheduler"]
        shift = args["shift"] if args["shift"] is not None else image_shift(opts, job.preset, name)
        if shift is not None:
            payload["distilled_cfg_scale"] = shift
        if name == "edit_image":
            payload.update(init_images=[args["image"]], mask=args["mask"], denoising_strength=args["denoising"])
            response = self.api.img2imgapi(models.StableDiffusionImg2ImgProcessingAPI(**payload))
        else:
            response = self.api.text2imgapi(models.StableDiffusionTxt2ImgProcessingAPI(**payload))
        return [image_media(item) for item in (response.images or ())]

    def _video(self, job, args):
        from modules.generation.video_workflow import video_profile, validate_video_frames
        if job.preset != args["engine"]:
            raise AgentError("Select the matching video preset in Forge before submitting.")
        profile = video_profile(args["engine"])
        if profile is None:
            raise AgentError("Unsupported video profile.")
        handler = {"wan": self._video_wan, "ltx2": self._video_ltx2}.get(profile.adapter)
        if handler is None:
            raise AgentError("No agent video adapter is registered.")
        try:
            validate_video_frames(args["engine"], args["frames"])
        except ValueError as error:
            raise AgentError(str(error)) from None
        if any(args[key] % profile.resolution_multiple for key in ("width", "height")):
            raise AgentError(f"Video dimensions must be divisible by {profile.resolution_multiple}.")
        if args["last"] is not None and not profile.last_frame:
            raise AgentError("The selected video profile does not support last-frame conditioning.")
        return handler(job, args, profile)

    def _video_ltx2(self, job, args, profile):
        from modules.shared import opts
        from modules.api.native_models import LTXRequest
        if (args["last"] is not None or args["fps"] is not None or args["refiner"]
                or args["sampler"] or args["scheduler"] or args["shift"] is not None
                or args["denoising"] != 1):
            raise AgentError("These controls are Wan-only; LTX uses its configured preset.")
        response = self.api.native_ltx2(LTXRequest(
            task_id=job.task_id, prompt=args["prompt"], negative_prompt=args["negative_prompt"],
            image=args["first"], width=args["width"], height=args["height"], frames=args["frames"],
            steps=args["steps"], guidance=args["cfg"], seed=args["seed"]))
        filename = response["video"]
        if not re.fullmatch(r"ltx2-[0-9a-f]{32}\.mp4", filename):
            raise AgentError("Unexpected native video result.")
        return [video_media(Path(opts.outdir_videos) / filename, opts.outdir_videos)]

    def _video_wan(self, job, args, profile):
        from modules.shared import opts

        from modules.api.api import decode_base64_to_image
        from modules.generation.video_generation import REFINER_NOT_APPLIED, generate_wan
        from modules.generation.video_workflow import TEXT_TO_VIDEO, IMAGE_TO_VIDEO
        from modules_forge import main_thread
        first = decode_base64_to_image(args["first"]).convert("RGB") if args["first"] else None
        last = decode_base64_to_image(args["last"]).convert("RGB") if args["last"] else None
        refiner = args["refiner"]
        if refiner and refiner not in {item["title"] for item in self.api.get_sd_models()}:
            raise AgentError("Choose an exact installed refiner checkpoint title.")
        with self.api.native_api_task(job.task_id, job.preset):
            root = opts.outdir_samples or opts.outdir_videos
            result = main_thread.run_and_wait_result(
                generate_wan, mode=IMAGE_TO_VIDEO if first is not None or last is not None else TEXT_TO_VIDEO,
                first=first, last=last, prompt=args["prompt"], negative_prompt=args["negative_prompt"],
                width=args["width"], height=args["height"], frames=args["frames"], fps=args["fps"] or profile.default_fps,
                steps=args["steps"], cfg=args["cfg"], shift=5.0 if args["shift"] is None else args["shift"],
                seed=args["seed"], sampler=args["sampler"] or "Euler", scheduler=args["scheduler"] or "Simple",
                denoising=args["denoising"], refiner=refiner, switch_at=args["switch_at"],
                switch_unit=args["switch_unit"],
                refiner_cfg=args["refiner_cfg"], save_frames=False, container="mp4",
                crf=opts.video_crf, preset=opts.video_preset, profile=opts.video_profile)
            if not result or not result[0]:
                if result and result[1] == REFINER_NOT_APPLIED:
                    raise AgentError(REFINER_NOT_APPLIED)
                raise AgentError("Wan produced no completed video. See the local log.")
            return [video_media(result[0], root)]

    def cancel(self, identifier):
        from modules import shared
        with self.lock:
            job = self._job(identifier)
            if job.status in TERMINAL:
                return {"job_id": job.id, "status": job.status}
            job.cancel_requested = True
            if job.status == "queued":
                self.pending = deque((item, args) for item, args in self.pending if item is not job)
                job.status, job.finished = "cancelled", time.monotonic()
            else:
                # NativeTaskOwner's lock makes the interrupt conditional on
                # this exact active task, not a global or stale task ID.
                self.owner.interrupt(job.task_id, shared.state.interrupt)
                job.status = "cancelling"
            return {"job_id": job.id, "status": job.status}

    def close(self, *, wait=False):
        from modules import shared
        with self.lock:
            self.closed = True
            for job, _ in self.pending:
                job.cancel_requested = True
                job.status, job.finished = "cancelled", time.monotonic()
            self.pending.clear()
            if self.active is not None:
                self.active.cancel_requested = True
                self.owner.interrupt(self.active.task_id, shared.state.interrupt)
            worker = self.worker
        if wait and worker is not None and worker is not threading.current_thread():
            worker.join()

    def progress(self, identifier):
        from modules import progress
        with self.lock:
            job = self._job(identifier)
            result = {"job_id": job.id, "status": job.status, "error": job.error,
                      "elapsed": round((job.finished or time.monotonic()) - job.created, 2)}
        if result["status"] in ("running", "cancelling"):
            state = progress.progressapi(progress.ProgressRequest(id_task=job.task_id, live_preview=False))
            if state.active:
                result.update(progress=state.progress, eta=state.eta,
                              sampling_step=state.sampling_step, sampling_steps=state.sampling_steps)
            elif state.queued:
                result["waiting_for_forge"] = True
        if result["status"] == "completed":
            result["progress"] = 1
        return result

    def result(self, identifier, index, prefix):
        with self.lock:
            job = self._job(identifier)
            if job.status != "completed":
                return tool_result({"job_id": job.id, "status": job.status, "error": job.error})
            media = job.media
        items = [{"index": i, "uri": f"forge://media/{identifier}/{i}",
                  "mimeType": item.mime, "size": item.size,
                  "download_path": f"{prefix}/mcp/media/{identifier}/{i}"}
                 for i, item in enumerate(media)]
        content = [{"type": "resource_link", "uri": item["uri"], "name": f"media-{item['index']}",
                    "mimeType": item["mimeType"], "size": item["size"]} for item in items]
        if index is not None:
            if index >= len(media):
                raise AgentError("Media index is outside this job's result.")
            selected = media[index]
            if selected.mime.startswith("image/") and selected.size <= MAX_INLINE:
                content.append({"type": "image", "mimeType": selected.mime, "data": selected.inline()})
        return tool_result({"job_id": identifier, "status": "completed", "media": items}, media=content)

    def call(self, name, arguments, prefix):
        from pydantic import ValidationError
        if name not in self.tools:
            raise AgentError("Unknown agent tool.")
        try:
            args = self.tools[name][0].model_validate(arguments).model_dump()
        except ValidationError as exc:
            # Exclude input values, which may include huge images or secrets.
            fields = ", ".join(".".join(str(p) for p in issue["loc"]) for issue in exc.errors(include_input=False))
            raise AgentError("Invalid arguments: " + fields[:512]) from None
        if name == "list_models":
            from modules.shared import opts
            return tool_result({
                "preset": opts.forge_preset, "checkpoint": opts.sd_model_checkpoint,
                "checkpoints": [{"title": item["title"], "model_name": item["model_name"],
                                 "hash": item["hash"]} for item in self.api.get_sd_models()],
                "modules": [item["model_name"] for item in self.api.get_sd_vaes_and_text_encoders()],
                "samplers": [item["name"] for item in self.api.get_samplers()],
                "schedulers": [item["label"] for item in self.api.get_schedulers()],
                "upscalers": [item["name"] for item in self.api.get_upscalers()]})
        if name == "list_loras":
            networks = sys.modules.get("networks")
            available = getattr(networks, "available_networks", {})
            return tool_result({"loras": [{"name": item.name, "alias": item.alias}
                                          for item in tuple(available.values())]})
        if name == "get_memory":
            values = self.api.get_memory().model_dump()
            for value in values.values():
                if isinstance(value, dict) and "error" in value:
                    value["error"] = "Memory statistics unavailable."
            return tool_result(values)
        if name == "get_progress":
            return tool_result(self.progress(args["job_id"]))
        if name == "cancel_job":
            return tool_result(self.cancel(args["job_id"]))
        if name == "get_result":
            return self.result(args["job_id"], args["index"], prefix)
        return tool_result(self.submit(name, args))

    def rpc(self, message, headers, prefix):
        """Minimal stateless, JSON-only MCP tool/resource protocol."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return rpc_error(None, -32600, "Invalid request"), 400
        identifier, method, params = message.get("id"), message.get("method"), message.get("params", {})
        if (not isinstance(method, str) or not isinstance(params, dict)
                or ("id" in message and type(identifier) not in (int, str))):
            return rpc_error(None, -32600, "Invalid request"), 400
        if "id" not in message:
            # Notifications never invoke a generation tool without a reply.
            return (None, 202) if method.startswith("notifications/") else (None, 400)
        meta = params.get("_meta", {})
        if not isinstance(meta, dict):
            return rpc_error(identifier, -32602, "Invalid metadata"), 400
        version = meta.get("io.modelcontextprotocol/protocolVersion")
        header_version = headers.get("mcp-protocol-version")
        modern = version is not None or header_version == MODERN or method == "server/discover"
        if modern:
            requested = version or header_version
            if requested != MODERN:
                return rpc_error(identifier, -32022, "Unsupported protocol version",
                                 {"requested": requested, "supported": list(VERSIONS)}), 400
            name_header = headers.get("mcp-name")
            if name_header and name_header.startswith("=?base64?") and name_header.endswith("?="):
                try:
                    name_header = base64.b64decode(name_header[9:-2], validate=True).decode("utf-8")
                except (ValueError, UnicodeError):
                    name_header = None
            if (version != header_version or headers.get("mcp-method") != method
                    or method in ("tools/call", "resources/read") and
                    (not isinstance(params.get("name" if method == "tools/call" else "uri"), str)
                     or name_header != params.get("name" if method == "tools/call" else "uri"))):
                return rpc_error(identifier, -32020, "MCP header/body mismatch"), 400
        elif header_version is not None and header_version not in LEGACY:
            return rpc_error(identifier, -32602, "Unsupported legacy protocol version"), 400

        try:
            if method == "initialize" and not modern:
                requested = params.get("protocolVersion")
                result = {"protocolVersion": requested if requested in LEGACY else LEGACY[0],
                          "serverInfo": SERVER, "capabilities": CAPABILITIES, "instructions": INSTRUCTIONS}
            elif method == "server/discover":
                result = {"supportedVersions": list(VERSIONS), "capabilities": CAPABILITIES,
                          "instructions": INSTRUCTIONS}
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": [spec for _, spec in self.tools.values()]}
            elif method == "tools/call":
                try:
                    name, arguments = params.get("name"), params.get("arguments", {})
                    if not isinstance(name, str) or not isinstance(arguments, dict):
                        raise AgentError("Invalid tool name or arguments.")
                    result = self.call(name, arguments, prefix)
                except AgentError as exc:
                    result = tool_result({"error": str(exc)}, error=True)
            elif method == "resources/list":
                result = {"resources": []}
            elif method == "resources/templates/list":
                result = {"resourceTemplates": []}
            elif method == "resources/read":
                uri = params.get("uri")
                item = self._media(uri)
                result = {"contents": [{"uri": uri, "mimeType": item.mime, "blob": item.inline()}]}
            else:
                return rpc_error(identifier, -32601, "Method not found"), 200
            if modern:
                result["_meta"] = {"io.modelcontextprotocol/serverInfo": SERVER}
                result["resultType"] = "complete"
                if method in ("server/discover", "tools/list", "resources/list", "resources/templates/list"):
                    result.update(ttlMs=0, cacheScope="private")
            return {"jsonrpc": "2.0", "id": identifier, "result": result}, 200
        except AgentError as exc:
            return rpc_error(identifier, -32000, str(exc)), 200
        except Exception:
            logger.exception("Forge MCP request failed")
            return rpc_error(identifier, -32603, "Internal Forge error; see the local log."), 200


def mount_mcp(api):
    """Mount only when --forge-mcp is enabled; no inference imports at startup."""
    from fastapi import HTTPException, Request
    from fastapi.responses import JSONResponse, Response, StreamingResponse
    from starlette.concurrency import run_in_threadpool
    from starlette.background import BackgroundTask

    token = token_from_environment()
    hosts = {"localhost", "127.0.0.1", "::1"}
    hosts.update(value.strip().lower() for value in os.environ.get("FORGE_MCP_HOSTS", "").split(",") if value.strip())
    origins = {value.strip() for value in os.environ.get("FORGE_MCP_ORIGINS", "").split(",") if value.strip()}
    jobs = AgentJobs(api)
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}

    def authorize(request):
        host = request.headers.get("host", "").lower()
        try:
            parsed = urlsplit("//" + host)
            valid = bool(parsed.hostname and not parsed.username and not parsed.password
                         and not parsed.path and not parsed.query and not parsed.fragment
                         and (host in hosts or parsed.hostname in hosts))
            _ = parsed.port
        except ValueError:
            valid = False
        origin = request.headers.get("origin")
        if not valid or origin is not None and origin not in origins:
            raise HTTPException(403, "MCP host or origin denied.")
        auth = request.headers.get("authorization", "")
        if not secrets.compare_digest(auth.encode("utf-8"), ("Bearer " + token).encode("ascii")):
            raise HTTPException(401, "MCP bearer token required.", headers={"WWW-Authenticate": "Bearer"})

    async def endpoint(request: Request):
        authorize(request)
        if request.method != "POST":
            return Response(status_code=405, headers={**headers, "Allow": "POST"})
        if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
            return Response(status_code=415, headers=headers)
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > MAX_REQUEST:
                return Response(status_code=413, headers=headers)
            body.extend(chunk)
        try:
            message = json.loads(body)
        except (ValueError, UnicodeError, RecursionError):
            return JSONResponse(rpc_error(None, -32700, "Parse error"), status_code=400, headers=headers)
        prefix = request.scope.get("root_path", "").rstrip("/")
        result, status = await run_in_threadpool(jobs.rpc, message, request.headers, prefix)
        if result is None:
            return Response(status_code=status, headers=headers)
        return JSONResponse(result, status_code=status, headers=headers)

    def download(request: Request, job_id: str, index: int):
        authorize(request)
        try:
            item = jobs._media(f"forge://media/{job_id}/{index}")
            handle = item.open()
        except AgentError as exc:
            raise HTTPException(404, str(exc)) from None
        extension = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp",
                     "video/mp4": "mp4"}[item.mime]
        def chunks():
            with handle:
                while chunk := handle.read(MIB):
                    yield chunk
        return StreamingResponse(chunks(), media_type=item.mime, background=BackgroundTask(handle.close),
                                 headers={**headers, "Content-Length": str(item.size),
                                          "Content-Disposition": f'attachment; filename="forge-{job_id}-{index}.{extension}"'})

    api.app.add_api_route("/mcp", endpoint, methods=["POST", "GET", "DELETE"], include_in_schema=False)
    api.app.add_api_route("/mcp/media/{job_id}/{index}", download, methods=["GET"], include_in_schema=False)
    api.app.add_event_handler("shutdown", jobs.close)
    logger.info("Forge MCP agent tools enabled at /mcp")
    return jobs


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # A Forge credential must never be forwarded to another endpoint.
        return None


def stdio_proxy(url):
    parsed = urlsplit(url)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username
            or parsed.password or parsed.query or parsed.fragment):
        raise RuntimeError("Use a fixed HTTP(S) Forge MCP endpoint URL.")
    if parsed.scheme == "http" and parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise RuntimeError("Use HTTPS for non-loopback Forge MCP connections.")
    token = token_from_environment()
    # Ignore ambient HTTP proxy settings for the explicitly configured endpoint.
    opener = build_opener(ProxyHandler({}), NoRedirect())
    version = LEGACY[0]
    while line := sys.stdin.buffer.readline(MAX_REQUEST + 1):
        if len(line) > MAX_REQUEST:
            raise RuntimeError("MCP stdio message exceeds the request limit.")
        try:
            message = json.loads(line)
        except (ValueError, UnicodeError, RecursionError):
            print(json_text(rpc_error(None, -32700, "Parse error")), flush=True)
            continue
        if not isinstance(message, dict):
            print(json_text(rpc_error(None, -32600, "Invalid request")), flush=True)
            continue
        method = message.get("method")
        params = message.get("params", {})
        meta = params.get("_meta", {}) if isinstance(params, dict) else {}
        modern_version = meta.get("io.modelcontextprotocol/protocolVersion") if isinstance(meta, dict) else None
        headers = {"Authorization": "Bearer " + token, "Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream"}
        if modern_version is not None:
            headers.update({"MCP-Protocol-Version": modern_version, "Mcp-Method": method})
            if method in ("tools/call", "resources/read"):
                name = params.get("name" if method == "tools/call" else "uri")
                if isinstance(name, str):
                    headers["Mcp-Name"] = "=?base64?" + base64.b64encode(name.encode("utf-8")).decode("ascii") + "?="
        elif method != "initialize":
            headers["MCP-Protocol-Version"] = version
        try:
            request = URLRequest(url, data=line, headers=headers, method="POST")
            try:
                response = opener.open(request, timeout=120)
            except HTTPError as error:
                response = error
            with response:
                if response.status == 202:
                    continue
                data = response.read(MAX_REQUEST + 1)
                if len(data) > MAX_REQUEST:
                    raise ValueError("Response too large")
                result = json.loads(data)
                if not isinstance(result, dict) or result.get("jsonrpc") != "2.0":
                    raise ValueError("Not an MCP response")
            if method == "initialize" and isinstance(result.get("result"), dict):
                version = result["result"].get("protocolVersion", version)
        except (OSError, URLError, ValueError, TypeError, HttpClientError):
            # A failed submission may have reached the server; never retry it.
            result = rpc_error(message.get("id"), -32603, "Forge MCP request failed; outcome may be unknown.")
        if "id" in message:
            print(json_text(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Proxy stdio MCP to a running Forge Neo instance.")
    parser.add_argument("--url", default="http://127.0.0.1:7860/mcp")
    stdio_proxy(parser.parse_args().url)
