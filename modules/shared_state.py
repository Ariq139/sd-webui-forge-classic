import datetime
import logging
import threading
import time
from contextlib import nullcontext
from typing import Optional

import torch
from PIL import Image

from backend import stream
from modules import devices, errors, shared

log = logging.getLogger(__name__)


class State:
    skipped = False
    interrupted = False
    stopping_generation = False
    infinite_generation = False
    infinite_batch = 0
    job = ""
    job_no = 0
    job_count = 0
    processing_has_refined_job_count = False
    job_timestamp = "0"
    preview_step: int = 0
    sampling_step: int = 0
    sampling_steps: int = 0
    sampling_active: bool = False
    forge_batch_progress = None
    current_latent = None
    current_image = None
    current_image_sampling_step = 0
    id_live_preview = 0
    textinfo = None
    time_start = None
    server_start = None
    _server_command_signal = threading.Event()
    _server_command: Optional[str] = None

    def __init__(self):
        self._preview_lock = threading.RLock()
        self._preview_pending = None
        self._next_preview_time = 0.0
        self.server_start = time.time()
        if stream.should_use_stream():
            self.vae_stream = stream.get_vae_stream()
        else:
            self.vae_stream = None

    @property
    def need_restart(self) -> bool:
        # Compatibility getter for need_restart.
        return self.server_command == "restart"

    @need_restart.setter
    def need_restart(self, value: bool) -> None:
        # Compatibility setter for need_restart.
        if value:
            self.server_command = "restart"

    @property
    def server_command(self):
        return self._server_command

    @server_command.setter
    def server_command(self, value: Optional[str]) -> None:
        """
        Set the server command to `value` and signal that it's been set.
        """
        self._server_command = value
        self._server_command_signal.set()

    def wait_for_server_command(self, timeout: Optional[float] = None) -> Optional[str]:
        """
        Wait for server command to get set; return and clear the value and signal.
        """
        if self._server_command_signal.wait(timeout):
            self._server_command_signal.clear()
            req = self._server_command
            self._server_command = None
            return req
        return None

    def request_restart(self) -> None:
        self.interrupt()
        self.server_command = "restart"
        log.info("Received restart request")

    def skip(self):
        self.skipped = True
        log.info("Received skip request")

    def interrupt(self):
        self.interrupted = True
        log.info("Received interrupt request")

    def stop_generating(self):
        self.stopping_generation = True
        log.info("Received stop generating request")

    def nextjob(self):
        self._discard_async_preview()
        if shared.opts.live_previews_enable and self._live_preview_interval(shared.opts.use_live_previews_percent) < 0:
            self.do_set_current_image()

        self.job_no += 1
        self._next_preview_time = 0.0
        self.sampling_step = 0
        self.preview_step = 0
        self.current_image_sampling_step = 0

    def dict(self):
        obj = {
            "skipped": self.skipped,
            "interrupted": self.interrupted,
            "stopping_generation": self.stopping_generation,
            "infinite_generation": self.infinite_generation,
            "infinite_batch": self.infinite_batch,
            "job": self.job,
            "job_count": self.job_count,
            "job_timestamp": self.job_timestamp,
            "job_no": self.job_no,
            "sampling_step": self.sampling_step,
            "sampling_steps": self.sampling_steps,
        }

        return obj

    def begin(self, job: str = "(unknown)", *, reuse_allocator=False):
        self._discard_async_preview()
        self.sampling_step = 0
        self.sampling_steps = 0
        self.sampling_active = False
        self.forge_batch_progress = None
        self.preview_step = 0
        self.time_start = time.time()
        self._next_preview_time = 0.0
        self.job_count = -1
        self.processing_has_refined_job_count = False
        self.job_no = 0
        self.job_timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        self.current_latent: torch.Tensor = None
        with self._preview_lock:
            self.current_image: Image.Image = None
            self.id_live_preview = 0
        self.current_image_sampling_step = 0
        self.skipped = False
        self.interrupted = False
        self.stopping_generation = False
        self.infinite_generation = False
        self.infinite_batch = 0
        self.textinfo = None
        self.job = job
        if reuse_allocator and devices.can_reuse_job_allocator():
            # Still honor explicit allocator invalidation requests.
            devices.torch_gc(force=False)
        else:
            devices.torch_gc()
        log.info("Starting job %s", job)

    def end(self):
        self._discard_async_preview()
        # A completed job's latent is not a reusable model/cache owner.
        self.current_latent = None
        self.sampling_active = False
        duration = time.time() - self.time_start
        log.info("Ending job %s (%.2f seconds)", self.job, duration)
        self.job = ""
        self.job_count = 0
        self.infinite_generation = False
        self.infinite_batch = 0

        devices.torch_gc()

    def _live_preview_interval(self, use_percent: bool) -> int:
        if use_percent:
            percent: float = shared.opts.show_progress_every_n_percent
            return -1 if percent > 0.95 else max(round(self.sampling_steps * percent), 1)
        else:
            return shared.opts.show_progress_every_n_steps

    def _discard_async_preview(self):
        pending = self._preview_pending
        self._preview_pending = None
        if pending is not None:
            pending[0].cancel()

    def _collect_async_preview(self):
        pending = self._preview_pending
        if pending is None:
            return
        future, job, step, steps, frame, grid = pending
        if (job != self.job_no or frame != self.id_live_preview or step > self.preview_step
                or steps != self.sampling_steps or shared.opts.show_progress_type != "RGB"
                or grid != shared.opts.show_progress_grid):
            self._discard_async_preview()
            return
        if not future.done():
            return
        self._preview_pending = None
        try:
            frames = future.result()
            if grid:
                from modules import images, script_callbacks

                if script_callbacks.callback_map.get("callbacks_image_grid"):
                    return
                image = images.image_grid(frames)
            else:
                image = frames[0]
            self.assign_current_image(image)
            self.current_image_sampling_step = step
        except Exception:
            errors.record_exception()

    @torch.inference_mode()
    def set_current_image(self):
        interval: int = self._live_preview_interval(shared.opts.use_live_previews_percent)
        if not shared.opts.live_previews_enable or interval < 0:
            self._discard_async_preview()
            return
        native = (type(self) is State
                  and getattr(self.do_set_current_image, "__func__", None) is _NATIVE_PREVIEW_DECODE)
        asynchronous = native and getattr(shared.opts, "forge_async_rgb_preview", False) and not self.interrupted
        if asynchronous:
            self._collect_async_preview()
        else:
            self._discard_async_preview()
        if self._preview_pending is not None or self.preview_step >= self.sampling_steps:
            return
        if self.preview_step - self.current_image_sampling_step >= interval:
            from backend.single_gpu_fastpaths import single_gpu_flag

            adaptive = (single_gpu_flag("krea_comfy_memory") and type(self) is State
                        and getattr(self.do_set_current_image, "__func__", None) is _NATIVE_PREVIEW_DECODE)
            now = time.monotonic()
            if adaptive and not self.interrupted and now < self._next_preview_time:
                return
            admitted = False
            if asynchronous and self.current_latent is not None:
                try:
                    from modules.sd_vae_approx import submit_rgb_preview

                    grid = shared.opts.show_progress_grid
                    admitted, future = submit_rgb_preview(self.current_latent, grid)
                    if admitted and future is not None:
                        self._preview_pending = (future, self.job_no, self.preview_step,
                                                 self.sampling_steps, self.id_live_preview, grid)
                except Exception:
                    errors.record_exception()
            if not admitted:
                self.do_set_current_image()
            if adaptive:
                elapsed = time.monotonic() - now
                try:
                    period = max(0.1, float(shared.opts.live_preview_refresh_period) / 1000)
                except (TypeError, ValueError):
                    period = 0.5
                # Preserve the configured step interval as a lower bound,
                # but do not decode faster than the browser can consume.
                self._next_preview_time = time.monotonic() + min(5.0, max(period, elapsed * 3))

    @torch.inference_mode()
    def do_set_current_image(self):
        # Explicit and completion-only previews stay synchronous.
        self._discard_async_preview()
        if self.current_latent is None:
            return

        import modules.sd_samplers

        try:
            _video: bool = self.current_latent.ndim == 5 and self.current_latent.size(2) > 1

            vae_context = nullcontext()
            if self.vae_stream is not None:
                self.vae_stream.wait_stream(stream.current_stream)
                vae_context = stream.stream_context()(self.vae_stream)

            with vae_context:
                if _video:
                    self.assign_current_image(modules.sd_samplers.sample_to_video(self.current_latent))
                elif shared.opts.show_progress_grid:
                    self.assign_current_image(modules.sd_samplers.samples_to_image_grid(self.current_latent))
                else:
                    self.assign_current_image(modules.sd_samplers.sample_to_image(self.current_latent))

            self.current_image_sampling_step = self.preview_step

        except Exception:
            errors.record_exception()

    @torch.inference_mode()
    def assign_current_image(self, image: Image.Image):
        if shared.opts.live_previews_image_format == "jpeg" and not getattr(image, "is_animated", False) and image.mode != "RGB":
            image = image.convert("RGB")
        with self._preview_lock:
            self.current_image = image
            self.id_live_preview += 1

    def preview_snapshot(self):
        with self._preview_lock:
            return self.id_live_preview, self.current_image


_NATIVE_STATE_BEGIN = State.begin
_NATIVE_STATE_END = State.end
_NATIVE_PREVIEW_DECODE = State.do_set_current_image
