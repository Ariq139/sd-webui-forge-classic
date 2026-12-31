from __future__ import annotations

import base64
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
import random
import string
import time
from uuid import uuid4
from collections import OrderedDict
from threading import RLock
from typing import List, Literal

import gradio as gr
from pydantic import BaseModel, Field
from PIL import Image

import modules.shared as shared
from modules.shared import opts
from modules.generation.recovery.infinite_generation import progress_text
from modules.interface.ui_result_recovery import public_task, reserved_task_id, receipt, results as recoverable_results
from modules.generation.outputs.preview_delivery import previews
from modules.generation.outputs.completed_gallery import gallery as completed_gallery, thumbnail, thumbnail_slots, full_view, cached_thumbnail

current_task = None
current_recovery_owner = None
pending_recovery_owners = {}
_task_control_lock = RLock()
_cancelled_pending = set()
# The state can outlive the active job. Keep global API progress redacted
# until the next legacy job has initialized its own state.
private_state = False
task_epoch = 0
# Non-secret process identity, independent of private recovery capabilities.
SERVER_INSTANCE = uuid4().hex
pending_tasks = OrderedDict()
finished_tasks = []
recorded_results = []
recorded_results_limit = 2


def prepare_private_state():
    global private_state, task_epoch
    with _task_control_lock:
        private_state = True
        task_epoch += 1


def start_task(id_task, recovery_owner=None):
    global current_task, current_recovery_owner, private_state, task_epoch

    with _task_control_lock:
        previews.clear(id_task)
        current_recovery_owner = recovery_owner
        private_state = recovery_owner is not None or reserved_task_id(id_task)
        task_epoch += 1
        current_task = id_task
        cancelled = recovery_owner is not None and id_task in _cancelled_pending
        _cancelled_pending.discard(id_task)
        pending_tasks.pop(id_task, None)
        pending_recovery_owners.pop(id_task, None)
        return cancelled


def finish_task(id_task):
    global current_task, current_recovery_owner, task_epoch

    with _task_control_lock:
        if current_task == id_task:
            current_task = None
            current_recovery_owner = None
            task_epoch += 1
            previews.clear()

        pending_tasks.pop(id_task, None)
        pending_recovery_owners.pop(id_task, None)
        _cancelled_pending.discard(id_task)
        finished_tasks.append(id_task)
        if len(finished_tasks) > 16:
            finished_tasks.pop(0)


def create_task_id(task_type):
    N = 7
    res = "".join(random.choices(string.ascii_uppercase + string.digits, k=N))
    return f"task({task_type}-{res})"


def _copy_results(res):
    return [dict(x) if isinstance(x, dict) else x for x in res]


def record_results(id_task, res):
    if not id_task or len(res) not in (4, 5):
        return
    res = _copy_results(res)
    if len(res) == 4:
        res.insert(1, gr.skip())
        if isinstance(res[0], dict) and "selected_index" in res[0] and getattr(shared.opts, "hires_button_gallery_insert", False):
            res[0]["selected_index"] += 1
    recorded_results.append((id_task, res))
    if len(recorded_results) > recorded_results_limit:
        recorded_results.pop(0)


def add_task_to_queue(id_job, recovery_owner=None):
    with _task_control_lock:
        if recovery_owner is not None:
            pending_recovery_owners[id_job] = recovery_owner
        pending_tasks[id_job] = time.time()


def _apply_generation_control(action, *, private=False):
    if action == "skip":
        # A pre-sampling skip was immediately cleared by the batch loop.
        # Do not acknowledge it as effective until a sampler owns the batch.
        # Native pipelines check the skip flag at their own preparation and
        # step boundaries rather than setting the ordinary sampler flag.
        native = getattr(opts, "forge_preset", None) in ("ideogram", "ltx2")
        if private and not native and not getattr(shared.state, "sampling_active", False):
            return "not_sampling"
        shared.state.skip()
        return "skipping"
    from modules.generation.recovery.infinite_generation import stop_after_current
    if stop_after_current(shared.state, getattr(opts, "interrupt_after_current", False)):
        shared.state.stop_generating()
        return "stopping"
    shared.state.interrupt()
    return "interrupting"


def legacy_generation_control(action):
    # Legacy buttons remain available for ordinary jobs, but must not
    # interrupt a private job owned by a different browser/workspace.
    with _task_control_lock:
        if current_recovery_owner is not None:
            return "not_active"
        return _apply_generation_control(action)


class GenerationControlRequest(BaseModel):
    recovery_token: str
    recovery_tab: str
    action: Literal["interrupt", "skip"]


def generation_control(req: GenerationControlRequest):
    owner = (req.recovery_token, req.recovery_tab)
    task = public_task(req.recovery_token)
    with _task_control_lock:
        if task is None or recoverable_results.status(*owner) != "pending":
            return {"status": "not_active"}
        if current_task == task and current_recovery_owner == owner:
            return {"status": _apply_generation_control(req.action, private=True)}
        if pending_recovery_owners.get(task) == owner:
            if req.action == "interrupt":
                _cancelled_pending.add(task)
                return {"status": "cancelled"}
            return {"status": "not_sampling"}
        return {"status": "not_active"}


class PendingTasksResponse(BaseModel):
    size: int = Field(title="Pending task size")
    tasks: List[str] = Field(title="Pending task ids")


class ProgressRequest(BaseModel):
    id_task: str = Field(default=None, title="Task ID", description="id of the task to get progress for")
    id_live_preview: int = Field(default=-1, title="Live preview image ID", description="id of last received last preview image")
    live_preview: bool = Field(default=True, title="Include live preview", description="boolean flag indicating whether to include the live preview image")
    recovery_token: str | None = None
    recovery_tab: str | None = None


class ProgressResponse(BaseModel):
    server_instance: str = SERVER_INSTANCE
    active: bool = Field(title="Whether the task is being worked on right now")
    queued: bool = Field(title="Whether the task is in queue")
    completed: bool = Field(title="Whether the task has already finished")
    progress: float | None = Field(default=None, title="Progress", description="The progress with a range of 0 to 1")
    eta: float | None = Field(default=None, title="ETA in secs")
    live_preview: str | None = Field(default=None, title="Live preview image", description="Current live preview; a data: uri")
    id_live_preview: int | None = Field(default=None, title="Live preview image ID", description="Send this together with next request to prevent receiving same image")
    textinfo: str | None = Field(default=None, title="Info text", description="Info text used by WebUI.")
    result_status: str | None = None
    result_stats: str | None = None
    completed_gallery: dict | None = None
    batch_no: int | None = None
    batch_count: int | None = None
    batch_progress: float | None = None
    sampling_active: bool = False
    sampling_step: int | None = None
    sampling_steps: int | None = None
    job_no: int | None = None
    job_count: int | None = None
    elapsed: float | None = None
    infinite: bool = False


def setup_progress_api(app):
    app.add_api_route("/internal/pending-tasks", get_pending_tasks, methods=["GET"])
    app.add_api_route("/internal/generation-control", generation_control, methods=["POST"])
    app.add_api_route("/internal/mobile-preview", mobile_preview, methods=["POST"])
    app.add_api_route("/internal/preview", desktop_preview, methods=["POST"])
    app.add_api_route("/internal/completed-gallery", completed_gallery_page, methods=["POST"])
    app.add_api_route("/internal/completed-image", completed_gallery_media, methods=["POST"])
    return app.add_api_route("/internal/progress", progressapi, methods=["POST"], response_model=ProgressResponse)


def get_pending_tasks():
    # Preserve aggregate queue length, but never enumerate private task IDs.
    with _task_control_lock:
        pending = list(pending_tasks)
    return PendingTasksResponse(size=len(pending), tasks=[task for task in pending if not reserved_task_id(task)])


def progressapi(req: ProgressRequest):
    epoch = task_epoch
    owner = (req.recovery_token, req.recovery_tab)
    private = reserved_task_id(req.id_task)
    matching = req.recovery_token and public_task(req.recovery_token) == req.id_task
    result_status = recoverable_results.status(*owner) if matching else ("unknown" if private else None)
    with _task_control_lock:
        active = req.id_task is not None and req.id_task == current_task
        queued = req.id_task in pending_tasks
        completed = req.id_task in finished_tasks
        if private:
            authorized_pending = result_status == "pending"
            active = active and authorized_pending and current_recovery_owner == owner
            queued = queued and authorized_pending and pending_recovery_owners.get(req.id_task) == owner
            completed = result_status in ("ready", "partial", "unavailable")
        # Active progress and preview polling never need a queue snapshot.
        pending = pending_tasks.copy() if queued and not active else None

    result_stats = (recoverable_results.get_stats(req.recovery_token, req.recovery_tab)
                    if result_status in ("ready", "partial", "unavailable") else None)
    gallery_summary = (completed_gallery.summary(req.recovery_token, req.recovery_tab)
                       if matching else None)
    if result_status == "unknown" and gallery_summary and gallery_summary.get("finished"):
        # A bounded final-gallery cache can be evicted before the independent
        # completed-image ledger. Report recoverable partial completion.
        result_status = "partial"
        if private:
            completed = True

    if not active:
        textinfo = "Waiting..."
        if queued:
            # Stable timestamp order, including insertion order on ties.
            target = pending[req.id_task]
            ahead = 0
            seen = False
            for task, queued_at in pending.items():
                if task == req.id_task:
                    seen = True
                elif queued_at < target or (queued_at == target and not seen):
                    ahead += 1
            textinfo = "In queue: {}/{}".format(ahead + 1, len(pending))
        return ProgressResponse(active=active, queued=queued, completed=completed, id_live_preview=-1, textinfo=textinfo, result_status=result_status, result_stats=result_stats, completed_gallery=gallery_summary)

    progress = 0

    job_count, job_no = shared.state.job_count, shared.state.job_no
    sampling_steps, sampling_step = shared.state.sampling_steps, shared.state.sampling_step
    sampling_active = bool(getattr(shared.state, "sampling_active", False) and sampling_steps > 0)
    current_step = max(0, min(sampling_steps, getattr(shared.state, "preview_step", sampling_step))) if sampling_active else None
    time_start = shared.state.time_start
    elapsed = max(0, time.time() - time_start) if time_start is not None else None
    infinite = shared.state.infinite_generation

    if job_count > 0:
        progress += job_no / job_count
    if sampling_steps > 0 and job_count > 0:
        progress += 1 / job_count * sampling_step / sampling_steps

    from modules.generation.batch.batch_progress import batch_progress
    batch_no, batch_count, batch_fraction, overall = batch_progress(
        getattr(shared.state, "forge_batch_progress", None), job_no, sampling_steps,
        getattr(shared.state, "preview_step", sampling_step))
    if overall is not None:
        progress = overall

    textinfo = shared.state.textinfo
    if shared.state.infinite_generation:
        # Only the current sampling pass has a meaningful percentage, never the entire run.
        progress = sampling_step / sampling_steps if sampling_steps > 0 else 0
        textinfo = progress_text(shared.state)
        eta = None
    else:
        eta = max(0, elapsed / progress - elapsed) if elapsed is not None and progress > 0 else None
    progress = max(0, min(progress, 1))

    live_preview = None
    id_live_preview = req.id_live_preview

    if opts.live_previews_enable and req.live_preview:
        frame, image = shared.state.preview_snapshot()
        if frame != req.id_live_preview and image is not None:
            encoded = previews.encode(req.id_task, frame, image, opts.live_previews_image_format, wait=False)
            if encoded is not None:
                fmt, payload = encoded
                live_preview = f"data:image/{fmt};base64,{base64.b64encode(payload).decode('ascii')}"
                id_live_preview = frame

    if (current_task != req.id_task or task_epoch != epoch
            or (private and current_recovery_owner != owner)):
        # A slow preview encode may outlive its generation. Never associate
        # another job's image/progress with the previous request.
        return ProgressResponse(active=False, queued=False, completed=completed if private else req.id_task in finished_tasks,
                                id_live_preview = -1, result_status=result_status, result_stats=result_stats, completed_gallery=gallery_summary)
    return ProgressResponse(active=active, queued=queued, completed=completed, progress=progress, eta=eta, live_preview=live_preview, id_live_preview=id_live_preview, textinfo=textinfo, result_status=result_status, result_stats=result_stats, completed_gallery=gallery_summary,
                            sampling_active = sampling_active, sampling_step=current_step,
                            sampling_steps = sampling_steps if sampling_active else None,
                            job_no = job_no, job_count=job_count, elapsed=elapsed, infinite=infinite,
                            batch_no = batch_no, batch_count=batch_count, batch_progress=batch_fraction)


class DesktopPreviewRequest(BaseModel):
    recovery_token: str
    recovery_tab: str
    id_live_preview: int = -1


class MobilePreviewRequest(DesktopPreviewRequest):
    side: int = 512


def mobile_preview(req: MobilePreviewRequest):
    return _private_preview(req, req.side)


def desktop_preview(req: DesktopPreviewRequest):
    return _private_preview(req)


def _private_preview(req, side=None):
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    task = public_task(req.recovery_token)
    epoch = task_epoch
    owner = (req.recovery_token, req.recovery_tab)
    if (task is None or task != current_task or current_recovery_owner != owner
            or recoverable_results.status(req.recovery_token, req.recovery_tab) != "pending"
            or not opts.live_previews_enable or side not in (None, 384, 512, 768)):
        return Response(status_code=204, headers=headers)
    frame, image = shared.state.preview_snapshot()
    if image is None or frame == req.id_live_preview:
        return Response(status_code=204, headers=headers)
    encoded = previews.encode(task, frame, image, "jpeg" if side else opts.live_previews_image_format,
                              side, wait=False)
    if encoded is None or task != current_task or task_epoch != epoch or current_recovery_owner != owner:
        return Response(status_code=204, headers=headers)
    fmt, payload = encoded
    return Response(payload, media_type=f"image/{fmt}", headers={**headers, "X-Forge-Preview-Id": str(frame)})


class CompletedPageRequest(BaseModel):
    recovery_token: str
    recovery_tab: str
    page: int = Field(default=-1, ge=-1, le=1000000)


class CompletedMediaRequest(BaseModel):
    recovery_token: str
    recovery_tab: str
    image_id: int = Field(ge=1)
    download: bool = False
    view: bool = False


def completed_gallery_page(req: CompletedPageRequest):
    # POST bodies carry private capabilities; do not cache metadata responses.
    return JSONResponse(completed_gallery.page(req.recovery_token, req.recovery_tab, req.page),
                        headers = {"Cache-Control": "no-store"})


def completed_gallery_media(req: CompletedMediaRequest):
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    entry = completed_gallery.get(req.recovery_token, req.recovery_tab, req.image_id)
    if entry is None:
        return Response(status_code=404, headers=headers)
    if req.view and req.download:
        return Response(status_code=400, headers=headers)
    if req.view:
        if not thumbnail_slots.acquire(blocking=False):
            return Response(status_code=503, headers=headers)
        try:
            source, mime, size = full_view(entry)
        except (OSError, ValueError, Image.DecompressionBombError):
            return Response(status_code=404, headers=headers)
        finally:
            thumbnail_slots.release()
        def view_chunks():
            try:
                while data := source.read(256 * 1024):
                    yield data
            finally:
                source.close()
        return StreamingResponse(view_chunks(), media_type=mime,
                                 headers = {**headers, "Content-Length": str(size)},
                                 background = BackgroundTask(source.close))
    if not req.download:
        try:
            cached = cached_thumbnail(entry)
        except (OSError, ValueError):
            return Response(status_code=404, headers=headers)
        if cached is not None:
            return Response(cached, media_type="image/jpeg", headers=headers)
        if not thumbnail_slots.acquire(blocking=False):
            return Response(status_code=503, headers=headers)
        try:
            return Response(thumbnail(entry), media_type="image/jpeg", headers=headers)
        except (OSError, ValueError, Image.DecompressionBombError):
            return Response(status_code=404, headers=headers)
        finally:
            thumbnail_slots.release()
    try:
        source = entry.open()
    except OSError:
        return Response(status_code=404, headers=headers)

    def chunks():
        try:
            while data := source.read(256 * 1024):
                yield data
        finally:
            source.close()

    return StreamingResponse(chunks(), media_type="application/octet-stream",
                             headers={**headers, "Content-Disposition": f'attachment; filename="image-{entry.ordinal}{entry.extension}"'},
                             background = BackgroundTask(source.close))


def restore_progress(id_task):
    if reserved_task_id(id_task):
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), "Private generation requires its recovery capability."
    while id_task and (id_task == current_task or id_task in pending_tasks):
        time.sleep(0.1)

    for task, res in recorded_results:
        if task == id_task:
            return _copy_results(res)

    return gr.skip(), gr.skip(), gr.skip(), gr.skip(), f"Couldn't restore progress for {id_task}: results either have been discarded or never were obtained"


def restore_ui_result(token, tab):
    """Replay exact completed UI outputs without acquiring the GPU queue."""
    from modules.generation.outputs.mobile_gallery import paginated_token, decode_restore_request
    token, page, layout = decode_restore_request(token)
    if public_task(token) is None:
        return (gr.skip(),) * 5
    paged = layout == "paged" if layout is not None else paginated_token(token)
    status, res = recoverable_results.replay(token, tab, page if paged else None)
    if res is not None:
        page_info = None
        if status == "ready" and paged:
            from modules.interface.ui_result_utils import decode_metadata
            page_info = decode_metadata(res[2]).get("_forge_mobile_page")
            # Only use pagination metadata generated by the audited path.
            if not isinstance(page_info, dict) or not all(type(page_info.get(k)) is int for k in ("page", "pages", "total")):
                page_info = None
        return receipt(res, token, "partial" if status == "partial" else "restore", page_info, layout=layout)
    if status == "pending":
        return (gr.skip(),) * 5
    return receipt((*((gr.skip(),) * 4),
                    "The generation result is no longer available for recovery. Check saved output files."),
                   token, "unavailable")
