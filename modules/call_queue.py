import html
import logging
import os.path
import time
import traceback
from functools import wraps

from modules import devices, fifo_lock, profiling, progress, shared
from modules_forge import main_thread

queue_lock = fifo_lock.FIFOLock()


def wrap_queued_call(func):
    def f(*args, **kwargs):
        with queue_lock:
            res = func(*args, **kwargs)

        return res

    return f


def wrap_gradio_gpu_call(func, extra_outputs=None, *, result_tab=None):
    # This closure is used only while the serialized generation lock is held.
    cleanup_complete = False

    @wraps(func)
    def run_job(*args, **kwargs):
        nonlocal cleanup_complete
        cleanup_complete = False
        recovery_owner = kwargs.pop("_forge_recovery_owner", None)
        id_task = args[0] if args and isinstance(args[0], str) and args[0].startswith("task(") and args[0].endswith(")") else None
        result = None
        try:
            if recovery_owner is not None:
                progress.prepare_private_state()
            from modules.shared_state import State, _NATIVE_STATE_BEGIN, _NATIVE_STATE_END

            state = shared.state
            begin = state.begin
            reuse_allocator = (
                recovery_owner is not None and getattr(shared.opts, "forge_reuse_job_allocator", False)
                and type(state) is State
                and getattr(begin, "__func__", None) is _NATIVE_STATE_BEGIN
                and getattr(state.end, "__func__", None) is _NATIVE_STATE_END
            )
            if reuse_allocator:
                begin(job=id_task, reuse_allocator=True)
            else:
                begin(job=id_task)
            if progress.start_task(id_task, recovery_owner):
                # A cancelled queued request must never reach the model.
                result = ([], None, "{}", "", "Generation cancelled before it started.")
            else:
                result = func(*args, **kwargs)
        finally:
            try:
                from modules.shared_state import State, _NATIVE_STATE_END

                end = shared.state.end
                native_cleanup = (type(shared.state) is State
                                  and getattr(end, "__func__", None) is _NATIVE_STATE_END
                                  and devices.torch_gc is devices._NATIVE_TORCH_GC)
                end()
                cleanup_complete = native_cleanup
            except Exception as error:
                logging.getLogger(__name__).exception("Generation state cleanup failed")
                if isinstance(result, (tuple, list)) and result and isinstance(result[-1], str):
                    result = (*result[:-1], result[-1] + f"<div class='error'>Cleanup failed: {html.escape(str(error))}</div>")
            finally:
                # Retire ownership before clearing flags. A late control
                # request must not set state for the next generation.
                try:
                    progress.finish_task(id_task)
                finally:
                    _reset_job_state()
        return result

    # State.end already performs forced cleanup. Preserve the previous
    # fallback for failed cleanup and extension-replaced state methods.
    measured = wrap_gradio_call_no_job(run_job, extra_outputs=extra_outputs, add_stats=True,
                                       gpu_cleanup=lambda: not cleanup_complete)

    @wraps(func)
    def wrapped(*args, **kwargs):
        nonlocal cleanup_complete
        from modules.interface.ui_result_recovery import public_task, reserved_task_id, recovery_ttl, DEFAULT_RECOVERY_MINUTES
        token = args[0] if result_tab is not None and args else None
        recovered_id = public_task(token)
        if recovered_id is not None:
            args = (recovered_id, *args[1:])
        elif args and reserved_task_id(args[0]):
            # Legacy callers cannot impersonate the private ID namespace.
            args = (progress.create_task_id("legacy"), *args[1:])
        recovery_owner = (token, result_tab) if recovered_id is not None else None
        kwargs["_forge_recovery_owner"] = recovery_owner
        id_task = args[0] if args and isinstance(args[0], str) and args[0].startswith("task(") and args[0].endswith(")") else None
        if id_task is not None:
            progress.add_task_to_queue(id_task, recovery_owner)
        # The shared memory monitor, last_exception and GPU state are owned
        # by the serialized request, including the final performance report.
        with queue_lock:
            from modules.generation.outputs.completed_gallery import gallery as completed_gallery
            cleanup_complete = False
            main_thread.last_exception = None
            # Only a capability-bearing built-in UI request owns this ledger.
            if recovered_id is not None:
                completed_gallery.start(token, result_tab)
            try:
                result = measured(*args, **kwargs)
                if recovered_id is None:
                    progress.record_results(id_task, result)
                return result
            finally:
                if recovered_id is not None:
                    completed_gallery.finish(token, ttl=recovery_ttl(getattr(shared.opts, "forge_recovery_minutes", DEFAULT_RECOVERY_MINUTES)))

    if result_tab is None:
        return wrapped

    @wraps(func)
    def deliver(*args, **kwargs):
        from modules.interface.ui_result_recovery import public_task, receipt, results, recovery_ttl, DEFAULT_RECOVERY_MINUTES, NO_SUBMIT
        token = args[0] if args else None
        if token == NO_SUBMIT:
            import gradio as gr
            return (gr.skip(),) * 5
        if public_task(token) is None:
            return wrapped(*args, **kwargs)
        if not results.begin(token, result_tab):
            # Duplicate submissions are result requests, not generation jobs.
            return progress.restore_ui_result(token, result_tab)
        result = None
        try:
            result = wrapped(*args, **kwargs)
        finally:
            try:
                results.finish(token, result_tab, result, ttl=recovery_ttl(getattr(shared.opts, "forge_recovery_minutes", DEFAULT_RECOVERY_MINUTES)))
            except Exception:
                # Recovery bookkeeping must not invalidate an ordinary result.
                logging.getLogger(__name__).exception("Failed to retain generation result")
                results.finish(token, result_tab, None, ttl=recovery_ttl(getattr(shared.opts, "forge_recovery_minutes", DEFAULT_RECOVERY_MINUTES)))
        from modules.generation.outputs.mobile_gallery import paginated_token, page_result
        from modules.interface.ui_result_recovery import resolve_delivery_gallery
        page = None
        if paginated_token(token):
            result, page = page_result(result, retained=results.status(token, result_tab) == "ready")
        # Retain file references through cache admission and page geometry.
        result, kind = resolve_delivery_gallery(result)
        return receipt(result, token, kind, page if kind == "normal" else None)

    return deliver


def _reset_job_state():
    shared.state.skipped = False
    shared.state.interrupted = False
    shared.state.stopping_generation = False
    shared.state.infinite_generation = False
    shared.state.infinite_batch = 0
    shared.state.job_count = 0
    shared.state.forge_batch_progress = None
    shared.state.job = ""


def wrap_gradio_call(func, extra_outputs=None, add_stats=False):
    @wraps(func)
    def f(*args, **kwargs):
        try:
            res = func(*args, **kwargs)
        finally:
            # Legacy non-GPU callbacks must not clear a generation that owns the queue.
            if queue_lock.acquire(blocking=False):
                try:
                    _reset_job_state()
                finally:
                    queue_lock.release()
        return res

    return wrap_gradio_call_no_job(f, extra_outputs, add_stats)


def wrap_gradio_call_no_job(func, extra_outputs=None, add_stats=False, *, gpu_cleanup=True):
    """Keep legacy cleanup unless a built-in CPU-only callback opts out."""
    @wraps(func)
    def f(*args, extra_outputs_array=extra_outputs, **kwargs):
        monitor_requested = add_stats and shared.opts.memmon_poll_rate > 0
        run_memmon = monitor_requested and not shared.mem_mon.disabled
        monitor_warning = "<p class='vram'>VRAM statistics unavailable.</p>" if monitor_requested and not run_memmon else ""
        if run_memmon:
            try:
                shared.mem_mon.monitor()
            except Exception:
                logging.getLogger(__name__).warning("Memory monitor start failed", exc_info=True)
                run_memmon = False
                monitor_warning = "<p class='vram'>VRAM statistics unavailable.</p>"
        t = time.perf_counter()

        try:
            res = list(func(*args, **kwargs))
        except Exception as e:
            if main_thread.last_exception is not None:
                error_message = main_thread.last_exception
            else:
                error_message = f"{type(e).__name__}: {e}"
                traceback.print_exc()

            if extra_outputs_array is None:
                extra_outputs_array = [None, ""]

            res = extra_outputs_array + [f"<div class='error'>{html.escape(error_message)}</div>"]

        cleanup = gpu_cleanup() if callable(gpu_cleanup) else gpu_cleanup
        if cleanup:
            try:
                devices.torch_gc()
            except Exception as e:
                # Preserve a completed gallery and its timing even when cleanup fails.
                logging.getLogger(__name__).exception("Post-generation cleanup failed")
                if not add_stats:
                    raise
                res[-1] = (res[-1] if isinstance(res[-1], str) else "") + f"<div class='error'>Cleanup failed: {html.escape(str(e))}</div>"

        if not add_stats:
            return tuple(res)

        elapsed = time.perf_counter() - t
        elapsed_m = int(elapsed // 60)
        elapsed_s = elapsed % 60
        elapsed_text = f"{elapsed_s:.1f} sec."
        if elapsed_m > 0:
            elapsed_text = f"{elapsed_m} min. " + elapsed_text

        mem_stats = None
        if run_memmon:
            try:
                raw = shared.mem_mon.stop()
                if all(k in raw for k in ("active_peak", "reserved_peak", "system_peak", "total")):
                    mem_stats = {k: -(v // -(1024 * 1024)) for k, v in raw.items()}
                else:
                    monitor_warning = "<p class='vram'>VRAM statistics unavailable.</p>"
            except Exception:
                logging.getLogger(__name__).warning("Memory monitor stop failed", exc_info=True)
                monitor_warning = "<p class='vram'>VRAM statistics unavailable.</p>"
        if mem_stats is not None:
            active_peak = mem_stats["active_peak"]
            reserved_peak = mem_stats["reserved_peak"]
            sys_peak = mem_stats["system_peak"]
            sys_total = mem_stats["total"]
            sys_pct = sys_peak / max(sys_total, 1) * 100

            toltip_a = "Active: peak amount of video memory used during generation (excluding cached data)"
            toltip_r = "Reserved: total amount of video memory allocated by the Torch library "
            toltip_sys = "System: peak amount of video memory allocated by all running programs, out of total capacity"

            text_a = f"<abbr title='{toltip_a}'>A</abbr>: <span class='measurement'>{active_peak/1024:.2f} GB</span>"
            text_r = f"<abbr title='{toltip_r}'>R</abbr>: <span class='measurement'>{reserved_peak/1024:.2f} GB</span>"
            text_sys = f"<abbr title='{toltip_sys}'>Sys</abbr>: <span class='measurement'>{sys_peak/1024:.1f}/{sys_total/1024:g} GB</span> ({sys_pct:.1f}%)"

            vram_html = f"<p class='vram'>{text_a}, <wbr>{text_r}, <wbr>{text_sys}</p>"
        else:
            vram_html = monitor_warning

        if shared.opts.profiling_enable and os.path.exists(shared.opts.profiling_filename):
            profiling_html = f"<p class='profile'> [ <a href='{profiling.webpath()}' download>Profile</a> ] </p>"
        else:
            profiling_html = ""

        # last item is always HTML
        if not isinstance(res[-1], str):
            res[-1] = ""
        res[-1] += f"<div class='performance'><p class='time'>Time taken: <wbr><span class='measurement'>{elapsed_text}</span></p>{vram_html}{profiling_html}</div>"

        return tuple(res)

    return f
