import html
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
    @wraps(func)
    def f(*args, **kwargs):

        # if the first argument is a string that says "task(...)", it is treated as a job id
        from modules.ui_result_recovery import public_task
        recovered_id = public_task(args[0]) if result_tab is not None and args else None
        if recovered_id is not None:
            id_task = recovered_id
            args = (id_task, *args[1:])
            progress.add_task_to_queue(id_task)
        elif args and type(args[0]) == str and args[0].startswith("task(") and args[0].endswith(")"):
            id_task = args[0]
            progress.add_task_to_queue(id_task)
        else:
            id_task = None

        with queue_lock:
            try:
                shared.state.begin(job=id_task)
                progress.start_task(id_task)
                res = func(*args, **kwargs)
                if recovered_id is None:
                    progress.record_results(id_task, res)
            finally:
                try:
                    shared.state.end()
                finally:
                    _reset_job_state()
                    progress.finish_task(id_task)

        return res

    wrapped = wrap_gradio_call_no_job(f, extra_outputs=extra_outputs, add_stats=True)
    if result_tab is None:
        return wrapped

    @wraps(func)
    def deliver(*args, **kwargs):
        from modules.ui_result_recovery import public_task, receipt, results
        token = args[0] if args else None
        if public_task(token) is None:
            return wrapped(*args, **kwargs)
        if not results.begin(token, result_tab):
            # Duplicate submissions are result requests, not generation jobs.
            return progress.restore_ui_result(token, result_tab)
        result = None
        try:
            result = wrapped(*args, **kwargs)
            return receipt(result, token, "normal")
        finally:
            results.finish(token, result_tab, result)

    return deliver


def _reset_job_state():
    shared.state.skipped = False
    shared.state.interrupted = False
    shared.state.stopping_generation = False
    shared.state.infinite_generation = False
    shared.state.infinite_batch = 0
    shared.state.job_count = 0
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


def wrap_gradio_call_no_job(func, extra_outputs=None, add_stats=False):
    @wraps(func)
    def f(*args, extra_outputs_array=extra_outputs, **kwargs):
        run_memmon = shared.opts.memmon_poll_rate > 0 and not shared.mem_mon.disabled and add_stats
        if run_memmon:
            shared.mem_mon.monitor()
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

        devices.torch_gc()

        if not add_stats:
            return tuple(res)

        elapsed = time.perf_counter() - t
        elapsed_m = int(elapsed // 60)
        elapsed_s = elapsed % 60
        elapsed_text = f"{elapsed_s:.1f} sec."
        if elapsed_m > 0:
            elapsed_text = f"{elapsed_m} min. " + elapsed_text

        if run_memmon:
            mem_stats = {k: -(v // -(1024 * 1024)) for k, v in shared.mem_mon.stop().items()}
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
            vram_html = ""

        if shared.opts.profiling_enable and os.path.exists(shared.opts.profiling_filename):
            profiling_html = f"<p class='profile'> [ <a href='{profiling.webpath()}' download>Profile</a> ] </p>"
        else:
            profiling_html = ""

        # last item is always HTML
        res[-1] += f"<div class='performance'><p class='time'>Time taken: <wbr><span class='measurement'>{elapsed_text}</span></p>{vram_html}{profiling_html}</div>"

        return tuple(res)

    return f
