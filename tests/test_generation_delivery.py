"""Exercise the real result/queue/progress modules without loading a GPU model."""
import importlib.util
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image

from modules import ui_result_recovery as recovery


def token(n):
    return f"task({n:032x}.{n + 1:032x})"


@pytest.fixture
def isolated_queue(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    package = ModuleType("modules")
    package.__path__ = [str(root / "modules")]
    monkeypatch.setitem(sys.modules, "modules", package)

    def attach(name, module):
        setattr(package, name, module)
        monkeypatch.setitem(sys.modules, "modules." + name, module)
        return module

    def load(name):
        spec = importlib.util.spec_from_file_location("modules." + name, root / "modules" / (name + ".py"))
        module = attach(name, importlib.util.module_from_spec(spec))
        spec.loader.exec_module(module)
        return module

    cache = recovery.ResultCache(budget=256 * 1024)
    monkeypatch.setattr(recovery, "results", cache)
    attach("ui_result_recovery", recovery)
    gr = ModuleType("gradio")
    gr.skip = lambda: {"__type__": "update"}
    monkeypatch.setitem(sys.modules, "gradio", gr)
    state = SimpleNamespace(job="", job_count=0, skipped=False, interrupted=False,
                            stopping_generation=False, sampling_active=False, infinite_generation=False)
    state.begin = lambda job: setattr(state, "job", job)
    state.end = lambda: None
    state.skip = lambda: setattr(state, "skipped", True)
    state.interrupt = lambda: setattr(state, "interrupted", True)
    state.stop_generating = lambda: setattr(state, "stopping_generation", True)
    monitor = SimpleNamespace(disabled=False, monitor=lambda: None,
                              stop=lambda: {"active_peak": 2**30, "reserved_peak": 2**31,
                                            "system_peak": 3 * 2**30, "total": 8 * 2**30})
    shared = attach("shared", SimpleNamespace(state=state, mem_mon=monitor,
                    opts=SimpleNamespace(memmon_poll_rate=10, profiling_enable=False)))
    attach("devices", SimpleNamespace(torch_gc=lambda: None))
    attach("profiling", SimpleNamespace())
    attach("infinite_generation", SimpleNamespace(
        progress_text=lambda state: "",
        stop_after_current=lambda state, enabled: enabled and not state.stopping_generation
        and (state.infinite_generation or state.job_count > 1)))
    load("fifo_lock")
    forge = ModuleType("modules_forge")
    forge.main_thread = SimpleNamespace(last_exception=None)
    monkeypatch.setitem(sys.modules, "modules_forge", forge)
    completed = load("completed_gallery")
    progress = load("progress")
    queue = load("call_queue")
    return SimpleNamespace(queue=queue, progress=progress, cache=cache, shared=shared,
                           forge=forge, devices=package.devices)


def status(h, key, tab="txt2img"):
    return h.progress.progressapi(h.progress.ProgressRequest(
        id_task=recovery.public_task(key), recovery_token=key, recovery_tab=tab, live_preview=False))


def fail():
    raise RuntimeError("synthetic monitor failure")


def test_monitor_failure_and_next_generation_keep_final_stats(isolated_queue):
    h = isolated_queue
    calls = []

    def generate(task):
        calls.append(task)
        return ([len(calls)], None, "{}", "info", "log")

    wrapped = h.queue.wrap_gradio_gpu_call(generate, extra_outputs=[None, None, "", ""], result_tab="txt2img")
    good_stop = h.shared.mem_mon.stop
    h.shared.mem_mon.stop = fail
    first = wrapped(token(1))
    assert first[0] == [1] and len(first) == 5
    assert "Time taken:" in first[-1] and "VRAM statistics unavailable" in first[-1]
    assert status(h, token(1)).result_status == "ready"
    assert "Time taken:" in status(h, token(1)).result_stats
    h.shared.mem_mon.stop = good_stop
    second = wrapped(token(2))
    assert second[0] == [2]
    assert "Time taken:" in second[-1] and "2.00 GB" in second[-1]
    assert status(h, token(2)).completed
    assert status(h, token(2), "img2img").result_stats is None
    assert wrapped(token(2))[0] == [2]
    assert len(calls) == 2 and h.progress.current_task is None
    assert h.progress.get_pending_tasks().size == 0


def test_saved_high_count_gallery_and_stats_replay(isolated_queue, tmp_path):
    h = isolated_queue
    images = []
    for i in range(160):
        path = tmp_path / f"{i}.png"
        image = Image.new("RGB", (64, 64), (i, 0, 0))
        image.save(path)
        image.already_saved_as = str(path)
        images.append(image)
    wrapped = h.queue.wrap_gradio_gpu_call(
        lambda task: ({"value": images}, None, "metadata", "info", "log"),
        extra_outputs=[None, None, "", ""], result_tab="txt2img")
    normal = wrapped(token(3))
    assert len(normal[0]["value"]) == 160
    assert status(h, token(3)).result_status == "ready"
    restored = h.progress.restore_ui_result(token(3), "txt2img")
    assert restored[0]["value"] == [str(tmp_path / f"{i}.png") for i in range(160)]
    assert restored[2] == "metadata" and "Time taken:" in restored[-1]
    assert h.cache.used <= h.cache.budget


def test_cleanup_and_start_failure_preserve_outputs_and_fresh_error(isolated_queue):
    h = isolated_queue
    h.forge.main_thread.last_exception = "stale exception"
    h.shared.mem_mon.monitor = fail
    h.shared.state.end = fail
    h.devices.torch_gc = fail
    wrapped = h.queue.wrap_gradio_gpu_call(
        lambda task: ([42], None, "{}", "info", ""),
        extra_outputs=[None, None, "", ""], result_tab="img2img")
    result = wrapped(token(4))
    assert result[0] == [42]
    assert "Cleanup failed" in result[-1] and "Time taken:" in result[-1]
    assert "VRAM statistics unavailable" in result[-1]
    assert "stale exception" not in result[-1]
    assert status(h, token(4), "img2img").result_status == "ready"
    assert h.progress.current_task is None


def test_mobile_queue_pages_large_gallery_without_regeneration(isolated_queue, tmp_path):
    import json
    h = isolated_queue
    calls = []
    count = 160
    images = []
    for i in range(count):
        image = Image.new("RGB", (64, 64), (i, 0, 0))
        path = tmp_path / f"mobile-{i}.png"
        image.save(path)
        image.already_saved_as = str(path)
        images.append(image)
    metadata = dict(gallery_kinds=["image"] * count, infotexts=[f"Seed: {i}" for i in range(count)],
                    index_of_first_image=0, all_prompts=["prompt"] * count,
                    all_negative_prompts=[""] * count, all_seeds=list(range(count)), all_subseeds=list(range(count)))

    def generate(task):
        calls.append(task)
        return ({"value": images, "visible": True}, None, json.dumps(metadata), "info", "log")

    wrapped = h.queue.wrap_gradio_gpu_call(generate, result_tab="txt2img")
    key = token(7)[:-1] + ".m)"
    first = wrapped(key)
    assert len(first[0]["value"]) == 12
    assert json.loads(first[2])["all_seeds"] == list(range(12))
    assert 'data-forge-pages="14"' in first[-1]
    last = h.progress.restore_ui_result(key + "#13", "txt2img")
    assert last[0]["value"] == [str(tmp_path / f"mobile-{i}.png") for i in range(156, 160)]
    assert json.loads(last[2])["all_seeds"] == list(range(156, 160))
    assert "Time taken:" in last[-1]
    assert len(calls) == 1
    assert h.progress.restore_ui_result(key + "#13", "img2img")[0] == {"__type__": "update"}
    desktop = wrapped(token(8))
    assert len(desktop[0]["value"]) == count and len(calls) == 2

    desktop_paged = token(16)[:-1] + ".p)"
    paged = wrapped(desktop_paged)
    assert len(paged[0]["value"]) == 12 and len(calls) == 3
    assert json.loads(paged[2])["all_seeds"] == list(range(12))
    restored = h.progress.restore_ui_result(desktop_paged + "#13", "txt2img")
    assert json.loads(restored[2])["all_seeds"] == list(range(156, 160))
    assert len(calls) == 3
    assert h.progress.restore_ui_result(desktop_paged + "#13", "img2img")[0] == {"__type__": "update"}

    mobile_full = token(17)[:-1] + ".f)"
    full = wrapped(mobile_full)
    assert len(full[0]["value"]) == count and len(calls) == 4
    assert "_forge_mobile_page" not in json.loads(full[2])
    assert len(h.progress.restore_ui_result(mobile_full, "txt2img")[0]["value"]) == count
    assert h.progress.restore_ui_result(mobile_full + "#1", "txt2img")[0] == {"__type__": "update"}
    assert len(calls) == 4


def test_binary_preview_requires_capability_and_frame_identity(isolated_queue):
    import io
    h = isolated_queue
    h.shared.opts.live_previews_enable = True
    h.shared.state.preview_snapshot = lambda: (12, Image.new("RGB", (1024, 512)))
    key = token(9)[:-1] + ".m)"
    assert h.cache.begin(key, "txt2img")
    h.progress.start_task(recovery.public_task(key), (key, "txt2img"))
    request = h.progress.MobilePreviewRequest(recovery_token=key, recovery_tab="txt2img", side=384)
    response = h.progress.mobile_preview(request)
    assert response.status_code == 200 and response.headers["X-Forge-Preview-Id"] == "12"
    with Image.open(io.BytesIO(response.body)) as image:
        assert image.size == (384, 192)
    request.id_live_preview = 12
    assert h.progress.mobile_preview(request).status_code == 204
    request.id_live_preview = -1
    request.recovery_tab = "img2img"
    assert h.progress.mobile_preview(request).status_code == 204
    request.recovery_tab = "txt2img"
    h.progress.finish_task(recovery.public_task(key))
    assert h.progress.mobile_preview(request).status_code == 204


def test_completed_gallery_queue_and_sampling_progress(isolated_queue):
    h = isolated_queue
    key = token(15)
    completed = h.progress.completed_gallery
    h.shared.opts.live_previews_enable = False

    def generate(task):
        completed.begin_attempt(task)
        assert completed.enable(task, 50)
        for i in range(25):
            completed.publish(task, Image.new("RGB", (8, 8)), i, f"Seed: {i}")
        state = h.shared.state
        state.job_count = 50
        state.job_no = 25
        state.sampling_steps = 20
        state.sampling_step = 11
        state.preview_step = 12
        state.sampling_active = True
        state.infinite_generation = False
        state.textinfo = None
        state.time_start = 0
        response = status(h, key)
        assert response.active and response.sampling_active
        assert response.sampling_step == 12 and response.sampling_steps == 20
        assert response.completed_gallery["completed"] == 25
        page = h.progress.completed_gallery_page(h.progress.CompletedPageRequest(recovery_token=key, recovery_tab="txt2img", page=1))
        import json
        assert json.loads(page.body)["entries"][0]["seed"] == "12"
        wrong = h.progress.CompletedMediaRequest(recovery_token=key, recovery_tab="img2img", image_id=1)
        assert h.progress.completed_gallery_media(wrong).status_code == 404
        right = h.progress.CompletedMediaRequest(recovery_token=key, recovery_tab="txt2img", image_id=1)
        assert h.progress.completed_gallery_media(right).status_code == 200
        import asyncio
        import io
        right.download = True
        download = h.progress.completed_gallery_media(right)
        async def read_original():
            return b"".join([part async for part in download.body_iterator])
        with Image.open(io.BytesIO(asyncio.run(read_original()))) as original:
            assert original.info["parameters"] == "Seed: 0"
        state.sampling_active = False
        response = status(h, key)
        assert not response.sampling_active and response.sampling_step is None and response.sampling_steps is None
        return ([], None, "{}", "info", "log")

    wrapped = h.queue.wrap_gradio_gpu_call(generate, result_tab="txt2img")
    result = wrapped(key)
    assert result[0] == [] and "class='error'" not in result[-1]
    assert "Time taken:" in result[-1]
    assert status(h, key).completed_gallery["finished"]


def test_blocked_workspace_submit_is_not_a_gpu_job(isolated_queue):
    h = isolated_queue
    def generate(task):
        raise AssertionError("blocked submission reached generation")
    wrapped = h.queue.wrap_gradio_gpu_call(generate, result_tab="txt2img")
    assert wrapped("forge-workspace-no-submit") == ({"__type__": "update"},) * 5
    assert h.progress.current_task is None


def test_private_progress_requires_exact_capability_and_tab(isolated_queue):
    h = isolated_queue
    key = token(50)
    task = recovery.public_task(key)
    # Construct a different valid capability with the same public ID.
    wrong_key = task[:-1] + "." + "f" * 32 + ")"
    assert recovery.public_task(wrong_key) == task
    assert h.cache.begin(key, "txt2img")
    assert not h.cache.begin(wrong_key, "txt2img")
    h.progress.add_task_to_queue(task, (key, "txt2img"))
    legacy = "task(legacy-test)"
    h.progress.add_task_to_queue(legacy)
    pending = h.progress.get_pending_tasks()
    assert pending.size == 2 and pending.tasks == [legacy]

    def poll(capability=None, tab=None):
        return h.progress.progressapi(h.progress.ProgressRequest(
            id_task=task, recovery_token=capability, recovery_tab=tab, live_preview=True))

    assert poll(key, "txt2img").queued
    for capability, tab in ((None, None), (wrong_key, "txt2img"), (key, "img2img")):
        denied = poll(capability, tab)
        assert not denied.active and not denied.queued and not denied.completed
        assert denied.result_status == "unknown" and denied.live_preview is None

    h.shared.opts.live_previews_enable = True
    h.shared.opts.live_previews_image_format = "png"
    state = h.shared.state
    state.job_count, state.job_no = 2, 0
    state.sampling_steps, state.sampling_step = 10, 4
    state.sampling_active, state.preview_step = True, 4
    state.time_start, state.infinite_generation, state.textinfo = 0, False, "private"
    state.preview_snapshot = lambda: (1, Image.new("RGB", (32, 32)))
    h.progress.start_task(task, (key, "txt2img"))
    allowed = poll(key, "txt2img")
    assert allowed.active and allowed.live_preview.startswith("data:image/png;base64,")
    for capability, tab in ((None, None), (wrong_key, "txt2img"), (key, "img2img")):
        denied = poll(capability, tab)
        assert not denied.active and denied.live_preview is None and denied.progress is None
        assert denied.result_status == "unknown"
    assert h.progress.mobile_preview(h.progress.MobilePreviewRequest(
        recovery_token=wrong_key, recovery_tab="txt2img")).status_code == 204
    assert h.progress.mobile_preview(h.progress.MobilePreviewRequest(
        recovery_token=key, recovery_tab="txt2img")).status_code == 200
    h.progress.finish_task(task)
    h.cache.finish(key, "txt2img", ([], None, "{}", "info", "log"))
    assert poll(key, "txt2img").completed
    assert not poll().completed and not poll(key, "img2img").completed
    assert h.progress.private_state

    # Ordinary API/extension jobs retain their original progress path.
    h.progress.start_task(legacy)
    response = h.progress.progressapi(h.progress.ProgressRequest(id_task=legacy))
    assert response.active and response.live_preview and not h.progress.private_state
    h.progress.finish_task(legacy)


def test_private_control_is_scoped_and_supports_two_stage_interrupt(isolated_queue):
    h = isolated_queue
    key = token(60)
    task = recovery.public_task(key)
    wrong = task[:-1] + "." + "f" * 32 + ")"
    assert h.cache.begin(key, "txt2img")
    h.progress.add_task_to_queue(task, (key, "txt2img"))
    assert not h.progress.start_task(task, (key, "txt2img"))

    def control(action, capability=key, tab="txt2img"):
        return h.progress.generation_control(h.progress.GenerationControlRequest(
            recovery_token=capability, recovery_tab=tab, action=action))["status"]

    state = h.shared.state
    state.job_count = 4
    assert control("interrupt", wrong) == "not_active"
    assert control("interrupt", key, "img2img") == "not_active"
    assert h.progress.legacy_generation_control("interrupt") == "not_active"
    assert not state.interrupted
    assert control("skip") == "not_sampling"
    h.shared.opts.forge_preset = "ideogram"
    assert control("skip") == "skipping"
    assert state.skipped
    state.skipped = False
    h.shared.opts.forge_preset = "sd"
    state.sampling_active = True
    assert control("skip") == "skipping"
    assert state.skipped
    h.shared.opts.interrupt_after_current = True
    assert control("interrupt") == "stopping"
    assert state.stopping_generation and not state.interrupted
    assert control("interrupt") == "interrupting"
    assert state.interrupted
    h.progress.finish_task(task)
    state.interrupted = False
    assert control("interrupt") == "not_active"
    assert not state.interrupted


def test_cancel_waiting_private_job_without_interrupting_current_owner(isolated_queue):
    h = isolated_queue
    active, waiting = token(61), token(62)
    assert h.cache.begin(active, "txt2img")
    h.progress.start_task(recovery.public_task(active), (active, "txt2img"))
    called = []
    wrapped = h.queue.wrap_gradio_gpu_call(lambda *args: called.append(args), result_tab="img2img")
    # Hold the real FIFO lock until the pending private job is registered.
    result = []
    with h.queue.queue_lock:
        thread = threading.Thread(target=lambda: result.append(wrapped(waiting)))
        thread.start()
        import time
        deadline = time.monotonic() + 2
        while recovery.public_task(waiting) not in h.progress.pending_tasks and time.monotonic() < deadline:
            time.sleep(.001)
        assert recovery.public_task(waiting) in h.progress.pending_tasks
        response = h.progress.generation_control(h.progress.GenerationControlRequest(
            recovery_token=waiting, recovery_tab="img2img", action="interrupt"))
        assert response["status"] == "cancelled"
        assert not h.shared.state.interrupted
        h.progress.finish_task(recovery.public_task(active))
    thread.join(2)
    assert not thread.is_alive()
    assert not called
    assert result and result[0][0] == []
    assert "cancelled before it started" in result[0][-1]
    assert h.progress.current_task is None
