from PIL import Image
import io

from modules.completed_gallery import CompletedGallery, thumbnail
from modules.ui_result_recovery import public_task


def token(n=1):
    return f"task({n:032x}.{n+1:032x}.m)"


def start(cache, key, expected=50, infinite=False):
    cache.start(key, "txt2img")
    task = public_task(key)
    cache.begin_attempt(task)
    assert cache.enable(task, expected, infinite)
    return task


def test_25_of_50_saved_images_while_running(tmp_path):
    cache = CompletedGallery()
    key = token()
    task = start(cache, key)
    for i in range(25):
        image = Image.new("RGB", (64, 32), (i, 0, 0))
        path = tmp_path / f"{i}.png"
        image.save(path)
        image.already_saved_as = str(path)
        cache.publish(task, image, 100 + i, f"Seed: {100+i}")
    summary = cache.summary(key, "txt2img")
    assert summary["completed"] == 25 and summary["expected"] == 50
    assert not summary["finished"]
    latest = cache.page(key, "txt2img", -1)
    assert latest["pages"] == 3 and len(latest["entries"]) == 1
    first = cache.page(key, "txt2img", 0)
    assert len(first["entries"]) == 12 and first["entries"][0]["seed"] == "100"
    entry = cache.get(key, "txt2img", first["entries"][0]["id"])
    assert entry.png is None
    with entry.open() as stream:
        assert stream.read() == (tmp_path / "0.png").read_bytes()
    with Image.open(io.BytesIO(thumbnail(entry))) as preview:
        assert preview.size == (64, 32)
    cache.finish(key)
    assert cache.summary(key, "txt2img")["finished"]


def test_private_task_and_retry():
    cache = CompletedGallery()
    key = token()
    task = start(cache, key)
    cache.publish(task, Image.new("RGB", (8, 8)), 42, "Seed: 42")
    old = cache.page(key, "txt2img", 0)["entries"][0]["id"]
    assert cache.page(public_task(key), "txt2img", 0) is None
    assert cache.page(key, "img2img", 0) is None
    assert cache.get(token(9), "txt2img", old) is None
    cache.begin_attempt(task)
    assert cache.summary(key, "txt2img")["completed"] == 0
    assert cache.summary(key, "txt2img")["attempt"] == 2
    assert cache.enable(task, 50)
    cache.publish(task, Image.new("RGB", (8, 8)), 43, "Seed: 43")
    page = cache.page(key, "txt2img", 0)
    assert page["attempt"] == 2 and page["completed"] == 1
    assert page["entries"][0]["id"] > old and cache.get(key, "txt2img", old) is None


def test_unsaved_buffer_bounds_and_expiry():
    now = [0]
    cache = CompletedGallery(budget=2048, limit=3, ttl=10, clock=lambda: now[0])
    key = token()
    task = start(cache, key, 0, infinite=True)
    for i in range(1000):
        cache.publish(task, Image.new("RGB", (8, 8), "blue"), i, f"Seed: {i}")
        assert cache.jobs[key].used <= cache.budget
        assert len(cache.jobs[key].entries) <= 3
    page = cache.page(key, "txt2img", -1)
    assert page["completed"] == 1000 and page["expected"] is None
    assert page["retained"] <= 3
    entry = cache.get(key, "txt2img", page["entries"][-1]["id"])
    with entry.open() as stream, Image.open(stream) as image:
        assert image.getpixel((0, 0)) == (0, 0, 255)
        assert image.info["parameters"] == "Seed: 999"
    cache.finish(key)
    now[0] = 11
    assert cache.summary(key, "txt2img") is None


def test_overwritten_saved_file_cannot_be_replayed(tmp_path):
    import pytest
    cache = CompletedGallery()
    key = token()
    task = start(cache, key)
    image = Image.new("RGB", (8, 8))
    path = tmp_path / "image.png"
    image.save(path)
    image.already_saved_as = str(path)
    cache.publish(task, image, 1, "")
    entry = cache.get(key, "txt2img", 1)
    path.write_bytes(b"replacement")
    with pytest.raises(OSError):
        entry.open()


def test_previous_jobs_bounded_and_single_image_not_admitted():
    cache = CompletedGallery(jobs=2)
    for i in range(1, 5):
        key = token(i)
        task = start(cache, key)
        cache.publish(task, Image.new("RGB", (8, 8)), i, "")
        cache.finish(key)
    assert len(cache.jobs) == 2
    assert cache.summary(token(1), "txt2img") is None
    cache.start(token(9), "txt2img")
    cache.begin_attempt(public_task(token(9)))
    assert not cache.enable(public_task(token(9)), 1)
    cache.finish(token(9))
    assert cache.summary(token(9), "txt2img") is None


def test_configured_expiry_applies_only_after_completion():
    now = [0]
    cache = CompletedGallery(ttl=10, clock=lambda: now[0])
    key = token()
    task = start(cache, key)
    now[0] = 20000
    assert cache.summary(key, "txt2img") is not None
    cache.finish(key, ttl=10800)
    now[0] += 1801
    assert cache.summary(key, "txt2img")["finished"]
    now[0] += 10800
    assert cache.summary(key, "txt2img") is None


def test_full_view_and_selected_action_use_original_capability_and_metadata(tmp_path):
    import json
    from modules.completed_gallery import full_view, selected_entry, decode_selected
    cache = CompletedGallery()
    key = token()
    task = start(cache, key)
    path = tmp_path / "original.png"
    image = Image.new("RGB", (768, 512), "blue")
    image.save(path)
    image.already_saved_as = str(path)
    cache.publish(task, image, 123, "Seed: 123")
    raw = json.dumps({"token": key, "image_id": 1})
    entry = selected_entry(raw, "txt2img", cache=cache)
    assert entry is not None
    assert selected_entry(raw, "img2img", cache=cache) is None
    assert selected_entry(json.dumps({"token": public_task(key), "image_id": 1}), "txt2img", cache=cache) is None
    assert selected_entry(json.dumps({"token": key, "image_id": True}), "txt2img", cache=cache) is None
    assert selected_entry(json.dumps({"token": key, "image_id": 1, "path": str(path)}), "txt2img", cache=cache) is None
    source, mime, size = full_view(entry)
    with source:
        assert mime == "image/png"
        assert source.read() == path.read_bytes()
        assert size == path.stat().st_size
    with decode_selected(entry) as selected:
        assert selected.size == (768, 512)
        assert selected.info["parameters"] == "Seed: 123"
        assert selected.getpixel((0, 0)) == (0, 0, 255)
    cache.begin_attempt(task)
    assert selected_entry(raw, "txt2img", cache=cache) is None


def test_full_view_non_browser_format_and_pixel_limit(tmp_path, monkeypatch):
    import pytest
    import modules.completed_gallery as completed
    cache = CompletedGallery()
    key = token()
    task = start(cache, key)
    image = Image.new("RGB", (32, 24), "red")
    path = tmp_path / "original.tiff"
    image.save(path)
    image.already_saved_as = str(path)
    cache.publish(task, image, 1, "")
    entry = cache.get(key, "txt2img", 1)
    source, mime, size = completed.full_view(entry)
    with source, Image.open(source) as view:
        assert mime == "image/png" and size > 0
        assert view.size == image.size and view.getpixel((0, 0)) == (255, 0, 0)
    monkeypatch.setattr(completed, "MAX_PREVIEW_PIXELS", 100)
    with pytest.raises(ValueError):
        completed.full_view(entry)
    with pytest.raises(ValueError):
        completed.decode_selected(entry)
