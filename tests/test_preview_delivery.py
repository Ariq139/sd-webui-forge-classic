import io
from concurrent.futures import ThreadPoolExecutor

from PIL import Image
from modules.preview_delivery import PreviewCache


def test_mobile_frame_is_bounded_and_cached():
    cache = PreviewCache()
    cache.clear("job")
    img = Image.new("RGB", (2048, 1024), "red")
    first = cache.encode("job", 1, img, "jpeg", 512)
    assert first[0] == "jpeg"
    with Image.open(io.BytesIO(first[1])) as preview:
        assert preview.size == (512, 256)
    with ThreadPoolExecutor(4) as pool:
        values = list(pool.map(lambda _: cache.encode("job", 1, img, "jpeg", 512), range(20)))
    assert all(value is first for value in values)
    cache.clear("next")
    assert cache.encode("job", 2, img, "jpeg", 512) is None
    assert cache.used == 0


def test_preview_cache_count_and_byte_limit():
    cache = PreviewCache(budget=8192, limit=2)
    cache.clear("job")
    img = Image.new("RGB", (128, 128))
    for i in range(100):
        cache.encode("job", i, img, "jpeg", 384)
        assert len(cache.entries) <= 2 and cache.used <= cache.budget
    assert all(key[0] >= 98 for key in cache.entries)


def test_desktop_preview_uses_original_size_and_format():
    cache = PreviewCache()
    cache.clear("job")
    img = Image.new("RGBA", (1024, 256))
    fmt, payload = cache.encode("job", 1, img, "png")
    assert fmt == "png"
    with Image.open(io.BytesIO(payload)) as decoded:
        assert decoded.size == img.size and decoded.mode == img.mode


def test_task_transition_does_not_wait_for_or_publish_obsolete_encode(monkeypatch):
    from threading import Event
    cache = PreviewCache()
    cache.clear("job")
    entered, release = Event(), Event()
    original = Image.Image.save

    def slow_save(image, *args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(image, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", slow_save)
    with ThreadPoolExecutor(2) as pool:
        future = pool.submit(cache.encode, "job", 1, Image.new("RGB", (512, 512)), "jpeg", 384)
        assert entered.wait(5)
        try:
            pool.submit(cache.clear, "next").result(timeout=2)
        finally:
            release.set()
        assert future.result(timeout=5) is None
    assert cache.task == "next" and cache.used == 0
