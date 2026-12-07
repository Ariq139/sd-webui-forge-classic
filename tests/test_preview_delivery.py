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
