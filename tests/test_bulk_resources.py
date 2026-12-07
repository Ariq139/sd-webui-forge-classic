from PIL import Image
import pytest

from modules.batch_resources import (bulk_scope, current_bulk, trim_saved_prefix,
                                     grid_pages, choose_microbatch, split_microbatches)


def test_gallery_retention_1000_images():
    with bulk_scope(True):
        images, texts = [], []
        cap = 4 * 32 * 32 * 4
        removed = 0
        for i in range(1000):
            images.append(Image.new("RGB", (32, 32)))
            texts.append(str(i))
            removed += trim_saved_prefix(images, texts, cap)
            assert len(images) <= 4
        assert texts == ["0", "1", "2", "3"]
        assert removed == 996


def test_grid_pages_preserve_order_and_bound():
    images = [Image.new("RGB", (128, 128)) for _ in range(100)]
    pages = list(grid_pages(images, 4 * 8 * 128**2))
    assert [im for page in pages for im in page] == images
    assert all(len(page) <= 4 for page in pages)


def test_microbatch_order_and_estimate():
    assert choose_microbatch(12, lambda n: n * 100, 450) == 4
    assert choose_microbatch(12, lambda n: n * 100, 0) == 1
    assert split_microbatches([[3, 0, 4], [1, 2]], 2) == [[3, 0], [4], [1, 2]]


def test_scope_cleanup():
    with pytest.raises(RuntimeError):
        with bulk_scope(True) as state:
            assert current_bulk() is state
            raise RuntimeError("test")
    assert current_bulk() is None


def test_byte_lru_evicts_and_accounts_replacement():
    from modules.batch_resources import ByteLRU, keep_idle_allocator
    cache = ByteLRU(12, 3)
    assert cache.put("a", 1, 5) and cache.put("b", 2, 5)
    assert cache.get("a") == 1
    assert cache.put("c", 3, 5)
    assert cache.get("b") is None and cache.used == 10
    assert cache.put("a", 4, 2) and cache.used == 7
    assert not cache.put("huge", 1, 20)
    cache.clear()
    assert cache.used == 0
    assert keep_idle_allocator(2 * 1024**3, 1024**3, 64 * 1024**2)
    assert not keep_idle_allocator(1024**3, 1024**3, 64 * 1024**2)


def test_save_worker_drains_and_preserves_png_metadata(tmp_path):
    image = Image.new("RGB", (16, 16), "red")
    filename = str(tmp_path / "test.png")
    with bulk_scope(True) as state:
        state.saver.submit_png(image, filename, (("parameters", "seed: 42"),), 85)
        image.putpixel((0, 0), (0, 0, 0))
        assert state.saver.pending is not None
    assert current_bulk() is None
    with Image.open(filename) as loaded:
        assert loaded.info["parameters"] == "seed: 42"
        assert loaded.getpixel((0, 0)) == (255, 0, 0)
    assert image.already_saved_as == filename


def test_scope_cleanup_on_save_failure(tmp_path):
    with pytest.raises(OSError):
        with bulk_scope(True) as state:
            state.saver.submit_png(Image.new("RGB", (1, 1)), str(tmp_path / "missing" / "x.png"), None, 85)
    assert current_bulk() is None


def test_numbered_saves_sequence_cache():
    with bulk_scope(True) as state:
        assert state.saver.next_sequence("out", "", lambda: 17) == 17
        assert state.saver.next_sequence("out", "", lambda: 99) == 18
        state.saver.note_sequence("out", "", 21)
        assert state.saver.next_sequence("out", "", lambda: 99) == 22


def test_dormant_graph_eviction_is_owner_specific():
    from modules.batch_resources import evict_bulk_graph

    class Slot:
        def __init__(self, owner):
            self.key = (id(owner),)
            self.cleared = False

        def clear(self):
            self.cleared = True

    owner, other = object(), object()
    with bulk_scope(True) as state:
        slot = Slot(owner)
        state.graph = slot
        evict_bulk_graph(other)
        assert state.graph is slot and not slot.cleared
        evict_bulk_graph(owner)
        assert state.graph is None and slot.cleared
