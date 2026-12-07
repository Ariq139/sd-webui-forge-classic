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
