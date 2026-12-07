from types import SimpleNamespace
import pytest

from modules.grid_policy import (DEFAULT_THRESHOLD, completed_images, grid_request_scope,
                                 normalize_threshold, requested_images, skip_automatic_grid)


@pytest.mark.parametrize("count,threshold,expected", [
    (1, 32, False), (31, 32, False), (32, 32, True), (50, 32, True),
    (63, 64, False), (64, 64, True), (65, 64, True),
    (1000, 0, False), (1, 1, True),
])
def test_inclusive_threshold(count, threshold, expected):
    assert skip_automatic_grid(threshold, requested=count, completed=count) is expected


def test_requested_images_not_number_of_sampling_calls():
    assert requested_images(4, 25) == 100
    assert requested_images(4, 2, [[0], [1, 2, 3], [4], [5, 6, 7]]) == 8
    assert requested_images(4, 2, [list(range(4)), list(range(4, 8)), [8, 9]]) == 10


def test_directory_request_count_and_scope_cleanup():
    with pytest.raises(RuntimeError):
        with grid_request_scope(64):
            assert requested_images(2, 1) == 64
            with grid_request_scope(2):
                assert requested_images(2, 1) == 64
            raise RuntimeError("generation failed")
    assert requested_images(2, 1) == 2


def test_interrupted_and_trimmed_jobs_use_original_request():
    assert skip_automatic_grid(32, requested=100, completed=5)
    assert skip_automatic_grid(32, requested=10, completed=32)
    assert completed_images([object(), SimpleNamespace(_forge_auxiliary=True)], omitted=30) == 31
    assert not skip_automatic_grid(32, requested=10, completed=31)


def test_infinite_and_preserve_script_api_paths():
    assert skip_automatic_grid(32, requested=1, completed=1, infinite=True)
    assert not skip_automatic_grid(0, requested=100, completed=100, infinite=True)
    assert not skip_automatic_grid(32, requested=100, completed=100, preserve=True)
    assert not skip_automatic_grid(32, requested=1, completed=1, infinite=True, preserve=True)


@pytest.mark.parametrize("value", [-1, 2.5, float("inf"), float("nan"), None, "0", True])
def test_invalid_setting_uses_default(value):
    assert normalize_threshold(value) == DEFAULT_THRESHOLD


def test_integer_number_component_values():
    assert DEFAULT_THRESHOLD == 32
    assert normalize_threshold(0) == 0
    assert normalize_threshold(64.0) == 64
