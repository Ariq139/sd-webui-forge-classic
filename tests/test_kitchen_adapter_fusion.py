import pytest
from backend.kitchen_adapter_fusion import bypass_geometry


def test_bypass_bounds():
    assert bypass_geometry(128, 6144, 6144, 16, 2)
    assert not bypass_geometry(1024, 6144, 6144, 16, 2)
    assert not bypass_geometry(128, 6144, 6144, 128, 2)
    assert not bypass_geometry(512, 6144, 6144, 16, 2)
    assert not bypass_geometry(0, 6144, 6144, 16, 2)


def test_experimental_bypass_bounds_are_separate():
    assert not bypass_geometry(768, 4096, 4096, 48, 2)
    assert bypass_geometry(768, 4096, 4096, 48, 2, extended=True)
    assert not bypass_geometry(1200, 4096, 4096, 48, 2, extended=True)
    assert not bypass_geometry(768, 4096, 4096, 80, 2, extended=True)
    assert not bypass_geometry(1024, 4096, 8192, 64, 2, extended=True)
