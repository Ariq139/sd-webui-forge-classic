import pytest
from backend.kitchen_adapter_fusion import bypass_geometry


def test_bypass_bounds():
    assert bypass_geometry(128, 6144, 6144, 16, 2)
    assert not bypass_geometry(1024, 6144, 6144, 16, 2)
    assert not bypass_geometry(128, 6144, 6144, 128, 2)
    assert not bypass_geometry(512, 6144, 6144, 16, 2)
    assert not bypass_geometry(0, 6144, 6144, 16, 2)
