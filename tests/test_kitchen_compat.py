from types import SimpleNamespace
from backend.kitchen_compat import compatible_release, canonical_int8_params


def test_only_audited_releases_and_legacy_default():
    for release in (None, "0.2.41", "0.2.45", "0.3.0", "0.2.44.dev0"):
        assert not compatible_release(release, True)
    assert compatible_release("0.2.40")
    for release in ("0.2.43", "0.2.44"):
        assert not compatible_release(release)
        assert compatible_release(release, True)


def test_resident_layout_cannot_enter_row_major_adapters():
    assert canonical_int8_params(SimpleNamespace(transposed=False))
    assert canonical_int8_params(SimpleNamespace(transposed=False, tiled=False))
    assert not canonical_int8_params(SimpleNamespace(tiled=True))
    assert not canonical_int8_params(SimpleNamespace(transposed=True))
