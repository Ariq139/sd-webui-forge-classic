"""CPU-only calibration admission and rule parser tests."""
import json
from unittest.mock import patch

from backend.attention_calibration import calibrated_sdpa, shape_key, _rules


def test_shape_key_includes_stride_layout_contract():
    assert shape_key(1, 16, 512, 77, 64, "float16", True) != (
        shape_key(1, 16, 512, 77, 64, "float16", False))


def test_exact_offline_rule_with_version_and_device_guard(tmp_path):
    key = shape_key(1, 16, 512, 77, 64, "float16", True)
    path = tmp_path / "attention.json"
    path.write_text(json.dumps({"torch": "2.10.0", "device": "sm86",
                                "rules": {key: False}}))
    with patch.dict("os.environ", {"FORGE_ATTENTION_CALIBRATION": str(path)}):
        _rules.cache_clear()
        try:
            check = lambda ver, gpu, safe=True: calibrated_sdpa(
                ver, gpu, 1, 16, 512, 77, 64, "float16", True,
                baseline_safe=safe)
            assert check("2.10.0", (8, 6)) is False
            assert check("2.10.1", (8, 6)) is None
            assert check("2.10.0", (8, 9)) is None
            assert check("2.10.0", (8, 6), False) is None
        finally:
            _rules.cache_clear()
