"""Offline GGUF rule admission. No quantized kernels required."""
import json
from unittest.mock import patch

import torch

from backend.gguf_dispatch_calibration import (
    _rules, gguf_key, should_skip_llamacpp)


def test_exact_gguf_dispatch_key_and_version(tmp_path):
    key = gguf_key("Q4_K", 16, 2048, 3072, "float16", False)
    file = tmp_path / "gguf-calibration.json"
    file.write_text(json.dumps({"torch": "2.10.0", "device": "sm86",
                                "skip_llamacpp": [key]}))
    with patch.dict("os.environ", {"FORGE_GGUF_CALIBRATION": str(file)}):
        _rules.cache_clear()
        try:
            class FakeCuda:
                is_cuda = True
                dtype = torch.float16
                shape = (16, 3072)
                def numel(self):
                    return 16 * 3072
            x = FakeCuda()
            assert should_skip_llamacpp("2.10.0", (8, 6), "Q4_K", x, (2048, 3072), False)
            assert not should_skip_llamacpp("2.10.1", (8, 6), "Q4_K", x, (2048, 3072), False)
            assert not should_skip_llamacpp("2.10.0", (8, 6), "Q4_K", x, (2048, 3072), True)
            assert not should_skip_llamacpp("2.10.0", (8, 9), "Q4_K", x, (2048, 3072), False)
        finally:
            _rules.cache_clear()
