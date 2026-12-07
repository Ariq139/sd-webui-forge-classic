import gc
from unittest.mock import patch

import torch

from backend import file_backed_weights as backing


def test_map_preserves_exact_bytes_and_lifetime(tmp_path):
    before = backing._LIVE_BYTES
    source = torch.randn(24, 16, dtype=torch.bfloat16)
    with patch.object(backing.shutil, "disk_usage") as usage:
        usage.return_value.free = 10 * 1024**3
        result = backing.map_tensor(source, tmp_path, minimum_bytes=1)
    assert result is not None and backing.is_file_backed(result)
    assert backing._LIVE_BYTES == before + source.numel() * source.element_size()
    assert result.data_ptr() != source.data_ptr()
    assert torch.equal(result.view(torch.uint8), source.view(torch.uint8))
    param = torch.nn.Parameter(result, requires_grad=False)
    del result
    gc.collect()
    assert backing.is_file_backed(param) and backing._LIVE_BYTES > before
    del param
    gc.collect()
    assert backing._LIVE_BYTES == before


def test_spill_preserves_linear_output_and_skips_aliases(tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8), torch.nn.Linear(8, 8))
    model[1].weight = model[0].weight
    shared = model[0].weight
    x = torch.randn(2, 8)
    with torch.no_grad():
        expected = model(x)
        with patch.object(backing.shutil, "disk_usage") as usage:
            usage.return_value.free = 10 * 1024**3
            assert backing.spill_weights(model, tmp_path, minimum_bytes=1) > 0
        assert model[0].weight is shared and model[1].weight is shared
        assert backing.is_file_backed(model[2].weight)
        torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
        assert backing.spill_weights(torch.nn.Module(), tmp_path, minimum_bytes=1) == 0


def test_disk_or_budget_decline_preserves_source(tmp_path):
    source = torch.ones(8)
    before = backing._LIVE_BYTES
    with patch.object(backing.shutil, "disk_usage") as usage:
        usage.return_value.free = 0
        assert backing.map_tensor(source, tmp_path, minimum_bytes=1) is None
    with patch.object(backing, "_MAX_BYTES", 0), patch.object(backing.shutil, "disk_usage") as usage:
        usage.return_value.free = 10 * 1024**3
        assert backing.map_tensor(source, tmp_path, minimum_bytes=1) is None
    assert backing._LIVE_BYTES == before and torch.equal(source, torch.ones(8))


def test_shared_view_prevents_replacing_original_storage(tmp_path):
    model = torch.nn.Linear(8, 8)
    model.register_buffer("view", model.weight.detach()[0])
    original = model.weight
    with patch.object(backing.shutil, "disk_usage") as usage:
        usage.return_value.free = 10 * 1024**3
        backing.spill_weights(model, tmp_path, minimum_bytes=1)
    assert model.weight is original
    assert model.view.untyped_storage().data_ptr() == original.untyped_storage().data_ptr()
