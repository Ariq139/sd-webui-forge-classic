from types import SimpleNamespace

import pytest
import torch

from backend.model_fit import fit_rows, layerwise_chunks, optional_budget, text_fusion_chunk


def rows(sizes):
    return [(size, size, f"diffusion_model.blocks.{i}", SimpleNamespace(parameters_manual_cast=True),
             {"weight": torch.nn.Parameter(torch.zeros(1))}) for i, size in enumerate(sizes)]


def test_fresh_fit_improves_bytes_without_more_scratch():
    # The 8-byte row sets the scratch ceiling; replacing the resident
    # 5-byte row with two 3-byte rows improves the fit within that ceiling.
    loading = rows([8, 5, 3, 3, 1])
    assert fit_rows(loading, 16, 0, minimum_gain=1) == frozenset(
        {"diffusion_model.blocks.2", "diffusion_model.blocks.3", "diffusion_model.blocks.4"})


def test_explicit_plan_not_demoted():
    loading = rows([7, 4, 3, 3, 3])
    selected = {"diffusion_model.blocks.0", "diffusion_model.blocks.1"}
    improved = fit_rows(loading, 17, 0, selected, minimum_gain=1)
    assert improved is None or selected <= improved


def test_alias_or_partial_placement_declines():
    loading = rows([7, 4, 3, 3, 3])
    loading[1][4]["weight"] = loading[0][4]["weight"]
    assert fit_rows(loading, 17, 0, minimum_gain=1) is None
    loading = rows([7, 4, 3, 3, 3])
    loading[0][3].forge_patched_weights = True
    assert fit_rows(loading, 17, 0, minimum_gain=1) is None


@pytest.mark.parametrize("chunk", [1, 2, 5])
def test_text_fusion_chunks_keep_taps_independent_and_input_owned(chunk):
    x = torch.randn(5, 3, 4)
    original = x.clone()
    def block(part, amount):
        return part.add_(amount).mul_(2)
    actual = layerwise_chunks(x, [1, 2], chunk, lambda amount, part: block(part, amount))
    torch.testing.assert_close(actual, block(block(original.clone(), 1), 2), rtol=0, atol=0)
    assert torch.equal(x, original)


def test_text_chunk_failure_preserves_input():
    x = torch.ones(4, 3, 2)
    def fail(block, part):
        part.zero_()
        raise torch.OutOfMemoryError("fixture")
    with pytest.raises(torch.OutOfMemoryError):
        layerwise_chunks(x, [1], 1, fail)
    assert torch.all(x == 1)


def test_optional_budget_and_chunk_geometry():
    assert optional_budget(100, 40, 80, 50) == 30
    assert optional_budget(100, 110, 80, 50) == 0
    assert optional_budget(100, 0, 20, 50) == 0
    assert text_fusion_chunk(12, 32, 4, 8, 2, cap=4096) == 2
    assert text_fusion_chunk(12, 32, 4, 8, 2, cap=1) == 1
