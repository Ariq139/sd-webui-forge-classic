from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from backend.krea_transfer_policy import (MIB, _TIMING, fusion_is_cold, graph_worth_trying,
                                         phase_resident_set, record_fusion, remember_timing,
                                         restore_timing, segment_width, timing_key)
from backend.native_gqa import compatible_gqa, grouped_attention


def test_cache_feedback_recovers_from_repeated_misses_and_revision_change():
    model = torch.nn.Linear(1, 1)
    assert not fusion_is_cold(model, "r")
    for _ in range(6):
        record_fusion(model, "r", True)
    assert fusion_is_cold(model, "r")
    assert not fusion_is_cold(model, "new")
    for _ in range(3):
        record_fusion(model, "r", False)
    assert not fusion_is_cold(model, "r")
    record_fusion(model, "new", True)
    assert not fusion_is_cold(model, "new")


def row(name, size):
    m = SimpleNamespace(parameters_manual_cast=True)
    return (size, size, "diffusion_model." + name, m, {"weight": torch.zeros(1)})


def test_phase_swap_stays_within_original_budget_and_never_requires_hit():
    loading = [row("txtfusion.a", 10), row("blocks.0.a", 10), row("blocks.1.a", 10)]
    assert phase_resident_set(loading, 31, 0, cold=False) is None
    plan = phase_resident_set(loading, 31, 0, cold=True)
    assert plan == {"diffusion_model.blocks.0.a", "diffusion_model.blocks.1.a"}
    assert sum(r[1] for r in loading if r[2] in plan) == 20
    assert phase_resident_set(loading, 31, 0, cold=True, selected=plan) is None
    # A shared parameter makes the placement arithmetic ambiguous.
    loading[1][4]["weight"] = loading[0][4]["weight"]
    assert phase_resident_set(loading, 31, 0, cold=True) is None


@pytest.mark.parametrize("budget,retained", [(128*MIB, 0), (64*MIB, 12*MIB), (64*MIB, 64*MIB)])
def test_stream_tiles_respect_remaining_budget(budget, retained):
    n, k, m, element = 16384, 6144, 1400, 2
    width = segment_width(n, k, m, element, budget, retained)
    if budget <= retained:
        assert width == 0
    else:
        assert 0 < width < n and width % 128 == 0
        assert m*(k+4) + width*(2*(k+4)+m*element) <= min(64*MIB, budget-retained)


@pytest.mark.parametrize("budget", [32*MIB, 64*MIB, 128*MIB])
@pytest.mark.parametrize("retained", [0, 12*MIB, 64*MIB])
@pytest.mark.parametrize("row_scale", [True, False])
def test_stream_scale_expansion_is_charged(budget, retained, row_scale):
    n, k, m, element = 16384, 6144, 1400, 2
    width = segment_width(n, k, m, element, budget, retained, row_scale=row_scale)
    if width:
        assert width % 128 == 0 and 0 < width < n
        actual = m*(k+4) + width*(2*k + (8 if row_scale else 4) + m*element) + (0 if row_scale else 8)
        assert actual <= min(64*MIB, budget-retained)


def test_transfer_profile_is_bounded_revision_specific_and_clamps_margin():
    _TIMING.clear()
    owner = torch.nn.Linear(2, 2)
    src = SimpleNamespace(copy_ms=3.0, compute_ms=5.0, samples=4, deep=False)
    margin = SimpleNamespace(margin=900, floor=384, ceiling=768)
    key = timing_key(owner, "r", "cuda:0", (1, 2), 128, True)
    remember_timing(owner, key, src, margin)
    dst = SimpleNamespace()
    assert restore_timing(owner, key, dst, margin)
    assert (dst.copy_ms, dst.compute_ms, dst.samples, dst.deep, margin.margin) == (3, 5, 4, False, 768)
    assert not restore_timing(owner, timing_key(owner, "new", "cuda:0", (1, 2), 128, True), dst, margin)
    assert not restore_timing(torch.nn.Linear(2, 2), key, dst, margin)
    for i in range(10):
        remember_timing(owner, timing_key(owner, i, "cuda:0", (1, 2), 128, True), src, margin)
    assert len(_TIMING) == 8
    _TIMING.clear()


@pytest.mark.parametrize("offloaded,budget,staged,headroom,expected", [
    (True, 128, False, True, False), (True, 0, False, True, True),
    (False, 128, False, True, True), (False, 0, True, True, False),
    (False, 0, False, False, False),
])
def test_graph_does_not_replace_live_transfer_overlap(offloaded,budget,staged,headroom,expected):
    assert graph_worth_trying(offloaded=offloaded, prefetch_budget=budget,
                              staging_active=staged, enough_headroom=headroom) is expected


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_image_query_suffix_preserves_all_keys_and_values(dtype):
    torch.manual_seed(31)
    q = torch.randn(1, 6, 19, 8, dtype=dtype)
    k = torch.randn(1, 2, 19, 8, dtype=dtype)
    v = torch.randn_like(k)
    suffix = q[:, :, 7:]
    assert not compatible_gqa(suffix, k, v, None, {})
    assert compatible_gqa(suffix, k, v, None, {}, rectangular=True)
    assert not compatible_gqa(suffix, k, v, torch.ones(12, 19), {}, rectangular=True)
    expected = F.scaled_dot_product_attention(q, k.repeat_interleave(3, 1), v.repeat_interleave(3, 1))
    expected = expected[:, :, 7:].transpose(1, 2).reshape(1, 12, 48)
    actual = grouped_attention(suffix, k, v)
    torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)
