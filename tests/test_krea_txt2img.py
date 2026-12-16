"""CPU oracles for txt2img-only Krea execution; CUDA experiments need hardware."""
from collections import namedtuple
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from backend.krea_txt2img import (ActivationScratch, live_reserve, prefetch_targets,
                                  prompt_token_bound, query_tiled_gqa, staged_swiglu,
                                  suspend_text_sampling, _ACTIVE)
from backend.krea_txt2img_cache import CpuOutputCache, tensor_key


MIB = 1024**2
Schedule = namedtuple("Schedule", ["end_at_step", "cond"])


class Composition:
    def __init__(self, schedules, weight=1.0):
        self.schedules, self.weight = schedules, weight


class Conditioning:
    def __init__(self, batch):
        self.batch = batch


def condition(tokens):
    return Schedule(20, torch.empty((tokens, 12, 2560), device="meta"))


def test_maximum_real_condition_tokens_across_schedule_and_cfg():
    cond = Conditioning([[Composition([condition(24), condition(48)])],
                         [Composition([condition(16)])]])
    assert prompt_token_bound(cond, [[condition(64)]], Conditioning, Composition, Schedule) == 64
    assert prompt_token_bound(cond, None, Conditioning, Composition, Schedule) == 48
    assert prompt_token_bound(Conditioning([[Composition([condition(24)], 0.5)]]),
                              None, Conditioning, Composition, Schedule) is None
    assert prompt_token_bound(Conditioning([[Composition([Schedule(10, torch.empty(5, 4))])]]),
                              None, Conditioning, Composition, Schedule) is None


def test_geometry_reservation_monotonic_and_rejects_video():
    base = live_reserve((1, 16, 1, 64, 64), 2, 6144, 16384, 2, 32)
    assert base > 256 * MIB
    assert live_reserve((1, 16, 1, 64, 64), 2, 6144, 16384, 2, 512) > base
    assert live_reserve((2, 16, 1, 64, 64), 2, 6144, 16384, 2, 32) > base
    assert live_reserve((1, 16, 1, 128, 128), 2, 6144, 16384, 2, 32) > base
    assert live_reserve((1, 16, 2, 64, 64), 2, 6144, 16384, 2, 32) == 0


def test_prefetch_skips_resident_blocks_and_limits_lookahead():
    plan = [True, False, True, True, False, True]
    assert prefetch_targets(plan, 0, True) == [2, 3]
    assert prefetch_targets(plan, 0, False) == [2]
    assert prefetch_targets(plan, 3, True) == [5]
    assert prefetch_targets([True, False, False, False, True], 0, True) == []
    assert prefetch_targets(plan, 5, True) == []


def test_readonly_optional_oom_is_sticky_and_unrelated_errors_propagate(monkeypatch):
    from types import SimpleNamespace
    from backend import prefetch_runtime
    from backend.krea_batch_policy import try_readonly_optional
    session = SimpleNamespace(failed_optional_features=set())
    monkeypatch.setattr(prefetch_runtime, "current_prefetch_session", lambda: session)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    def fail():
        raise torch.cuda.OutOfMemoryError("injected optional allocation failure")
    assert try_readonly_optional(fail, feature="test") is None
    assert try_readonly_optional(lambda: pytest.fail("retried failed fastpath"), feature="test") is None
    assert try_readonly_optional(lambda: 5, feature="other") == 5
    def unrelated():
        raise RuntimeError("invalid kernel")
    with pytest.raises(RuntimeError, match="invalid kernel"):
        try_readonly_optional(unrelated, feature="other")


def test_scratch_is_bounded_and_nested_borrows_cannot_alias():
    scratch = ActivationScratch(128)
    x = torch.zeros(1, dtype=torch.float32)
    with scratch.borrow(x, (4, 4)) as a:
        a.fill_(3)
        with scratch.borrow(x, (4, 4)) as b:
            b.zero_()
            assert a.data_ptr() != b.data_ptr()
        assert torch.all(a == 3)
        address = a.data_ptr()
    with scratch.borrow(x, (2, 4)) as a:
        assert a.data_ptr() == address
    with scratch.borrow(x, (16, 16)) as large:
        assert large.data_ptr() != address
    assert scratch.buffer.numel() * scratch.buffer.element_size() <= 128
    scratch.clear()
    assert scratch.buffer is None


@pytest.mark.parametrize("rows", [1, 3, 8])
def test_staged_swiglu_preserves_projection_order_and_arithmetic(rows):
    torch.manual_seed(7)
    x = torch.randn(2, 5, 4)
    weights = {"gate": torch.randn(9, 4), "up": torch.randn(9, 4), "down": torch.randn(4, 9)}
    calls = []

    def project(name, source, tile, consume):
        calls.append(name)
        for start in range(0, len(source), tile):
            stop = min(start + tile, len(source))
            consume(start, stop, F.linear(source[start:stop], weights[name]))

    scratch = ActivationScratch(1024)
    original = x.clone()
    actual = staged_swiglu(x, 9, 4, rows, project, scratch)
    expected = F.linear(F.silu(F.linear(x, weights["gate"])) * F.linear(x, weights["up"]), weights["down"])
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
    assert calls == ["gate", "up", "down"]
    assert torch.equal(x, original)
    # Output must not alias the reused hidden workspace.
    keep = actual.clone()
    staged_swiglu(x * 2, 9, 4, rows, project, scratch)
    assert torch.equal(actual, keep)


@pytest.mark.parametrize("rows", [1, 3, 16])
def test_query_tiling_keeps_all_keys_and_head_groups(rows):
    torch.manual_seed(8)
    q = torch.randn(2, 6, 9, 4)
    k, v = torch.randn(2, 2, 9, 4), torch.randn(2, 2, 9, 4)
    actual = query_tiled_gqa(q, k, v, rows)
    expected = F.scaled_dot_product_attention(q, k.repeat_interleave(3, 1),
                                              v.repeat_interleave(3, 1), dropout_p=0.0)
    torch.testing.assert_close(actual, expected.transpose(1, 2).reshape(2, 9, 24),
                               rtol=1e-5, atol=2e-6)


def test_cpu_output_cache_bounds_mutation_and_lru():
    cache = CpuOutputCache(64, 2)
    value = torch.ones(8)
    cache.put("a", (value,))
    cache.put("b", (value,))
    value.zero_()
    hit = cache.get("a", "cpu")[0]
    assert torch.all(hit == 1)
    hit.zero_()
    assert torch.all(cache.get("a", "cpu")[0] == 1)
    cache.put("c", (torch.ones(8),))
    assert list(cache.entries) == ["a", "c"] and cache.used == 64
    cache.put("too_big", (torch.ones(17),))
    assert "too_big" not in cache.entries
    cache.clear()
    assert cache.used == 0


def test_tensor_keys_are_exact_dtype_shape_and_content():
    x = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    assert tensor_key(x) == tensor_key(x.clone())
    assert tensor_key(x) != tensor_key(x.reshape(4, 3))
    assert tensor_key(x) != tensor_key(x.float())
    x[0, 0] = 3
    assert tensor_key(x) != tensor_key(torch.arange(12, dtype=torch.bfloat16).reshape(3, 4))
    assert tensor_key(x, 1) is None
    assert tensor_key(torch.tensor(1.0)) != tensor_key(torch.tensor(2.0))


def test_graph_suspension_restores_request_scope_even_on_exception():
    marker = SimpleNamespace()
    token = _ACTIVE.set(marker)
    try:
        with pytest.raises(RuntimeError):
            with suspend_text_sampling():
                assert _ACTIVE.get() is None
                raise RuntimeError("fixture")
        assert _ACTIVE.get() is marker
    finally:
        _ACTIVE.reset(token)
