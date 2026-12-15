import torch

from backend.sampling.invariant_cache import (
    cached_adapter_cast, cached_invariant, invariant_condition, invariant_revision,
    sampling_invariant_scope,
)


def test_cache_is_scoped_revision_and_condition_sensitive():
    module = torch.nn.Linear(4, 4).eval()
    x = torch.ones(1, 4)
    calls = []

    def compute():
        calls.append(1)
        return x + len(calls)

    with torch.no_grad(), sampling_invariant_scope(4096) as cache, invariant_revision("r1"):
        with invariant_condition("p1"):
            a = cached_invariant(module, "text", x, {}, compute)
            b = cached_invariant(module, "text", x, {}, compute)
            assert a is b
            assert len(calls) == 1
            cached_invariant(module, "text", x, {"patches": {}}, compute)
            assert len(calls) == 2
        with invariant_condition("p2"):
            cached_invariant(module, "text", x, {}, compute)
        with invariant_revision("r2"), invariant_condition("p1"):
            cached_invariant(module, "text", x, {}, compute)
        assert len(calls) == 4
        assert cache.bytes_used > 0
    assert cache.bytes_used == 0 and not cache.entries


def test_budget_tuple_and_alias_protection():
    module = torch.nn.Identity().eval()
    x = torch.ones(4)
    with torch.no_grad(), sampling_invariant_scope(32) as cache, invariant_revision(1), invariant_condition(1):
        a = cached_invariant(module, "text", x, {}, lambda: x.clone(), clone=True)
        a.zero_()
        b = cached_invariant(module, "text", x, {}, lambda: x.zero_(), clone=True)
        torch.testing.assert_close(b, torch.ones(4))
        cached_invariant(module, "kv", x, {}, lambda: (x.clone(), x.clone()))
        assert cache.bytes_used == 16
        assert len(cache.entries) == 1


def test_geometry_and_no_scope_bypass():
    module = torch.nn.Identity().eval()
    x = torch.ones(4)
    with torch.no_grad(), sampling_invariant_scope(1024), invariant_revision(1), invariant_condition(1):
        a = cached_invariant(module, "rope", x, {}, lambda: x + 1, geometry=(2, 2))
        b = cached_invariant(module, "rope", x, {}, lambda: x + 2, geometry=(1, 4))
        assert not torch.equal(a, b)
    assert cached_invariant(module, "rope", x, {}, lambda: x + 3).equal(x + 3)


def test_adapter_version_and_inference_tensor_bypass():
    source = torch.ones(2, 2)
    inputs = torch.ones(1, 2, dtype=torch.float64)
    calls = []

    def cast(t, device, dtype):
        calls.append(1)
        return t.to(device=device, dtype=dtype)

    with torch.no_grad(), sampling_invariant_scope(1024):
        a = cached_adapter_cast(source, inputs, cast)
        b = cached_adapter_cast(source, inputs, cast)
        assert a is b and len(calls) == 1
        source.add_(1)
        c = cached_adapter_cast(source, inputs, cast)
        assert len(calls) == 2 and c.equal(torch.full_like(c, 2))
        with torch.inference_mode():
            t = torch.ones(2, 2)
            cached_adapter_cast(t, inputs, cast)
            cached_adapter_cast(t, inputs, cast)
        assert len(calls) == 4

def test_adapter_reservation_shares_existing_cache_budget():
    from backend.sampling.invariant_cache import InvariantCache
    cache = InvariantCache(64, adapter_reserve=32)
    value = torch.zeros(4, dtype=torch.float32)
    assert cache.put(("invariant", 1), value.clone())
    assert cache.put(("invariant", 2), value.clone())
    assert not cache.put(("invariant", 3), value.clone())
    assert cache.put(("adapter", 1), value.clone(), adapter=True)
    assert cache.put(("adapter", 2), value.clone(), adapter=True)
    assert not cache.put(("adapter", 3), value.clone(), adapter=True)
    assert cache.bytes_used == 64 and cache.adapter_bytes == 32
    cache.clear()
    assert cache.bytes_used == cache.adapter_bytes == 0


def test_builtin_adapter_load_keeps_version_counter_inside_inference_mode(tmp_path):
    from safetensors.torch import save_file, load_file
    from backend.adapter_key_maps import read_versioned_adapter
    path = str(tmp_path / "adapter.safetensors")
    save_file({"down": torch.ones(2, 3)}, path)
    calls = []
    def cast(t, device, dtype):
        calls.append(t)
        return t.to(device=device, dtype=dtype)
    with torch.inference_mode(), sampling_invariant_scope(1024):
        source = read_versioned_adapter(load_file, path)["down"]
        assert not source.is_inference()
        inputs = torch.ones(1, 3, dtype=torch.float64)
        first = cached_adapter_cast(source, inputs, cast)
        assert cached_adapter_cast(source, inputs, cast) is first
        source.add_(1)
        second = cached_adapter_cast(source, inputs, cast)
        assert second is not first and len(calls) == 2
        torch.testing.assert_close(second, torch.full_like(second, 2))


def test_adaptive_cache_yields_to_base_transfer_without_readmission(capsys):
    from backend.sampling.invariant_cache import InvariantCache
    cache = InvariantCache(128, adapter_reserve=32, adaptive_adapters=True)
    value = torch.ones(8, dtype=torch.float32)
    assert cache.put(("invariant", 1), value.clone())
    assert cache.put(("adapter", 1), value.clone(), adapter=True)
    assert cache.put(("adapter", 2), value.clone(), adapter=True)
    cache.sources[1], cache.sources[2] = object(), object()
    assert cache.reclaim_adapters(1) == 32
    assert cache.bytes_used == 64 and cache.adapter_bytes == 32
    assert ("adapter", 1) in cache.entries and 2 not in cache.sources
    assert not cache.put(("adapter", 3), value.clone(), adapter=True)
    assert cache.reclaim_adapters(33) == 0
    cache.clear()
    assert cache.bytes_used == cache.adapter_bytes == 0


def test_adaptive_workspace_charge_only_for_active_adapter_scope():
    from backend.sampling.invariant_cache import retained_adaptive_invariant_bytes
    with sampling_invariant_scope(128) as cache:
        assert cache.put(("invariant", 1), torch.ones(4))
        assert retained_adaptive_invariant_bytes() == 0
    with sampling_invariant_scope(128, adaptive_adapters=True) as cache:
        assert cache.put(("invariant", 1), torch.ones(4))
        assert retained_adaptive_invariant_bytes() == 16
    assert retained_adaptive_invariant_bytes() == 0


def test_prefetch_hint_matches_consumer_without_computing_or_retaining():
    from backend.sampling.invariant_cache import cached_invariant_available
    module = torch.nn.Identity().eval()
    dep = torch.nn.Linear(4, 4).eval()
    x = torch.ones(1, 4)
    calls = []

    def compute():
        calls.append(True)
        return x.clone(), x.clone()

    def hint(geometry=("fp16",), options=None):
        return cached_invariant_available(
            module, "kv", x, {} if options is None else options,
            geometry=geometry, dependencies=(dep,))

    with torch.no_grad(), sampling_invariant_scope(128) as cache, invariant_revision(1):
        with invariant_condition("positive"):
            assert not hint()
            assert calls == [] and cache.bytes_used == 0
            result = cached_invariant(module, "kv", x, {}, compute,
                                      geometry=("fp16",), dependencies=(dep,))
            assert hint()
            assert not hint(("bf16",))
            assert not hint(options={"patches": {}})
            assert calls == [True] and cache.bytes_used == 32
            hook = dep.register_forward_hook(lambda *args: None)
            try:
                assert not hint()
                # Scheduling hints never evict entries or run a consumer.
                assert cache.bytes_used == 32 and calls == [True]
            finally:
                hook.remove()
            assert cached_invariant(module, "kv", x, {}, compute,
                                    geometry=("fp16",), dependencies=(dep,)) is result
            x.add_(1)
            assert not hint()
        with invariant_condition("negative"):
            assert not hint()
        with invariant_revision(2), invariant_condition("positive"):
            assert not hint()
            assert not cache.entries
    assert not hint()


def test_prefetch_hint_declines_when_consumer_admission_failed():
    from backend.sampling.invariant_cache import cached_invariant_available
    module = torch.nn.Identity().eval()
    x = torch.ones(1, 4)
    with torch.no_grad(), sampling_invariant_scope(8) as cache, invariant_revision(1), invariant_condition(1):
        cached_invariant(module, "kv", x, {}, lambda: x.clone())
        assert not cached_invariant_available(module, "kv", x, {})
        assert cache.bytes_used == 0
