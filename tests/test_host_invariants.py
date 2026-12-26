"""Regression contracts for exact, bounded, request-local host KV storage."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from backend.sampling.host_invariants import (
    HostEntry, HostInvariantTier, MIB, payload, restore_allowed,
)
from backend.sampling.invariant_cache import InvariantCache, invariant_revision, sampling_invariant_scope


def key(kind, revision="revision"):
    return (revision, "condition", "module", kind, "device", "dtype", (), (), 0, ())


@pytest.mark.parametrize("kind", ["anima_cross_kv", "wan_text_kv", "unet_cross_kv"])
def test_exact_kv_payload_and_no_aliases(kind):
    a, b = torch.zeros(4, 8), torch.ones(4, 8)
    assert payload(key(kind), (a, b), a.device) == ((), (a, b), False)
    assert payload(key(kind), (a, a), a.device) is None
    assert payload(key(kind), (a[:2], b), a.device) is None
    assert payload(key("changing_image_kv"), (a, b), a.device) is None


def test_prefix_metadata_and_single_text_projection():
    a, b, c = torch.zeros(4), torch.ones(4), torch.full((4,), 2.)
    meta = ("stamp", ("owners",))
    assert payload(key("qwen21_prefix_block"), (*meta, a, b, c), a.device) == (meta, (a,b,c), False)
    assert HostEntry(meta, (a,b,c), a.device).rebuild((a,b,c)) == (*meta,a,b,c)
    for kind in ("flux_text_projection", "lumina_context_refiner", "moss_text_features",
                 "chroma_text_projection", "qwen_text_projection", "krea_text_features"):
        assert payload(key(kind), a, a.device) == ((), (a,), True)
        assert HostEntry((), (a,), a.device, True).rebuild((a,)) is a


def test_admission_includes_pending_and_activation_margin():
    assert restore_allowed(8*MIB, 520*MIB, 32*MIB, 24*MIB, 0)
    assert not restore_allowed(8*MIB, 519*MIB, 32*MIB, 24*MIB, 0)
    assert not restore_allowed(8*MIB, 1024*MIB, 32*MIB, 25*MIB, 0)
    assert not restore_allowed(17*MIB, 1024*MIB, 64*MIB, 0, 0)
    assert not restore_allowed(8*MIB, 600*MIB, 64*MIB, 0, 600*MIB)


def test_pending_source_is_retired_before_revision_clear():
    waits = []
    with sampling_invariant_scope(4096) as cache, invariant_revision("r1"):
        tier = cache.host_tier = HostInvariantTier(4096)
        a = torch.zeros(4)
        k = key("anima_cross_kv", "r1")
        entry = HostEntry((), (a,), a.device)
        tier.entries[k] = entry
        tier.bytes = entry.bytes

        def wait():
            assert tier.entries[k] is entry and tier.pending[1] is entry
            waits.append(True)

        tier.pending = (k, entry, (a,), SimpleNamespace(synchronize=wait))
        assert tier.staged_bytes == entry.bytes
        with invariant_revision("r2"):
            assert waits == [True]
            assert not tier.entries and tier.pending is None and tier.bytes == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_exact_host_roundtrip_and_bounded_reclaim():
    import backend.sampling.host_invariants as host
    from backend import memory_management as mm
    device = torch.device("cuda", torch.cuda.current_device())
    a, b = torch.randn(16, 8, device=device, dtype=torch.float16), torch.randn(16, 8, device=device, dtype=torch.float16)
    cache = InvariantCache(16*MIB)
    cache.revision = "revision"
    k = key("anima_cross_kv")
    value = (a, b)
    size = host.tensor_bytes(value)
    # Construct the ordinary admitted entry without changing global flags.
    cache.entries[k] = value
    cache.bytes_used = size
    with (patch.object(host, "enabled", return_value=True),
          patch.object(host, "host_room", return_value=(True, 8*1024*MIB, 1024*MIB)),
          patch.object(mm, "host_pressure_level", return_value=0),
          patch.object(mm, "PINNING_ENABLED", False)):
        assert cache.reclaim_invariants(size, device) == size
        assert cache.bytes_used == 0 and cache.host_tier.bytes == size
        with patch.object(host.HostInvariantTier, "_admitted", return_value=True):
            restored = cache.get_tiered(k, device)
        for expected, actual in zip(value, restored):
            torch.testing.assert_close(expected, actual, atol=0, rtol=0)
        assert cache.invariant_limit == 0
        cache.clear()
        assert cache.host_tier.bytes == 0
