from types import SimpleNamespace

import pytest
from backend.krea_batch_policy import (MIB, constrained_batch, extra_activation_bytes,
    activation_reserve, batch_guard, batch_guard_active, conditioning_reserve)
from backend.performance_profile import feature_value, device_stream_count

def test_admission():
    assert constrained_batch(2, 8192*MIB, enabled=True)
    assert constrained_batch(4, 6144*MIB, enabled=True)
    assert not constrained_batch(1, 8192*MIB, enabled=True)
    assert not constrained_batch(2, 12288*MIB, enabled=True)
    assert not constrained_batch(2, 8192*MIB, enabled=False)
    assert not constrained_batch(2, 8192*MIB, enabled=True, explicit_mode=True)

def test_activation_reserve_scales_with_batch_and_resolution():
    def estimate(batch, side):
        return extra_activation_bytes((batch, 16, 1, side, side), 2, 6144, 16384, 2)
    assert estimate(1,128) == 0
    assert estimate(2,128) > 500*MIB
    assert estimate(4,128) == 3*estimate(2,128)
    assert estimate(2,64) < estimate(2,128)
    assert activation_reserve(20*MIB, 800*MIB, estimate(2,128)) == 800*MIB + estimate(2,128)
    assert activation_reserve(20*MIB, 800*MIB, 0) == 20*MIB

def test_scoped_policy_restores_flags_on_failure():
    flags = SimpleNamespace(remaining_experiments=True, memory_safeguards=True,
                            shared_activation_quantization=True, weight_prefetch_mib=64,
                            performance_devices={"cuda:0": {"streams":2}})
    with pytest.raises(RuntimeError):
        with batch_guard(True):
            assert batch_guard_active()
            assert not feature_value(flags, "remaining_experiments")
            assert not feature_value(flags, "shared_activation_quantization")
            assert feature_value(flags, "weight_prefetch_mib", 0) == 0
            assert feature_value(flags, "memory_safeguards")
            assert device_stream_count(flags, "cuda:0") == 0
            with batch_guard(False):
                assert batch_guard_active()
            raise RuntimeError("test")
    assert not batch_guard_active()
    assert feature_value(flags, "remaining_experiments")
    assert device_stream_count(flags, "cuda:0") == 2

def test_conditioning_reserve_keeps_conservative_fallback_for_long_or_large_batches():
    assert conditioning_reserve(["test"], 800*MIB) == 1536*MIB
    assert conditioning_reserve(["a","b"], 800*MIB) == 1792*MIB
    assert conditioning_reserve(["a"], 2000*MIB) == 2000*MIB
    assert conditioning_reserve(["a"*4097], 800*MIB) is None
    assert conditioning_reserve(["a"]*5, 800*MIB) is None


def test_native_first_only_falls_back_on_typed_allocation_failure():
    from backend.krea_batch_policy import native_first
    class AllocationError(RuntimeError):
        pass
    calls = []
    def failed():
        calls.append("native")
        raise AllocationError("allocation")
    def fallback():
        calls.append("bounded")
        return 42
    oom = lambda error: isinstance(error, AllocationError)
    cleanup = lambda: calls.append("cleanup")
    assert native_first(lambda: 17, fallback, oom, cleanup) == 17
    assert calls == []
    assert native_first(failed, fallback, oom, cleanup) == 42
    assert calls == ["native", "cleanup", "bounded"]
    calls.clear()
    with pytest.raises(RuntimeError, match="illegal"):
        native_first(lambda: (_ for _ in ()).throw(RuntimeError("illegal memory access")),
                     fallback, oom, cleanup)
    assert calls == []
