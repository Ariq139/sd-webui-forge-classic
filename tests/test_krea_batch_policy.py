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


def test_selective_batch_modes_preserve_placement_and_disable_unbounded_paths():
    flags = SimpleNamespace(remaining_experiments=True, shared_activation_quantization=True,
                            pack_int8_qkv=True, pack_int8_gate_up=True, shared_qkv_output=True,
                            adaptive_prefetch=True, reuse_prefetch_buffers=True, weight_prefetch_mib=128,
                            performance_devices={"cuda:0": {"streams":2}})
    from backend.krea_batch_policy import bounded_batch_active
    with batch_guard(True, mode="placement"):
        assert batch_guard_active()
        assert feature_value(flags, "pack_int8_qkv")
        assert not feature_value(flags, "weight_prefetch_mib", 0)
        assert not feature_value(flags, "shared_activation_quantization")
    with batch_guard(True, mode="bounded"):
        assert bounded_batch_active()
        assert feature_value(flags, "pack_int8_qkv")
        assert feature_value(flags, "shared_activation_quantization")
        assert feature_value(flags, "weight_prefetch_mib", 0) == 128
        for name in ("remaining_experiments", "adaptive_prefetch", "reuse_prefetch_buffers", "shared_qkv_output"):
            assert not feature_value(flags, name)
        assert device_stream_count(flags, "cuda:0") == 0
        with batch_guard(True):
            assert not feature_value(flags, "pack_int8_qkv")
        assert feature_value(flags, "pack_int8_qkv")
    with batch_guard(True):
        with batch_guard(True, mode="bounded"):
            assert not feature_value(flags, "pack_int8_qkv")
            assert not bounded_batch_active()
    assert not batch_guard_active()


def test_live_workspace_admission_scales_with_actual_geometry():
    from backend.krea_batch_policy import workspace_margin, workspace_allowance
    small = workspace_margin(2048, 6144, 16384, 2)
    large = workspace_margin(10240, 6144, 16384, 2)
    assert large > small >= 512 * MIB
    assert workspace_margin(0, 6144, 16384, 2) is None
    assert workspace_allowance(128*MIB, large + 64*MIB, large) == 64*MIB
    assert workspace_allowance(128*MIB, large - 1, large) == 0
    assert workspace_allowance(128*MIB, large + 256*MIB, large, 100*MIB) == 28*MIB
    assert workspace_allowance(128*MIB, large + 256*MIB, large, 129*MIB) == 0
    assert workspace_allowance(128*MIB, large, None) == 0


def test_batch_optional_oom_is_sticky_and_other_errors_are_not_hidden():
    import torch
    from backend import krea_batch_policy as policy
    session = SimpleNamespace(batch_acceleration_failed=False)
    state = policy.BatchWorkspace("cuda:0", 512*MIB, session)
    calls = []
    def fail():
        calls.append("attempt")
        raise torch.cuda.OutOfMemoryError("optional allocation")
    def cleanup():
        calls.append("cleanup")
    with batch_guard(True, mode="bounded"):
        token = policy._WORKSPACE.set(state)
        try:
            with pytest.raises(RuntimeError, match="illegal"):
                policy.try_batch_optional(lambda: (_ for _ in ()).throw(RuntimeError("illegal memory access")))
            assert state.ready
            assert policy.try_batch_optional(fail, cleanup=cleanup) is None
            assert calls == ["attempt", "cleanup"]
            assert not state.ready and session.batch_acceleration_failed
            assert policy.try_batch_optional(fail) is None
            assert calls == ["attempt", "cleanup"]
        finally:
            policy._WORKSPACE.reset(token)
    assert not policy.batch_workspace_ready()


def test_workspace_uses_live_device_headroom_and_request_failure_latch(monkeypatch):
    import torch
    import sys
    from backend import krea_batch_policy as policy
    session = SimpleNamespace(batch_acceleration_failed=False)
    # Only the sampler-session accessor is replaced; exercise the actual
    # workspace and suppression implementations without a CUDA device.
    monkeypatch.setitem(sys.modules, "backend.prefetch_runtime",
                        SimpleNamespace(current_prefetch_session=lambda: session))
    device = torch.device("cuda:0")
    margin = policy.workspace_margin(2048, 6144, 16384, 2)
    free = [margin + 48*MIB]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (free[0], 8192*MIB))
    with batch_guard(True, mode="bounded"):
        assert policy.batch_optional_allowance(device, 128*MIB) == 0
        with policy.batch_workspace(device, 2048, 6144, 16384, 2):
            assert policy.batch_optional_allowance(device, 128*MIB) == 48*MIB
            assert policy.batch_optional_allowance(torch.device("cuda:1"), 128*MIB) == 0
            assert policy.batch_optional_allowance(device, 128*MIB, 100*MIB) == 28*MIB
            free[0] = margin - 1
            assert policy.batch_optional_allowance(device, 128*MIB) == 0
            policy.decline_batch_acceleration()
        free[0] = margin + 256*MIB
        with policy.batch_workspace(device, 2048, 6144, 16384, 2):
            assert policy.batch_optional_allowance(device, 128*MIB) == 0
        session.batch_acceleration_failed = False
        with policy.batch_workspace(device, 2048, 6144, 16384, 2):
            assert policy.batch_optional_allowance(device, 128*MIB) == 128*MIB
    assert not policy.batch_workspace_ready()
