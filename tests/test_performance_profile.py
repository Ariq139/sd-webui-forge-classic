from types import SimpleNamespace

import pytest

from backend.performance_profile import configure_performance, should_stage_second

GIB = 1024 ** 3


def profile(experiment=None, **kwargs):
    args = SimpleNamespace(disable_auto_performance=False, experimental_performance=experiment,
                           cuda_allocator="native")
    hardware = dict(capability=(8, 6), vram_bytes=8 * GIB, ram_bytes=32 * GIB,
                    gpu_count=1, nvidia=True)
    for key, value in kwargs.items():
        if key in hardware:
            hardware[key] = value
        else:
            setattr(args, key, value)
    return args, configure_performance(args, **hardware)


def test_auto_profile_enables_bounded_transfers_not_experimental_kernels():
    a, name = profile()
    assert name == "auto-sm86"
    assert a.cuda_stream == 2 and a.pin_shared_memory and a.pin_quantized_weights
    assert a.weight_prefetch_mib == 128 and a.reuse_prefetch_buffers and a.adaptive_prefetch
    assert a.native_krea_gqa and a.direct_full_area_cfg and a.qwen_intermediate_only
    assert not a.pack_int8_qkv and not a.native_shared_int8_rows and not a.cuda_malloc


@pytest.mark.parametrize("override", [dict(capability=(8, 9)), dict(gpu_count=2),
    dict(nvidia=False), dict(ram_bytes=16 * GIB), dict(vram_bytes=24 * GIB),
    dict(disable_auto_performance=True), dict(cpu=True), dict(highvram=True),
    dict(novram=True), dict(deterministic=True), dict(parallel_cfg=0)])
def test_auto_profile_declines_unsupported_or_explicit_modes(override):
    a, name = profile(**override)
    assert name is None and not a.pin_shared_memory and a.cuda_stream is None
    assert not a.weight_prefetch_mib and not a.native_krea_gqa


def test_experiments_are_coherent_and_allocator_is_independent():
    a, _ = profile("balanced")
    assert a.native_shared_int8_rows and a.shared_activation_quantization
    assert a.krea_reference_cache and a.invariant_cache_mib and a.krea_edit_prefetch
    a, _ = profile("packed")
    assert a.pack_int8_qkv and a.pack_int8_gate_up and a.pin_quantized_weights
    a, _ = profile("graph")
    assert a.resident_denoiser_graph_mib and a.direct_full_area_cfg
    assert not a.weight_prefetch_mib and not a.invariant_cache_mib and not a.native_krea_gqa
    a, _ = profile("compiled", cuda_allocator="expandable")
    assert a.fused_denoiser_pointwise and a.expandable_segments and not a.cuda_malloc
    a, _ = profile("balanced", ram_bytes=16 * GIB)
    assert not a.pin_shared_memory and not a.weight_prefetch_mib


def test_deeper_prefetch_requires_budget_and_an_actual_first_copy():
    assert should_stage_second(128, 64, True)
    assert not should_stage_second(128, 65, True)
    assert not should_stage_second(128, 1, False)
    assert not should_stage_second(0, 0, True)
