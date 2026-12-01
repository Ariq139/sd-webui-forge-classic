from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from backend.performance_profile import configure_performance, detect_hardware, prefetch_budget_mib, should_stage_second

GIB = 1024 ** 3


def profile(experiment=None, **kwargs):
    args = NS(disable_auto_performance=False, experimental_performance=experiment, cuda_allocator="native")
    hardware = dict(backend="cuda", capability=(8, 6), vram_bytes=8 * GIB, ram_bytes=32 * GIB,
                    gpu_count=1, stream_supported=True, pin_supported=True, flash_supported=True,
                    cuda_kernels=True, triton_supported=True, graph_supported=True)
    for key, value in kwargs.items():
        if key in hardware:
            hardware[key] = value
        else:
            setattr(args, key, value)
    return args, configure_performance(args, **hardware)


@pytest.mark.parametrize("cap,vram,budget,flash", [((6, 1), 11, 128, False), ((7, 5), 8, 128, False),
    ((8, 0), 16, 512, True), ((8, 6), 8, 128, True), ((8, 9), 6, 64, True),
    ((9, 0), 24, 512, True), ((12, 0), 8, 128, True)])
def test_cuda_auto_features_do_not_require_specific_gpu(cap, vram, budget, flash):
    a, name = profile(capability=cap, vram_bytes=vram * GIB, flash_supported=flash)
    assert name == "auto-cuda"
    assert a.cuda_stream == 2 and a.pin_shared_memory and a.pin_quantized_weights
    assert a.weight_prefetch_mib == budget and a.reuse_prefetch_buffers and a.adaptive_prefetch
    assert a.native_krea_gqa == flash and a.direct_full_area_cfg and a.qwen_intermediate_only
    assert a.krea_hot_residency and not a.pack_int8_qkv and not a.native_shared_int8_rows
    assert a.pin_memory_limit_bytes == 32 * GIB * 45 // 100


@pytest.mark.parametrize("backend", ["rocm", "xpu", "mps"])
def test_other_gpu_backends_keep_compatible_shortcuts_only(backend):
    a, name = profile("compiled", backend=backend, capability=None, flash_supported=backend == "rocm")
    assert name == "compiled" and a.direct_full_area_cfg and a.qwen_intermediate_only
    assert not a.pin_shared_memory and not a.weight_prefetch_mib and not a.native_shared_int8_rows
    assert not a.pack_int8_qkv and not a.segmented_int8_linear and not a.native_int8_mlp_activation
    assert a.cuda_stream == (None if backend == "mps" else 2)
    assert a.native_krea_gqa == (backend == "rocm")


@pytest.mark.parametrize("override", [dict(gpu_count=2), dict(backend="cpu"), dict(backend="unknown"),
    dict(disable_auto_performance=True), dict(cpu=True), dict(deterministic=True), dict(parallel_cfg=0),
    dict(text_enc_device="cuda:1"), dict(vae_device="cuda:1")])
def test_distributed_optout_and_unsupported_execution_keep_baseline(override):
    a, name = profile(**override)
    assert name is None and not a.pin_shared_memory and a.cuda_stream is None
    assert not a.weight_prefetch_mib and not a.native_krea_gqa and not a.direct_full_area_cfg


@pytest.mark.parametrize("mode", ["gpu_only", "highvram", "novram"])
def test_explicit_memory_modes_keep_nontransfer_shortcuts(mode):
    a, name = profile("packed", **{mode: True})
    assert name == "packed" and a.direct_full_area_cfg and a.qwen_intermediate_only
    assert not a.pin_shared_memory and not a.weight_prefetch_mib and a.cuda_stream is None
    assert not a.pack_int8_qkv and not a.krea_hot_residency


@pytest.mark.parametrize("vram,budget", [(1,0), (2,16), (4,32), (5.9,64), (7.9,128), (11.9,256), (24,512)])
def test_memory_tier_ceiling(vram, budget):
    assert prefetch_budget_mib(int(vram * GIB)) == budget


def test_ram_pressure_and_missing_facilities_are_independent():
    a, _ = profile(ram_bytes=16 * GIB, vram_bytes=16 * GIB)
    assert a.weight_prefetch_mib == 64 and a.pin_memory_limit_bytes == 4 * GIB
    a, _ = profile(ram_bytes=8 * GIB)
    assert a.cuda_stream == 1 and not a.pin_shared_memory and a.direct_full_area_cfg
    a, _ = profile(ram_bytes=4 * GIB)
    assert a.cuda_stream is None and not a.pin_shared_memory and a.qwen_intermediate_only
    a, _ = profile(pin_supported=False, flash_supported=False)
    assert a.cuda_stream == 2 and not a.pin_shared_memory and not a.weight_prefetch_mib and not a.native_krea_gqa
    a, _ = profile(stream_supported=False)
    assert a.cuda_stream is None and not a.pin_shared_memory and not a.weight_prefetch_mib


@pytest.mark.parametrize("cap", [(6, 1), (7, 5), (8, 0), (8, 6), (8, 9), (12, 0)])
def test_experiments_use_individual_kernel_requirements(cap):
    a, name = profile("packed", capability=cap)
    assert name == "packed" and a.invariant_cache_mib and a.pin_shared_memory
    assert a.shared_activation_quantization == (cap >= (7, 5))
    assert a.native_shared_int8_rows == a.shared_qkv_output == a.pack_int8_qkv == (cap >= (8, 0))
    a, _ = profile("compiled", capability=cap)
    assert a.native_int8_mlp_activation == (cap >= (7, 5))
    assert a.segmented_int8_linear == a.fused_flux_rms_rope_assembly == (cap >= (8, 0))
    a, name = profile("graph", capability=cap)
    if cap >= (8, 0):
        assert name == "graph" and a.resident_denoiser_graph_mib and not a.weight_prefetch_mib
        assert not a.invariant_cache_mib and not a.native_krea_gqa
    else:
        assert name == "auto-cuda" and a.weight_prefetch_mib and not a.resident_denoiser_graph_mib


def test_unavailable_native_backend_and_fp32_keep_compatible_defaults():
    a, _ = profile("compiled", cuda_kernels=False, triton_supported=False)
    assert a.weight_prefetch_mib and not a.native_shared_int8_rows and not a.native_int8_mlp_activation
    assert not a.segmented_int8_linear and not a.fused_denoiser_pointwise
    a, _ = profile("packed", force_fp32=True)
    assert a.weight_prefetch_mib and not a.pack_int8_qkv and not a.native_krea_gqa
    a, name = profile("graph", graph_supported=False)
    assert name == "auto-cuda" and not a.resident_denoiser_graph_mib
    a, _ = profile("compiled", cuda_allocator="expandable")
    assert a.expandable_segments and not a.cuda_malloc


def test_detection_probes_independently_on_pascal_and_ada():
    api = NS(device_count=lambda: 1, get_device_capability=lambda device: (6, 1),
             Stream=Mock(), Event=Mock(), current_stream=Mock(), CUDAGraph=Mock(), graph=Mock(),
             cudart=lambda: NS(cudaHostRegister=Mock(), cudaHostUnregister=Mock()))
    torch = NS(cuda=api, version=NS(cuda="12.8", hip=None),
               backends=NS(cuda=NS(is_flash_attention_available=lambda: True)))
    ck = NS(list_backends=lambda: {"cuda": {"available": True, "disabled": False}})
    hw = detect_hardware(torch, ck, NS(type="cuda"), vram_bytes=11 * GIB, ram_bytes=32 * GIB)
    assert hw["backend"] == "cuda" and hw["capability"] == (6, 1)
    assert hw["pin_supported"] and hw["stream_supported"] and not hw["flash_supported"]
    api.get_device_capability = lambda device: (8, 9)
    api.cudart = Mock(side_effect=RuntimeError("unavailable"))
    hw = detect_hardware(torch, ck, NS(type="cuda"), vram_bytes=6 * GIB, ram_bytes=16 * GIB)
    assert hw["flash_supported"] and not hw["pin_supported"] and hw["stream_supported"]
    ck.list_backends = lambda: {}
    hw = detect_hardware(torch, ck, NS(type="cuda"), vram_bytes=6 * GIB, ram_bytes=16 * GIB)
    assert not hw["cuda_kernels"] and hw["stream_supported"]
    torch.version.hip = "6.4"
    hw = detect_hardware(torch, ck, NS(type="cuda"), vram_bytes=8 * GIB, ram_bytes=32 * GIB)
    assert hw["backend"] == "rocm" and hw["capability"] is None and not hw["cuda_kernels"]
    assert not hw["pin_supported"] and hw["stream_supported"]


def test_deeper_prefetch_requires_budget_and_an_actual_first_copy():
    assert should_stage_second(128, 64, True)
    assert not should_stage_second(128, 65, True)
    assert not should_stage_second(128, 1, False)
    assert not should_stage_second(0, 0, True)
