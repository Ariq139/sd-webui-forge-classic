from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from backend.performance_profile import (configure_performance, detect_hardware, device_feature_enabled,
    device_stream_count, feature_value, prefetch_budget_mib, should_stage_second, suppress_features)

GIB = 1024 ** 3


def profile(experiment=False, **kwargs):
    args = NS(disable_auto_performance=False, experimental_performance=experiment, cuda_allocator="native")
    hardware = dict(backend="cuda", capability=(8, 6), vram_bytes=8 * GIB, ram_bytes=32 * GIB,
                    gpu_count=1, stream_supported=True, pin_supported=True, flash_supported=True,
                    device_key="cuda:0", additional_devices=None,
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
    assert a.krea_hot_residency
    assert a.pack_int8_qkv == a.native_shared_int8_rows == (cap >= (8, 0))
    assert not a.fused_denoiser_pointwise and not a.resident_denoiser_graph_mib
    assert not a.krea_comfy_memory and not a.krea_resident_transfers
    assert a.pin_memory_limit_bytes == 32 * GIB * 45 // 100


@pytest.mark.parametrize("backend", ["rocm", "xpu", "mps"])
def test_other_gpu_backends_keep_compatible_shortcuts_only(backend):
    a, name = profile(True, backend=backend, capability=None, flash_supported=backend == "rocm")
    assert name == "experimental" and a.direct_full_area_cfg and a.qwen_intermediate_only
    assert not a.pin_shared_memory and not a.weight_prefetch_mib and not a.native_shared_int8_rows
    assert not a.pack_int8_qkv and not a.segmented_int8_linear and not a.native_int8_mlp_activation
    assert a.cuda_stream == (None if backend == "mps" else 2)
    assert a.native_krea_gqa == (backend == "rocm")


@pytest.mark.parametrize("override", [dict(gpu_count=0), dict(backend="cpu"), dict(backend="unknown"),
    dict(disable_auto_performance=True), dict(cpu=True), dict(deterministic=True)])
def test_distributed_optout_and_unsupported_execution_keep_baseline(override):
    a, name = profile(**override)
    assert name is None and not a.pin_shared_memory and a.cuda_stream is None
    assert not a.weight_prefetch_mib and not a.native_krea_gqa and not a.direct_full_area_cfg


@pytest.mark.parametrize("mode", ["gpu_only", "highvram", "novram"])
def test_explicit_memory_modes_keep_nontransfer_shortcuts(mode):
    a, name = profile(True, **{mode: True})
    assert name == "experimental" and a.direct_full_area_cfg and a.qwen_intermediate_only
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
    a, name = profile(True, capability=cap)
    assert name == "experimental" and a.invariant_cache_mib and a.pin_shared_memory
    assert a.shared_activation_quantization == (cap >= (7, 5))
    assert a.native_shared_int8_rows == a.shared_qkv_output == a.pack_int8_qkv == (cap >= (8, 0))
    a, _ = profile(True, capability=cap)
    assert a.native_int8_mlp_activation == (cap >= (7, 5))
    assert a.segmented_int8_linear == a.fused_flux_rms_rope_assembly == (cap >= (8, 0))
    assert a.resident_denoiser_graph_mib == (512 if cap >= (8, 0) else 0)
    assert a.weight_prefetch_mib and a.invariant_cache_mib
    assert a.flux_fused_qk_rope


def test_unavailable_native_backend_and_fp32_keep_compatible_defaults():
    a, _ = profile(True, cuda_kernels=False, triton_supported=False)
    assert a.weight_prefetch_mib and not a.native_shared_int8_rows and not a.native_int8_mlp_activation
    assert not a.segmented_int8_linear and not a.fused_denoiser_pointwise
    a, _ = profile(True, force_fp32=True)
    assert a.weight_prefetch_mib and not a.pack_int8_qkv and not a.native_krea_gqa
    a, name = profile(True, graph_supported=False)
    assert name == "experimental" and not a.resident_denoiser_graph_mib and a.pack_int8_qkv
    a, _ = profile(True, cuda_allocator="expandable")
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



def test_multiple_visible_devices_do_not_disable_primary_optimizations():
    a, name = profile(gpu_count=2)
    assert name == "auto-cuda" and a.pin_quantized_weights and a.weight_prefetch_mib
    assert device_stream_count(a, "cuda:0") == 2
    assert device_stream_count(a, "cuda:1") == 0


@pytest.mark.parametrize("key", ["multi_gpu_anima", "parallel_cfg", "parallel_batch", "text_enc_device", "vae_device"])
def test_mixed_devices_keep_only_local_paths(key):
    secondary = dict(backend="cuda", capability=(6, 1), vram_bytes=4 * GIB, ram_bytes=32 * GIB,
                     gpu_count=2, stream_supported=True, flash_supported=False)
    a, name = profile(True, gpu_count=2, additional_devices={"cuda:1": secondary}, **{key: 1})
    assert name == "experimental-distributed"
    assert device_stream_count(a, "cuda:0") == 2 and device_stream_count(a, "cuda:1") == 1
    assert device_feature_enabled(a, "native_krea_gqa", "cuda:0")
    assert not device_feature_enabled(a, "native_krea_gqa", "cuda:1")
    assert device_feature_enabled(a, "qwen_intermediate_only", "cuda:1")
    assert not device_feature_enabled(a, "native_krea_gqa", "cuda:2")
    assert not a.pin_shared_memory and not a.weight_prefetch_mib and not a.invariant_cache_mib
    assert not a.pack_int8_qkv and not a.resident_denoiser_graph_mib and not a.direct_full_area_cfg


def test_graph_suppression_is_nested_exception_safe_and_thread_local():
    from concurrent.futures import ThreadPoolExecutor
    a, _ = profile(True)
    assert feature_value(a, "native_krea_gqa") and a.weight_prefetch_mib
    with ThreadPoolExecutor(max_workers=1) as executor:
        with suppress_features(("native_krea_gqa", "weight_prefetch_mib")):
            assert not device_feature_enabled(a, "native_krea_gqa", "cuda:0")
            assert feature_value(a, "weight_prefetch_mib", 0) == 0
            assert executor.submit(feature_value, a, "native_krea_gqa").result()
            with pytest.raises(ValueError):
                with suppress_features(("fused_flux_residual",)):
                    assert not feature_value(a, "fused_flux_residual")
                    raise ValueError("test cleanup")
            assert feature_value(a, "fused_flux_residual")
            assert not feature_value(a, "native_krea_gqa")
    assert device_feature_enabled(a, "native_krea_gqa", "cuda:0") and feature_value(a, "weight_prefetch_mib")


def test_memory_safeguards_are_not_experimental():
    a, _ = profile(capability=(8, 9), vram_bytes=6 * GIB, ram_bytes=16 * GIB)
    assert a.memory_safeguards and not a.remaining_experiments
    for overrides in (dict(disable_auto_performance=True), dict(deterministic=True),
                      dict(force_fp32=True), dict(parallel_cfg=1)):
        a, _ = profile(**overrides)
        assert not a.memory_safeguards

def test_established_ampere_defaults_and_new_experimental_partition():
    default, _ = profile()
    experimental, _ = profile(True)
    for field in ("activation_space_lora", "krea_reference_cache", "qwen_batched_prompts",
                  "assembled_condition_cache", "conditioning_reconstruction_cache",
                  "target_only_output_head", "vae_direct_pixels", "static_sigma_control",
                  "shared_activation_quantization", "native_shared_int8_rows", "shared_qkv_output",
                  "pack_int8_gate_up", "pack_int8_qkv", "native_int8_mlp_activation",
                  "anima_shared_modulation", "krea_edit_prefetch"):
        assert getattr(default, field) and getattr(experimental, field), field
    assert default.invariant_cache_mib == experimental.invariant_cache_mib == 32
    for field in ("remaining_experiments", "fused_denoiser_pointwise", "segmented_int8_linear",
                  "krea_text_weight_only_triton", "krea_txt2img_partial_graph", "krea_streamed_int8",
                  "krea_fit_packing", "krea_fit_text_fusion", "krea_resident_transfers",
                  "vae_phase_residency", "krea_comfy_memory", "resident_denoiser_graph_mib"):
        assert not getattr(default, field) and getattr(experimental, field), field
    assert not default.krea_text_int8_activations and not experimental.krea_text_int8_activations


@pytest.mark.parametrize("override", [dict(force_fp32=True), dict(disable_auto_performance=True),
                                     dict(deterministic=True), dict(parallel_batch=1),
                                     dict(capability=(7, 5)), dict(backend="rocm", capability=None)])
def test_automatic_promotion_preserves_precision_and_device_scope(override):
    a, _ = profile(**override)
    assert not a.shared_activation_quantization and not a.pack_int8_qkv
    assert not a.anima_shared_modulation and not a.krea_comfy_memory


def test_default_native_paths_do_not_require_triton_or_graphs():
    a, _ = profile(triton_supported=False, graph_supported=False)
    assert a.native_shared_int8_rows and a.pack_int8_gate_up
    assert not a.fused_denoiser_pointwise and not a.resident_denoiser_graph_mib
    a, _ = profile(cuda_kernels=False)
    assert not a.native_shared_int8_rows and not a.pack_int8_gate_up and not a.native_int8_mlp_activation
    assert a.anima_shared_modulation
