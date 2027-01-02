"""Backend package bootstrap: installs same-object legacy import aliases.

Canonical implementations live in subsystem packages (``backend.memory.*``,
``backend.ops.*``, ...). Legacy ``backend.<flat_module>`` imports resolve to
the canonical module object itself (never a copy), so mutable registries,
caches and monkey-patched attributes stay shared. This module must stay
lightweight and torch-free: it is imported before PyTorch during startup.
"""
import importlib
import importlib.abc
import importlib.util
import sys
import threading

ALIASES = {
    "backend.activation_quantization": "backend.quantization.layouts.activation_quantization",
    "backend.activation_workspace": "backend.execution.workspace.activation_workspace",
    "backend.adapter_key_maps": "backend.adapters.lora.adapter_key_maps",
    "backend.adapter_tile_geometry": "backend.adapters.lora.adapter_tile_geometry",
    "backend.adaptive_oom_budget": "backend.memory.recovery.adaptive_oom_budget",
    "backend.aimdo_allocator": "backend.memory.aimdo.allocator",
    "backend.aimdo_policy": "backend.memory.aimdo.policy",
    "backend.aimdo_residency": "backend.memory.aimdo.residency",
    "backend.aimdo_runtime": "backend.memory.aimdo.runtime",
    "backend.aimdo_safety": "backend.memory.aimdo.safety",
    "backend.allocation_fallback": "backend.memory.recovery.memory_errors",
    "backend.anima_schedule": "backend.model_specific.anima.anima_schedule",
    "backend.attention_calibration": "backend.kernels.attention.attention_calibration",
    "backend.attention_policy": "backend.kernels.attention.native_gqa",
    "backend.batch_admission": "backend.execution.workspace.batch_admission",
    "backend.batch_runtime": "backend.execution.workspace.batch_runtime",
    "backend.block_scale_layout": "backend.quantization.layouts.block_scale_layout",
    "backend.bounded_complex_adapter": "backend.adapters.fusion.bounded_complex_adapter",
    "backend.bounded_execution": "backend.ops.bounded_execution",
    "backend.bounded_lora": "backend.adapters.lora.bounded_lora",
    "backend.bounded_mixed_linear": "backend.ops.bounded_mixed_linear",
    "backend.bounded_native_mlp": "backend.ops.bounded_native_mlp",
    "backend.checkpoint_destination": "backend.loading.storage.checkpoint_destination",
    "backend.checkpoint_detection": "backend.loading.storage.checkpoint_detection",
    "backend.checkpoint_gds": "backend.loading.storage.checkpoint_gds",
    "backend.checkpoint_read_order": "backend.loading.storage.checkpoint_read_order",
    "backend.checkpoint_storage": "backend.loading.storage.checkpoint_storage",
    "backend.chunked_int8_projection": "backend.quantization.packing.chunked_int8_projection",
    "backend.ck_attention_policy": "backend.kernels.attention.native_gqa",
    "backend.ck_rope_policy": "backend.kernels.attention.native_gqa",
    "backend.cold_placement": "backend.memory.placement.placement_preparation",
    "backend.complex_adapter_bypass": "backend.adapters.fusion.complex_adapter_bypass",
    "backend.component_runtime": "backend.performance.performance_profile",
    "backend.compute_capacity": "backend.execution.workspace.compute_capacity",
    "backend.conditioning_accumulator": "backend.execution.stages.conditioning_accumulator",
    "backend.consuming_loader": "backend.loading.checkpoint.consuming_loader",
    "backend.cross_model_invariants": "backend.execution.stages.cross_model_invariants",
    "backend.cuda_oom_recovery": "backend.memory.recovery.cuda_oom_recovery",
    "backend.deferred_pins": "backend.memory.transfer.deferred_pins",
    "backend.device_capability": "backend.kernels.device_capability",
    "backend.embedding_rows": "backend.quantization.layouts.embedding_rows",
    "backend.execution.workspace.workspace_admission": "backend.execution.workspace.compute_capacity",
    "backend.extended_stage_graphs": "backend.execution.stages.extended_stage_graphs",
    "backend.file_backed_projection": "backend.memory.transfer.file_backed_projection",
    "backend.file_backed_weights": "backend.memory.transfer.file_backed_weights",
    "backend.file_identity": "backend.loading.storage.file_identity",
    "backend.fit_plan_cache": "backend.memory.placement.fit_plan_cache",
    "backend.flux_attention_assembly": "backend.model_specific.flux.flux_attention_assembly",
    "backend.flux_attention_assembly_kernel": "backend.model_specific.flux.flux_attention_assembly_kernel",
    "backend.flux_rope_assembly": "backend.model_specific.flux.flux_rope_assembly",
    "backend.flux_rope_assembly_kernel": "backend.model_specific.flux.flux_rope_assembly_kernel",
    "backend.fused_pointwise": "backend.kernels.fusion.fused_pointwise",
    "backend.gate_up_packing": "backend.quantization.packing.gate_up_packing",
    "backend.gds_admission": "backend.loading.storage.gds_admission",
    "backend.gguf_dispatch_calibration": "backend.loading.gguf.gguf_dispatch_calibration",
    "backend.gguf_remap_tiles": "backend.loading.gguf.gguf_remap_tiles",
    "backend.gguf_stage_storage": "backend.loading.gguf.gguf_stage_storage",
    "backend.gguf_tile_transfer": "backend.loading.gguf.gguf_tile_transfer",
    "backend.graph_span_policy": "backend.execution.graphs.graph_span_policy",
    "backend.grouped_projection_packing": "backend.quantization.packing.grouped_projection_packing",
    "backend.hidden_state_assembly": "backend.execution.workspace.hidden_state_assembly",
    "backend.host_tile_ring": "backend.memory.transfer.host_tile_ring",
    "backend.image_postprocessing": "backend.vae.image_postprocessing",
    "backend.kernels.attention.ck_attention_policy": "backend.kernels.attention.native_gqa",
    "backend.kernels.attention.ck_rope_policy": "backend.kernels.attention.native_gqa",
    "backend.kitchen_adapter_fusion": "backend.adapters.fusion.kitchen_adapter_fusion",
    "backend.kitchen_compat": "backend.quantization.layouts.kitchen_compat",
    "backend.krea_batch_policy": "backend.model_specific.krea.krea_batch_policy",
    "backend.krea_norm_cache": "backend.model_specific.krea.krea_norm_cache",
    "backend.krea_reference_preparation": "backend.model_specific.krea.krea_reference_preparation",
    "backend.krea_streamed_int8": "backend.model_specific.krea.krea_streamed_int8",
    "backend.krea_transfer_policy": "backend.model_specific.krea.krea_transfer_policy",
    "backend.krea_txt2img": "backend.model_specific.krea.krea_txt2img",
    "backend.krea_txt2img_cache": "backend.model_specific.krea.krea_txt2img_cache",
    "backend.krea_weight_only_kernel": "backend.model_specific.krea.krea_weight_only_kernel",
    "backend.krea_weight_validation": "backend.model_specific.krea.krea_weight_validation",
    "backend.memory_errors": "backend.memory.recovery.memory_errors",
    "backend.memory_pressure": "backend.memory.pressure.memory_pressure",
    "backend.memory.placement.cold_placement": "backend.memory.placement.placement_preparation",
    "backend.memory.placement.placement_recovery": "backend.memory.placement.placement_preparation",
    "backend.memory.recovery.allocation_fallback": "backend.memory.recovery.memory_errors",
    "backend.memory.transfer.projection_pinning": "backend.memory.transfer.pin_ranges",
    "backend.memory.transfer.transfer_content_identity": "backend.memory.transfer.storage_identity",
    "backend.metadata_checkpoint": "backend.loading.checkpoint.metadata_checkpoint",
    "backend.native_prompt_batch": "backend.text_processing.native_prompt_batch",
    "backend.model_fit": "backend.memory.placement.model_fit",
    "backend.moss_reference_tier": "backend.model_specific.moss.moss_reference_tier",
    "backend.native_allocation_plan": "backend.execution.graphs.native_allocation_plan",
    "backend.native_gqa": "backend.kernels.attention.native_gqa",
    "backend.native_int8_rows": "backend.quantization.packing.native_int8_rows",
    "backend.native_pressure": "backend.memory.pressure.native_pressure",
    "backend.native_resident_storage": "backend.memory.residency.native_resident_storage",
    "backend.native_source_preparation": "backend.memory.residency.native_source_preparation",
    "backend.native_stage_graph": "backend.execution.stages.native_stage_graph",
    "backend.operations_lora": "backend.ops.lora",
    "backend.optional_memory_policy": "backend.memory.pressure.optional_memory_policy",
    "backend.ordinary_transfer": "backend.memory.transfer.ordinary_transfer",
    "backend.packed_linear_kernels": "backend.quantization.packing.packed_linear_kernels",
    "backend.packed_projection_reuse": "backend.quantization.packing.packed_projection_reuse",
    "backend.packed_row_policy": "backend.quantization.packing.packed_row_policy",
    "backend.packed_weight_identity": "backend.quantization.packing.packed_weight_identity",
    "backend.packed_weight_merge": "backend.quantization.packing.packed_weight_merge",
    "backend.performance_profile": "backend.performance.performance_profile",
    "backend.performance.component_runtime": "backend.performance.performance_profile",
    "backend.physical_vram": "backend.memory.pressure.physical_vram",
    "backend.pin_ranges": "backend.memory.transfer.pin_ranges",
    "backend.pipeline_transition": "backend.memory.placement.pipeline_transition",
    "backend.placement_preparation": "backend.memory.placement.placement_preparation",
    "backend.placement_recovery": "backend.memory.placement.placement_preparation",
    "backend.placement_scope": "backend.memory.placement.placement_scope",
    "backend.prefetch_lookahead_policy": "backend.memory.transfer.prefetch_lookahead_policy",
    "backend.prefetch_runtime": "backend.memory.transfer.prefetch_runtime",
    "backend.preparation_timing": "backend.performance.preparation_timing",
    "backend.projection_packing": "backend.quantization.packing.projection_packing",
    "backend.projection_pinning": "backend.memory.transfer.pin_ranges",
    "backend.quantized_storage": "backend.quantization.layouts.quantized_storage",
    "backend.qwen21_prefix_cache": "backend.model_specific.qwen.qwen21_prefix_cache",
    "backend.remaining_performance": "backend.performance.remaining_performance",
    "backend.residency_policy": "backend.memory.residency.residency_policy",
    "backend.resident_denoiser_graph": "backend.memory.residency.resident_denoiser_graph",
    "backend.resident_placement": "backend.memory.placement.resident_placement",
    "backend.resident_shadows": "backend.memory.residency.resident_shadows",
    "backend.rope_packing_cache": "backend.kernels.attention.rope_packing_cache",
    "backend.runtime_residency": "backend.memory.residency.runtime_residency",
    "backend.segmented_int8": "backend.quantization.packing.segmented_int8",
    "backend.segmented_int8_kernel": "backend.quantization.packing.segmented_int8_kernel",
    "backend.single_gpu_fastpaths": "backend.performance.single_gpu_fastpaths",
    "backend.sm86_int8_policy": "backend.quantization.packing.sm86_int8_policy",
    "backend.small_m_layout": "backend.quantization.packing.small_m_layout",
    "backend.stage_architectures": "backend.execution.stages.stage_architectures",
    "backend.stage_runtime": "backend.execution.stages.stage_runtime",
    "backend.staged_weight_graph": "backend.execution.graphs.staged_weight_graph",
    "backend.staging_buffer_pool": "backend.memory.transfer.staging_buffer_pool",
    "backend.storage_identity": "backend.memory.transfer.storage_identity",
    "backend.streamed_prefix": "backend.memory.transfer.streamed_prefix",
    "backend.tiled_weight_merge": "backend.adapters.merging.tiled_weight_merge",
    "backend.tokenwise_workspace": "backend.execution.workspace.tokenwise_workspace",
    "backend.transfer_arena": "backend.memory.transfer.transfer_arena",
    "backend.transfer_content_identity": "backend.memory.transfer.storage_identity",
    "backend.transfer_ownership": "backend.memory.transfer.transfer_ownership",
    "backend.vae_batch_retry": "backend.vae.vae_batch_retry",
    "backend.vae_chunk_recovery": "backend.vae.vae_chunk_recovery",
    "backend.vae_fused_strips": "backend.vae.transfer.vae_fused_strips",
    "backend.vae_output_transfer": "backend.vae.transfer.vae_output_transfer",
    "backend.vae_phase_placement": "backend.vae.placement.vae_phase_placement",
    "backend.vae_phase_policy": "backend.vae.vae_phase_policy",
    "backend.vae_stage_prefetch": "backend.vae.transfer.vae_stage_prefetch",
    "backend.vae_stripes": "backend.vae.transfer.vae_stripes",
    "backend.vae_tile_policy": "backend.vae.tiling.vae_tile_policy",
    "backend.vae_tile_transfer": "backend.vae.tiling.vae_tile_transfer",
    "backend.video_budget": "backend.memory.pressure.video_budget",
    "backend.wan_decode_transfer": "backend.model_specific.wan.wan_decode_transfer",
    "backend.wan_decoder_placement": "backend.model_specific.wan.wan_decoder_placement",
    "backend.weight_prefetch": "backend.memory.transfer.weight_prefetch",
    "backend.workspace_admission": "backend.execution.workspace.compute_capacity",
}

# Keep the old import path as the same module object for extension compatibility.
ALIASES["backend.multi_gpu.krea_stage_pipeline"] = "backend.multi_gpu.stage_pipeline"


class _AliasLoader(importlib.abc.Loader):
    __slots__ = ("canonical", "_module")

    def __init__(self, canonical):
        self.canonical = canonical
        self._module = None

    def create_module(self, spec):
        # Reentrant import of a partially initialized canonical module must
        # fail like a normal circular import instead of registering the
        # legacy name against a module that may never finish executing.
        _bootstrap = getattr(importlib, "_bootstrap", None)
        get_lock = getattr(_bootstrap, "_get_module_lock", None) if _bootstrap else None
        if get_lock is not None:
            lock = get_lock(self.canonical)
            if getattr(lock, "owner", None) == threading.get_ident():
                raise ImportError(
                    f"cannot import name from partially initialized module "
                    f"{self.canonical!r} (most likely due to a circular import)"
                )
        # Resolve the real module before registering the legacy name, as
        # before. Return None so importlib creates a temporary alias module:
        # its initialization must not overwrite the real module's __spec__.
        self._module = importlib.import_module(self.canonical)
        return None

    def exec_module(self, module):
        # importlib returns the final sys.modules entry, not necessarily
        # this temporary module. Keep the canonical metadata and identity.
        sys.modules[module.__spec__.name] = self._module


class _AliasFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._local = threading.local()

    def find_spec(self, fullname, path=None, target=None):
        canonical = ALIASES.get(fullname)
        if canonical is None:
            return None
        # A parallel import of a different alias must not look recursive.
        resolving = getattr(self._local, "resolving", None)
        if resolving is None:
            resolving = self._local.resolving = set()
        if canonical in resolving:
            return None
        resolving.add(canonical)
        try:
            spec = importlib.util.find_spec(canonical)
        finally:
            resolving.discard(canonical)
        if spec is None:
            return None
        return importlib.util.spec_from_file_location(
            fullname, spec.origin, loader=_AliasLoader(canonical),
            submodule_search_locations=spec.submodule_search_locations)


if not any(isinstance(finder, _AliasFinder) for finder in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())
