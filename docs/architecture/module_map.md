# Upstream-compatible hybrid layout and relocation map

Baseline for this correction: fork `neo` at `62b7561c` (Batch A–E/AIMDO work).

Compared against Haoming02 `sd-webui-forge-classic` `upstream/neo` at `f8fb5427`.
The common Git ancestor is `8b582a82`. Upstream has 26 commits after that
ancestor; they are **not merged** by this structural correction (sync is a separate
step). The newest upstream commit (`f8fb5427`) modifies `modules/img2img.py`.
Upstream-only files not present in this fork before or after the correction:
`modules/conditioning_batch.py` and
`extensions-builtin/sd_forge_spectrum/lib_spectrum/forecast_cache.py`.

## Final directory structure

Haoming-owned files keep Haoming paths. Fork-specific implementation files live in
subsystem packages; only fork-specific old flat names are aliased.

```text
backend/                          # upstream root: 15 py + README.md + fork __init__.py
  __init__.py                     # fork: torch-free alias finder
  args.py attention.py float.py loader.py loader_gguf.py logging.py
  memory_management.py operations.py operations_gguf.py
  operations_mixed_precision.py quant_ops.py shared.py state_dict.py
  stream.py utils.py              # all upstream-owned original paths
  diffusion_engine/ huggingface/ misc/ modules/ multi_gpu/ nn/ patcher/
  sampling/ text_processing/       # untouched upstream subpackages
  memory/{aimdo,placement,residency,recovery,transfer,pressure}/
  loading/{checkpoint,gguf,storage}/
  quantization/{layouts,packing}/  kernels/{attention,fusion}/
  execution/{stages,graphs,workspace}/
  adapters/{lora,merging,fusion}/  ops/  performance/
  vae/{placement,tiling,transfer}/  model_specific/{anima,flux,krea,moss,qwen,wan}/

modules/                          # upstream root: 94 py + fork __init__.py
  __init__.py                     # fork: alias finder
  cache.py images.py modelloader.py processing.py sd_models.py ui.py ...
  api/ processing_scripts/ textual_inversion/ uni_pc/  # upstream dirs
  generation/{batch,conditioning,outputs,recovery}/  # fork-specific
  interface/ model_management/switching/ runtime/memory/ video/  # fork-specific

modules_forge/                    # upstream root: 16 py + fork __init__.py
  __init__.py                     # fork: alias finder
  config.py cuda_malloc.py diffusers_patcher.py forge_alter_samplers.py
  forge_version.py initialization.py main_entry.py main_thread.py
  patch_basic.py presets.py shared.py shared_options.py
  supported_controlnet.py supported_preprocessor.py utils.py uv_hook.py
  forge_canvas/ packages/         # untouched upstream dirs
  integration/lora_detection.py  native/  # fork-specific

javascript/                       # upstream 32 owner files restored at root
  *.js (32 upstream files)
  gallery/completedGallery.js generation/generationRecovery.js
  workspace/styleDialogs.js workspace/workspaceRecovery.js  # fork-only

tools/{benchmarks,diagnostics,maintenance}/  docs/{architecture,guides,
  performance,validation,development}/         tests/{memory,loading}/
```

Upstream-owned Python files restored at original paths: **125**
(backend 15, modules 94, modules_forge 16, counting files present in this fork;
the two newer upstream additions are listed above). Upstream-owned JavaScript
files restored at root: **32**. Upstream directories `diffusion_engine/`,
`huggingface/`, `misc/`, `modules/`, `multi_gpu/`, `nn/`, `patcher/`,
`sampling/`, `text_processing/`, `api/`, `processing_scripts/`,
`textual_inversion/`, `uni_pc/`, `forge_canvas/`, and `packages/` were not
reorganized.

Fork subsystem packages (non-upstream implementations):

| Package | Fork Python files (excluding __init__) |
| --- | --- |
| `backend/adapters/fusion` | 3 |
| `backend/adapters/lora` | 3 |
| `backend/adapters/merging` | 1 |
| `backend/diffusion_engine` | 16 |
| `backend/execution/graphs` | 3 |
| `backend/execution/stages` | 6 |
| `backend/execution/workspace` | 4 |
| `backend/kernels/attention` | 5 |
| `backend/kernels/fusion` | 1 |
| `backend/loading/checkpoint` | 2 |
| `backend/loading/gguf` | 4 |
| `backend/loading/storage` | 7 |
| `backend/memory/aimdo` | 8 |
| `backend/memory/placement` | 8 |
| `backend/memory/pressure` | 4 |
| `backend/memory/recovery` | 3 |
| `backend/memory/residency` | 6 |
| `backend/memory/transfer` | 16 |
| `backend/misc` | 4 |
| `backend/model_specific/anima` | 1 |
| `backend/model_specific/flux` | 4 |
| `backend/model_specific/krea` | 9 |
| `backend/model_specific/moss` | 1 |
| `backend/model_specific/qwen` | 1 |
| `backend/model_specific/wan` | 2 |
| `backend/modules` | 2 |
| `backend/multi_gpu` | 11 |
| `backend/nn` | 21 |
| `backend/nn/cnets` | 3 |
| `backend/nn/llm` | 3 |
| `backend/nn/pixeldit` | 4 |
| `backend/ops` | 4 |
| `backend/patcher` | 7 |
| `backend/performance` | 4 |
| `backend/quantization/layouts` | 5 |
| `backend/quantization/packing` | 14 |
| `backend/sampling` | 8 |
| `backend/text_processing` | 24 |
| `backend/vae` | 4 |
| `backend/vae/placement` | 1 |
| `backend/vae/tiling` | 2 |
| `backend/vae/transfer` | 4 |
| `modules/api` | 3 |
| `modules/generation/batch` | 6 |
| `modules/generation/conditioning` | 4 |
| `modules/generation/outputs` | 5 |
| `modules/generation/recovery` | 1 |
| `modules/interface` | 6 |
| `modules/model_management/switching` | 1 |
| `modules/processing_scripts` | 7 |
| `modules/runtime/memory` | 1 |
| `modules/textual_inversion` | 1 |
| `modules/uni_pc` | 1 |
| `modules/video` | 1 |
| `modules_forge/forge_canvas` | 1 |
| `modules_forge/integration` | 1 |
| `modules_forge/native` | 9 |
| `modules_forge/packages/comfy` | 2 |
| `modules_forge/packages/comfy/weight_adapter` | 8 |
| `modules_forge/packages/gguf` | 3 |
| `modules_forge/packages/huggingface_guess` | 5 |
| `modules_forge/packages/k_diffusion` | 4 |

## Upstream compatibility decisions

- Upstream-owned files remain at their original paths with the fork's existing
  Batch A–E/AIMDO modifications preserved. No upstream file was renamed or
  deleted by this correction; mechanical `__file__` depth changes from the
  previous experiment were reverted for files moved back to the root.
- Fork-only implementations stay in subsystem packages. Their old flat import
  names resolve to the canonical package module through the torch-free alias
  finder in `backend/__init__.py`, `modules/__init__.py`, or
  `modules_forge/__init__.py`. The finder returns the same module object;
  mutable globals, caches, registries and monkey-patched attributes are shared.
- Guarded reentrant imports fail like normal circular imports instead of
  registering a partially initialized canonical module under a legacy name.
- Restored upstream imports use upstream paths again (for example
  `backend.memory_management`, `backend.operations`, `modules.images`,
  `modules.modelloader`, `modules.ui`, `modules_forge.initialization`).
- Fork-only old paths retain aliases; upstream never owned those files, so an
  upstream merge cannot reintroduce them as competing physical files.
- `backend/performance.py` was fork-only (not upstream-owned); it became the
  `backend.performance` package `__init__.py` and retains its public imports.
- `modules/scripts.py` remains at the upstream path with one fork-owned
  compatibility extension: `list_scripts` walks subdirectories while keeping
  basename canonical names and basename-sorted load order for the four
  fork-only JavaScript files.
- `backend.memory.aimdo` remains the fork subsystem and is split into
  `allocator.py`, `policy.py`, `safety.py`, `sources.py`, `entries.py`,
  `residency.py`, `runtime.py`, and `probe.py`; runtime probes stay lazy after
  torch import so AIMDO early initialization order is unchanged.
- Launch arguments, settings keys, model directories, extension discovery,
  and vendor code under `modules_forge/packages/` are unchanged. No new
  dependencies, precision changes, default feature changes, or upstream
  synchronization commits were introduced.

## Relocation map

### Upstream-owned files returned from the former refactor locations

These files existed in upstream `neo`; they were briefly placed in package
locations by the first restructuring and are now restored to the original
upstream path. No alias entry is needed because old path == canonical path.

**backend** (9 files)

| Former package path | Restored upstream path |
| --- | --- |
| `backend/kernels/attention/attention.py` | `backend/attention.py` |
| `backend/loading/checkpoint/loader.py` | `backend/loader.py` |
| `backend/loading/gguf/loader_gguf.py` | `backend/loader_gguf.py` |
| `backend/memory/management.py` | `backend/memory_management.py` |
| `backend/ops/core.py` | `backend/operations.py` |
| `backend/loading/gguf/operations_gguf.py` | `backend/operations_gguf.py` |
| `backend/ops/mixed_precision.py` | `backend/operations_mixed_precision.py` |
| `backend/quantization/layouts/quant_ops.py` | `backend/quant_ops.py` |
| `backend/loading/checkpoint/state_dict.py` | `backend/state_dict.py` |

**modules** (69 files)

| Former package path | Restored upstream path |
| --- | --- |
| `modules/model_management/loading/cache.py` | `modules/cache.py` |
| `modules/image_processing/codeformer_model.py` | `modules/codeformer_model.py` |
| `modules/model_management/loading/config_states.py` | `modules/config_states.py` |
| `modules/image_processing/esrgan_model.py` | `modules/esrgan_model.py` |
| `modules/image_processing/extras.py` | `modules/extras.py` |
| `modules/image_processing/face_restoration.py` | `modules/face_restoration.py` |
| `modules/image_processing/face_restoration_utils.py` | `modules/face_restoration_utils.py` |
| `modules/runtime/scheduling/fifo_lock.py` | `modules/fifo_lock.py` |
| `modules/image_processing/gfpgan_model.py` | `modules/gfpgan_model.py` |
| `modules/runtime/scheduling/gitpython_hack.py` | `modules/gitpython_hack.py` |
| `modules/interface/gradio_extensions.py` | `modules/gradio_extensions.py` |
| `modules/model_management/loading/hashes.py` | `modules/hashes.py` |
| `modules/image_processing/images.py` | `modules/images.py` |
| `modules/generation/conditioning/infotext_utils.py` | `modules/infotext_utils.py` |
| `modules/configuration/logging_config.py` | `modules/logging_config.py` |
| `modules/image_processing/masking.py` | `modules/masking.py` |
| `modules/runtime/memory/memmon.py` | `modules/memmon.py` |
| `modules/model_management/loading/modelloader.py` | `modules/modelloader.py` |
| `modules/runtime/scheduling/ngrok.py` | `modules/ngrok.py` |
| `modules/runtime/patches.py` | `modules/patches.py` |
| `modules/image_processing/postprocessing.py` | `modules/postprocessing.py` |
| `modules/runtime/scheduling/profiling.py` | `modules/profiling.py` |
| `modules/generation/batch/progress.py` | `modules/progress.py` |
| `modules/generation/conditioning/prompt_parser.py` | `modules/prompt_parser.py` |
| `modules/runtime/scheduling/restart.py` | `modules/restart.py` |
| `modules/runtime/scheduling/rng.py` | `modules/rng.py` |
| `modules/runtime/scheduling/rng_philox.py` | `modules/rng_philox.py` |
| `modules/runtime/scheduling/safe.py` | `modules/safe.py` |
| `modules/generation/lifecycle/scripts_auto_postprocessing.py` | `modules/scripts_auto_postprocessing.py` |
| `modules/generation/lifecycle/scripts_postprocessing.py` | `modules/scripts_postprocessing.py` |
| `modules/samplers/sd_samplers.py` | `modules/sd_samplers.py` |
| `modules/samplers/sd_samplers_cfg_denoiser.py` | `modules/sd_samplers_cfg_denoiser.py` |
| `modules/samplers/sd_samplers_common.py` | `modules/sd_samplers_common.py` |
| `modules/samplers/sd_samplers_extra.py` | `modules/sd_samplers_extra.py` |
| `modules/samplers/sd_samplers_kdiffusion.py` | `modules/sd_samplers_kdiffusion.py` |
| `modules/samplers/sd_samplers_timesteps.py` | `modules/sd_samplers_timesteps.py` |
| `modules/samplers/sd_samplers_timesteps_impl.py` | `modules/sd_samplers_timesteps_impl.py` |
| `modules/samplers/sd_schedulers.py` | `modules/sd_schedulers.py` |
| `modules/model_management/loading/sd_unet.py` | `modules/sd_unet.py` |
| `modules/model_management/loading/sd_vae.py` | `modules/sd_vae.py` |
| `modules/model_management/loading/sd_vae_approx.py` | `modules/sd_vae_approx.py` |
| `modules/model_management/loading/sd_vae_taesd.py` | `modules/sd_vae_taesd.py` |
| `modules/configuration/shared_cmd_options.py` | `modules/shared_cmd_options.py` |
| `modules/configuration/shared_gradio_themes.py` | `modules/shared_gradio_themes.py` |
| `modules/configuration/shared_items.py` | `modules/shared_items.py` |
| `modules/configuration/shared_options.py` | `modules/shared_options.py` |
| `modules/configuration/shared_total_tqdm.py` | `modules/shared_total_tqdm.py` |
| `modules/generation/conditioning/styles.py` | `modules/styles.py` |
| `modules/runtime/scheduling/sysinfo.py` | `modules/sysinfo.py` |
| `modules/runtime/torch_utils.py` | `modules/torch_utils.py` |
| `modules/interface/ui_checkpoint_merger.py` | `modules/ui_checkpoint_merger.py` |
| `modules/interface/ui_common.py` | `modules/ui_common.py` |
| `modules/interface/ui_components.py` | `modules/ui_components.py` |
| `modules/interface/ui_extensions.py` | `modules/ui_extensions.py` |
| `modules/interface/ui_extra_networks.py` | `modules/ui_extra_networks.py` |
| `modules/interface/ui_extra_networks_checkpoints.py` | `modules/ui_extra_networks_checkpoints.py` |
| `modules/interface/ui_extra_networks_checkpoints_user_metadata.py` | `modules/ui_extra_networks_checkpoints_user_metadata.py` |
| `modules/interface/ui_extra_networks_textual_inversion.py` | `modules/ui_extra_networks_textual_inversion.py` |
| `modules/interface/ui_extra_networks_user_metadata.py` | `modules/ui_extra_networks_user_metadata.py` |
| `modules/interface/ui_gradio_extensions.py` | `modules/ui_gradio_extensions.py` |
| `modules/interface/ui_loadsave.py` | `modules/ui_loadsave.py` |
| `modules/interface/ui_postprocessing.py` | `modules/ui_postprocessing.py` |
| `modules/interface/ui_prompt_styles.py` | `modules/ui_prompt_styles.py` |
| `modules/interface/settings/ui_settings.py` | `modules/ui_settings.py` |
| `modules/interface/ui_tempdir.py` | `modules/ui_tempdir.py` |
| `modules/interface/ui_toprow.py` | `modules/ui_toprow.py` |
| `modules/image_processing/upscaler.py` | `modules/upscaler.py` |
| `modules/image_processing/upscaler_utils.py` | `modules/upscaler_utils.py` |
| `modules/runtime/util.py` | `modules/util.py` |

**modules_forge** (13 files)

| Former package path | Restored upstream path |
| --- | --- |
| `modules_forge/configuration/config.py` | `modules_forge/config.py` |
| `modules_forge/startup/cuda_malloc.py` | `modules_forge/cuda_malloc.py` |
| `modules_forge/integration/diffusers_patcher.py` | `modules_forge/diffusers_patcher.py` |
| `modules_forge/integration/forge_alter_samplers.py` | `modules_forge/forge_alter_samplers.py` |
| `modules_forge/startup/forge_version.py` | `modules_forge/forge_version.py` |
| `modules_forge/startup/initialization.py` | `modules_forge/initialization.py` |
| `modules_forge/interface/main_entry.py` | `modules_forge/main_entry.py` |
| `modules_forge/interface/main_thread.py` | `modules_forge/main_thread.py` |
| `modules_forge/interface/presets.py` | `modules_forge/presets.py` |
| `modules_forge/configuration/shared_options.py` | `modules_forge/shared_options.py` |
| `modules_forge/integration/supported_controlnet.py` | `modules_forge/supported_controlnet.py` |
| `modules_forge/integration/supported_preprocessor.py` | `modules_forge/supported_preprocessor.py` |
| `modules_forge/startup/uv_hook.py` | `modules_forge/uv_hook.py` |

### Fork-specific `backend` aliases (legacy -> canonical)

| Legacy import | Canonical import |
| --- | --- |
| `backend.activation_quantization` | `backend.quantization.layouts.activation_quantization` |
| `backend.activation_workspace` | `backend.execution.workspace.activation_workspace` |
| `backend.adapter_key_maps` | `backend.adapters.lora.adapter_key_maps` |
| `backend.adapter_tile_geometry` | `backend.adapters.lora.adapter_tile_geometry` |
| `backend.adaptive_oom_budget` | `backend.memory.recovery.adaptive_oom_budget` |
| `backend.aimdo_allocator` | `backend.memory.aimdo.allocator` |
| `backend.aimdo_policy` | `backend.memory.aimdo.policy` |
| `backend.aimdo_residency` | `backend.memory.aimdo.residency` |
| `backend.aimdo_runtime` | `backend.memory.aimdo.runtime` |
| `backend.aimdo_safety` | `backend.memory.aimdo.safety` |
| `backend.anima_schedule` | `backend.model_specific.anima.anima_schedule` |
| `backend.attention_calibration` | `backend.kernels.attention.attention_calibration` |
| `backend.block_scale_layout` | `backend.quantization.layouts.block_scale_layout` |
| `backend.bounded_complex_adapter` | `backend.adapters.fusion.bounded_complex_adapter` |
| `backend.bounded_execution` | `backend.ops.bounded_execution` |
| `backend.bounded_lora` | `backend.adapters.lora.bounded_lora` |
| `backend.bounded_mixed_linear` | `backend.ops.bounded_mixed_linear` |
| `backend.bounded_native_mlp` | `backend.ops.bounded_native_mlp` |
| `backend.checkpoint_destination` | `backend.loading.storage.checkpoint_destination` |
| `backend.checkpoint_detection` | `backend.loading.storage.checkpoint_detection` |
| `backend.checkpoint_gds` | `backend.loading.storage.checkpoint_gds` |
| `backend.checkpoint_read_order` | `backend.loading.storage.checkpoint_read_order` |
| `backend.checkpoint_storage` | `backend.loading.storage.checkpoint_storage` |
| `backend.chunked_int8_projection` | `backend.quantization.packing.chunked_int8_projection` |
| `backend.ck_attention_policy` | `backend.kernels.attention.ck_attention_policy` |
| `backend.ck_rope_policy` | `backend.kernels.attention.ck_rope_policy` |
| `backend.cold_placement` | `backend.memory.placement.cold_placement` |
| `backend.complex_adapter_bypass` | `backend.adapters.fusion.complex_adapter_bypass` |
| `backend.conditioning_accumulator` | `backend.execution.stages.conditioning_accumulator` |
| `backend.consuming_loader` | `backend.loading.checkpoint.consuming_loader` |
| `backend.cross_model_invariants` | `backend.execution.stages.cross_model_invariants` |
| `backend.cuda_oom_recovery` | `backend.memory.recovery.cuda_oom_recovery` |
| `backend.deferred_pins` | `backend.memory.transfer.deferred_pins` |
| `backend.embedding_rows` | `backend.quantization.layouts.embedding_rows` |
| `backend.extended_stage_graphs` | `backend.execution.stages.extended_stage_graphs` |
| `backend.file_backed_projection` | `backend.memory.transfer.file_backed_projection` |
| `backend.file_backed_weights` | `backend.memory.transfer.file_backed_weights` |
| `backend.file_identity` | `backend.loading.storage.file_identity` |
| `backend.fit_plan_cache` | `backend.memory.placement.fit_plan_cache` |
| `backend.flux_attention_assembly` | `backend.model_specific.flux.flux_attention_assembly` |
| `backend.flux_attention_assembly_kernel` | `backend.model_specific.flux.flux_attention_assembly_kernel` |
| `backend.flux_rope_assembly` | `backend.model_specific.flux.flux_rope_assembly` |
| `backend.flux_rope_assembly_kernel` | `backend.model_specific.flux.flux_rope_assembly_kernel` |
| `backend.fused_pointwise` | `backend.kernels.fusion.fused_pointwise` |
| `backend.gate_up_packing` | `backend.quantization.packing.gate_up_packing` |
| `backend.gds_admission` | `backend.loading.storage.gds_admission` |
| `backend.gguf_dispatch_calibration` | `backend.loading.gguf.gguf_dispatch_calibration` |
| `backend.gguf_remap_tiles` | `backend.loading.gguf.gguf_remap_tiles` |
| `backend.gguf_stage_storage` | `backend.loading.gguf.gguf_stage_storage` |
| `backend.gguf_tile_transfer` | `backend.loading.gguf.gguf_tile_transfer` |
| `backend.graph_span_policy` | `backend.execution.graphs.graph_span_policy` |
| `backend.grouped_projection_packing` | `backend.quantization.packing.grouped_projection_packing` |
| `backend.hidden_state_assembly` | `backend.execution.workspace.hidden_state_assembly` |
| `backend.host_tile_ring` | `backend.memory.transfer.host_tile_ring` |
| `backend.image_postprocessing` | `backend.vae.image_postprocessing` |
| `backend.kitchen_adapter_fusion` | `backend.adapters.fusion.kitchen_adapter_fusion` |
| `backend.kitchen_compat` | `backend.quantization.layouts.kitchen_compat` |
| `backend.krea_batch_policy` | `backend.model_specific.krea.krea_batch_policy` |
| `backend.krea_norm_cache` | `backend.model_specific.krea.krea_norm_cache` |
| `backend.krea_reference_preparation` | `backend.model_specific.krea.krea_reference_preparation` |
| `backend.krea_streamed_int8` | `backend.model_specific.krea.krea_streamed_int8` |
| `backend.krea_transfer_policy` | `backend.model_specific.krea.krea_transfer_policy` |
| `backend.krea_txt2img` | `backend.model_specific.krea.krea_txt2img` |
| `backend.krea_txt2img_cache` | `backend.model_specific.krea.krea_txt2img_cache` |
| `backend.krea_weight_only_kernel` | `backend.model_specific.krea.krea_weight_only_kernel` |
| `backend.krea_weight_validation` | `backend.model_specific.krea.krea_weight_validation` |
| `backend.memory_errors` | `backend.memory.recovery.memory_errors` |
| `backend.memory_pressure` | `backend.memory.pressure.memory_pressure` |
| `backend.metadata_checkpoint` | `backend.loading.checkpoint.metadata_checkpoint` |
| `backend.model_fit` | `backend.memory.placement.model_fit` |
| `backend.moss_reference_tier` | `backend.model_specific.moss.moss_reference_tier` |
| `backend.native_allocation_plan` | `backend.execution.graphs.native_allocation_plan` |
| `backend.native_gqa` | `backend.kernels.attention.native_gqa` |
| `backend.native_int8_rows` | `backend.quantization.packing.native_int8_rows` |
| `backend.native_pressure` | `backend.memory.pressure.native_pressure` |
| `backend.native_resident_storage` | `backend.memory.residency.native_resident_storage` |
| `backend.native_source_preparation` | `backend.memory.residency.native_source_preparation` |
| `backend.native_stage_graph` | `backend.execution.stages.native_stage_graph` |
| `backend.operations_lora` | `backend.ops.lora` |
| `backend.optional_memory_policy` | `backend.memory.pressure.optional_memory_policy` |
| `backend.ordinary_transfer` | `backend.memory.transfer.ordinary_transfer` |
| `backend.packed_linear_kernels` | `backend.quantization.packing.packed_linear_kernels` |
| `backend.packed_projection_reuse` | `backend.quantization.packing.packed_projection_reuse` |
| `backend.packed_row_policy` | `backend.quantization.packing.packed_row_policy` |
| `backend.packed_weight_identity` | `backend.quantization.packing.packed_weight_identity` |
| `backend.packed_weight_merge` | `backend.quantization.packing.packed_weight_merge` |
| `backend.performance_profile` | `backend.performance.performance_profile` |
| `backend.physical_vram` | `backend.memory.pressure.physical_vram` |
| `backend.pin_ranges` | `backend.memory.transfer.pin_ranges` |
| `backend.pipeline_transition` | `backend.memory.placement.pipeline_transition` |
| `backend.placement_preparation` | `backend.memory.placement.placement_preparation` |
| `backend.placement_recovery` | `backend.memory.placement.placement_recovery` |
| `backend.placement_scope` | `backend.memory.placement.placement_scope` |
| `backend.prefetch_lookahead_policy` | `backend.memory.transfer.prefetch_lookahead_policy` |
| `backend.prefetch_runtime` | `backend.memory.transfer.prefetch_runtime` |
| `backend.preparation_timing` | `backend.performance.preparation_timing` |
| `backend.projection_packing` | `backend.quantization.packing.projection_packing` |
| `backend.projection_pinning` | `backend.memory.transfer.projection_pinning` |
| `backend.quantized_storage` | `backend.quantization.layouts.quantized_storage` |
| `backend.qwen21_prefix_cache` | `backend.model_specific.qwen.qwen21_prefix_cache` |
| `backend.remaining_performance` | `backend.performance.remaining_performance` |
| `backend.residency_policy` | `backend.memory.residency.residency_policy` |
| `backend.resident_denoiser_graph` | `backend.memory.residency.resident_denoiser_graph` |
| `backend.resident_placement` | `backend.memory.placement.resident_placement` |
| `backend.resident_shadows` | `backend.memory.residency.resident_shadows` |
| `backend.rope_packing_cache` | `backend.kernels.attention.rope_packing_cache` |
| `backend.runtime_residency` | `backend.memory.residency.runtime_residency` |
| `backend.segmented_int8` | `backend.quantization.packing.segmented_int8` |
| `backend.segmented_int8_kernel` | `backend.quantization.packing.segmented_int8_kernel` |
| `backend.single_gpu_fastpaths` | `backend.performance.single_gpu_fastpaths` |
| `backend.sm86_int8_policy` | `backend.quantization.packing.sm86_int8_policy` |
| `backend.small_m_layout` | `backend.quantization.packing.small_m_layout` |
| `backend.stage_architectures` | `backend.execution.stages.stage_architectures` |
| `backend.stage_runtime` | `backend.execution.stages.stage_runtime` |
| `backend.staged_weight_graph` | `backend.execution.graphs.staged_weight_graph` |
| `backend.staging_buffer_pool` | `backend.memory.transfer.staging_buffer_pool` |
| `backend.storage_identity` | `backend.memory.transfer.storage_identity` |
| `backend.streamed_prefix` | `backend.memory.transfer.streamed_prefix` |
| `backend.tiled_weight_merge` | `backend.adapters.merging.tiled_weight_merge` |
| `backend.tokenwise_workspace` | `backend.execution.workspace.tokenwise_workspace` |
| `backend.transfer_arena` | `backend.memory.transfer.transfer_arena` |
| `backend.transfer_content_identity` | `backend.memory.transfer.transfer_content_identity` |
| `backend.transfer_ownership` | `backend.memory.transfer.transfer_ownership` |
| `backend.vae_batch_retry` | `backend.vae.vae_batch_retry` |
| `backend.vae_chunk_recovery` | `backend.vae.vae_chunk_recovery` |
| `backend.vae_fused_strips` | `backend.vae.transfer.vae_fused_strips` |
| `backend.vae_output_transfer` | `backend.vae.transfer.vae_output_transfer` |
| `backend.vae_phase_placement` | `backend.vae.placement.vae_phase_placement` |
| `backend.vae_phase_policy` | `backend.vae.vae_phase_policy` |
| `backend.vae_stage_prefetch` | `backend.vae.transfer.vae_stage_prefetch` |
| `backend.vae_stripes` | `backend.vae.transfer.vae_stripes` |
| `backend.vae_tile_policy` | `backend.vae.tiling.vae_tile_policy` |
| `backend.vae_tile_transfer` | `backend.vae.tiling.vae_tile_transfer` |
| `backend.wan_decode_transfer` | `backend.model_specific.wan.wan_decode_transfer` |
| `backend.wan_decoder_placement` | `backend.model_specific.wan.wan_decoder_placement` |
| `backend.weight_prefetch` | `backend.memory.transfer.weight_prefetch` |
| `backend.workspace_admission` | `backend.execution.workspace.workspace_admission` |

### Fork-specific `modules` aliases (legacy -> canonical)

| Legacy import | Canonical import |
| --- | --- |
| `modules.batch_gallery` | `modules.generation.batch.batch_gallery` |
| `modules.batch_planning` | `modules.generation.batch.batch_planning` |
| `modules.batch_progress` | `modules.generation.batch.batch_progress` |
| `modules.batch_resources` | `modules.generation.batch.batch_resources` |
| `modules.bulk_conditioning` | `modules.generation.conditioning.bulk_conditioning` |
| `modules.bulk_saving` | `modules.generation.outputs.bulk_saving` |
| `modules.completed_gallery` | `modules.generation.outputs.completed_gallery` |
| `modules.forge_prompt_metadata` | `modules.generation.conditioning.forge_prompt_metadata` |
| `modules.gallery_storage` | `modules.generation.outputs.gallery_storage` |
| `modules.grid_policy` | `modules.generation.batch.grid_policy` |
| `modules.grouped_inputs` | `modules.generation.batch.grouped_inputs` |
| `modules.infinite_generation` | `modules.generation.recovery.infinite_generation` |
| `modules.latent_retention` | `modules.generation.conditioning.latent_retention` |
| `modules.lora_schedule` | `modules.generation.conditioning.lora_schedule` |
| `modules.memory_admission` | `modules.runtime.memory.memory_admission` |
| `modules.mobile_gallery` | `modules.generation.outputs.mobile_gallery` |
| `modules.model_reload_lifecycle` | `modules.model_management.switching.model_reload_lifecycle` |
| `modules.preview_delivery` | `modules.generation.outputs.preview_delivery` |
| `modules.ui_ideogram` | `modules.interface.ui_ideogram` |
| `modules.ui_ltx2_video` | `modules.interface.ui_ltx2_video` |
| `modules.ui_neo_guide` | `modules.interface.ui_neo_guide` |
| `modules.ui_result_recovery` | `modules.interface.ui_result_recovery` |
| `modules.ui_result_utils` | `modules.interface.ui_result_utils` |
| `modules.ui_workspace` | `modules.interface.ui_workspace` |
| `modules.video_stream` | `modules.video.video_stream` |

### Fork-specific `modules_forge` aliases (legacy -> canonical)

| Legacy import | Canonical import |
| --- | --- |
| `modules_forge.lora_detection` | `modules_forge.integration.lora_detection` |
| `modules_forge.native_host_memory` | `modules_forge.native.native_host_memory` |
| `modules_forge.native_models` | `modules_forge.native.native_models` |
| `modules_forge.native_outputs` | `modules_forge.native.native_outputs` |
| `modules_forge.native_pipeline_speed` | `modules_forge.native.native_pipeline_speed` |
| `modules_forge.native_recipes` | `modules_forge.native.native_recipes` |
| `modules_forge.native_requests` | `modules_forge.native.native_requests` |
| `modules_forge.native_runtime` | `modules_forge.native.native_runtime` |
| `modules_forge.native_validation` | `modules_forge.native.native_validation` |
| `modules_forge.pruna_decoder` | `modules_forge.native.pruna_decoder` |

### Non-Python relocation

- JavaScript: 32 upstream-owned files restored to `javascript/<file>.js`;
  fork-only files: `javascript/gallery/completedGallery.js`, `javascript/generation/generationRecovery.js`, `javascript/workspace/styleDialogs.js`, `javascript/workspace/workspaceRecovery.js`.
- Tools: `tools/__pycache__/aimdo_probe.cpython-313.pyc`, `tools/benchmarks/benchmark_attention_calibration.py`, `tools/benchmarks/benchmark_ck_attention_gqa.py`, `tools/benchmarks/benchmark_ck_rope_inplace.py`, `tools/diagnostics/aimdo_probe.py`, `tools/maintenance/audit_imports.py`, `tools/maintenance/krea_hybrid_encoder.py`.
- Tests: `tests/__init__.py`, `tests/__pycache__/__init__.cpython-313.pyc`, `tests/__pycache__/test_adaptive_oom_budget.cpython-313.pyc`, `tests/__pycache__/test_aimdo_gpu.cpython-313.pyc`, `tests/__pycache__/test_aimdo_integration.cpython-313.pyc`, `tests/__pycache__/test_cuda_oom_recovery.cpython-313.pyc`, `tests/__pycache__/test_model_reload_lifecycle.cpython-313.pyc`, `tests/__pycache__/test_native_memory_ownership.cpython-313.pyc`, `tests/__pycache__/test_placement_recovery.cpython-313.pyc`, `tests/loading/__init__.py`, `tests/loading/__pycache__/__init__.cpython-313.pyc`, `tests/loading/__pycache__/test_model_reload_lifecycle.cpython-313.pyc`, `tests/loading/test_model_reload_lifecycle.py`, `tests/memory/__init__.py`, `tests/memory/__pycache__/__init__.cpython-313.pyc`, `tests/memory/__pycache__/test_adaptive_oom_budget.cpython-313.pyc`, `tests/memory/__pycache__/test_cuda_oom_recovery.cpython-313.pyc`, `tests/memory/__pycache__/test_native_memory_ownership.cpython-313.pyc`, `tests/memory/__pycache__/test_placement_recovery.cpython-313.pyc`, `tests/memory/test_adaptive_oom_budget.py`, `tests/memory/test_cuda_oom_recovery.py`, `tests/memory/test_native_memory_ownership.py`, `tests/memory/test_placement_recovery.py`.
- Documentation: organized under `docs/architecture/`, `docs/guides/`,
  `docs/performance/`, `docs/validation/`, and `docs/development/`.

## Remaining upstream merge conflicts and limitations

- Upstream has 26 commits after the common ancestor (`upstream/neo` at `f8fb5427`); they are intentionally
  not merged here. Two upstream-only Python files currently absent are
  `modules/conditioning_batch.py` and
  `extensions-builtin/sd_forge_spectrum/lib_spectrum/forecast_cache.py`.
- Upstream-owned files with substantial preserved fork changes remain the
  conflict surface of any future upstream merge even though their paths now
  match upstream: `backend/memory_management.py`, `backend/patcher/base.py`,
  `backend/nn/krea.py`, `backend/patcher/vae.py`,
  `backend/sampling/sampling_function.py`, `modules/processing.py`,
  `backend/operations.py`, `backend/operations_mixed_precision.py`,
  `modules/ui.py`, `backend/nn/flux.py`, and `backend/operations_gguf.py`
  (top modified upstream-owned files). Resolve future upstream edits on these
  paths directly; do not reintroduce package copies.
- `modules/scripts.py` carries the recursive `list_scripts` change needed for
  the four fork-only JS subdirectories; preserve that modification on merge.
- Existing first-pass import cycles/optional dependencies are pre-existing
  baseline behavior; the static audit uses canonical-first import checks and
  normal application initialization order was not exercised end-to-end.
- Validation limitations: no CPU regression suite was run for this
  structural correction per instruction; no full application launch, extension
  callback sweep, GPU numerical/performance benchmark, or RTX 3060 Ti
  acceptance run was performed. Validation covered compilation, audit with
  172 alias identity pairs / 0 mismatches / 0 shadow conflicts, 2,677 static
  internal import statements checked (2 pre-existing unresolved warnings),
  125/125 upstream-owned Python paths restored, and the AIMDO probe tool
  (`tools/diagnostics/aimdo_probe.py`) passing on the available CUDA device.

## Validation commands

```powershell
python tools/maintenance/audit_imports.py
python -m compileall -q backend modules modules_forge
python tools/diagnostics/aimdo_probe.py --device 0   # optional GPU probe
```

## Follow-up: canonical import metadata

The three lazy legacy alias loaders now resolve the canonical module in
`create_module`, but return `None` so Python initializes a temporary module
under the legacy spec. `exec_module` replaces only the legacy entry in
`sys.modules` with the resolved canonical object. This avoids importlib
overwriting the canonical module's `__spec__` with an alias spec. Canonical
name, loader, package and module identity remain authoritative for reload
and introspection. Existing reentrant-import guards, alias mappings and
torch-free startup are retained; no upstream-owned file is moved or edited.

Validation: source inspection of the importlib module creation/loading
contract and the three matching loader changes. CPU regression tests and
full startup/import-order validation remain unrun per the existing scope.
The preceding agent's reported audit counts apply to the earlier commit,
not to a new independent runtime verification.
