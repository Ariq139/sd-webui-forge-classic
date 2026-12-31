# Single-GPU performance profiles

## Default

No performance launch arguments are needed on compatible GPUs. Device/backend, compute capability, VRAM/RAM, stream APIs, host registration, PyTorch Flash Attention, Comfy-Kitchen CUDA backend, Triton and graph facilities are detected independently after device selection and before stream/pinning globals initialize. There is no GPU model allowlist or upper VRAM cutoff. The installed PyTorch, driver and model format must already support the device; this profile cannot restore architectures omitted from a CUDA build.

| Facility | Admission |
| --- | --- |
| Guarded native CFG, token assembly, Qwen shortcuts | Single CUDA, ROCm, XPU or MPS device |
| Async offload streams | CUDA/ROCm/XPU stream APIs, at least 2 GiB VRAM and 8 GiB host RAM |
| Existing host registration, packed staging, buffer reuse | NVIDIA CUDA with host register/unregister APIs and at least 12 GiB RAM |
| Native GQA | NVIDIA SM80+ or ROCm with PyTorch Flash Attention available, and actual per-call flash eligibility |
| Shared eager INT8 rows | Automatic on NVIDIA SM80+; SM75+ with experimental profile; ordinary eager dispatch and supported layout |
| Native CUTLASS INT8 rows/packing | SM80+, enabled pinned Comfy-Kitchen CUDA backend, existing device/shape/registry checks |
| Triton/graph (experimental) | Compatible runtime and capability; individual kernel/capture checks remain |

The default staging ceilings for approximately 2, 4, 6, 8, 12 and 16+ GiB VRAM are 16, 32, 64, 128, 256 and 512 MiB respectively. With 12–24 GiB host RAM, cap staging at 64 MiB and host registration at 25% of physical RAM; with 24+ GiB RAM cap host registration at 45%, subject to the existing platform and available-memory limits. Below 12 GiB RAM, no automatic host registration or staging; below 8 GiB RAM, no automatic transfer streams. These are upper bounds, not allocations. Fully resident weights are not staged. Krea can look two blocks ahead if the first block has pending copies and at least half the staging budget remains. Each allocation still obeys the existing free-VRAM and source-version checks. This is budget-adaptive, not a measured latency controller.

Fresh native Krea loads on CUDA/ROCm prefer main blocks over prompt-only text fusion in equal-size residency groups; a valid explicit trace plan takes precedence. Scratch-reserve arithmetic and live eviction order remain unchanged. CPU, unsupported backends and deterministic mode keep baseline behavior. GPU-only/high-VRAM/no-VRAM modes suppress transfers but retain eligible non-transfer shortcuts; FP32 modes retain memory improvements without half-precision/native INT8 experiments. Multiple visible GPUs no longer disable the single-device policy. Experimental features are admitted individually.

## Public controls

| Mode | Behavior |
| --- | --- |
| No performance arguments | Established guarded optimizations. On compatible NVIDIA SM80+ with non-FP32 inference, also admit native shared INT8 rows, projection packing, eligible activation-space LoRA, conditioning/invariant caches, Qwen batching, static sigma handling, Krea edit prefetch and Anima shared modulation. Existing model, shape, batch and memory guards remain. |
| `--experimental` | Additionally admit newer Krea fitting/streaming, resident CPU originals, Comfy-inspired deferred pinning and staging, VAE phase placement, CUDA Graph capture, Triton/pointwise/compiler fusions and the remaining experimental paths. `--experimental-performance` and `--experimental-comfy-memory` remain compatibility aliases for the same profile. |
| `--disable-auto-performance` | Return to baseline if memory pressure, compatibility or throughput regressions occur. |

The promotion is based on the reported Krea/Anima stability, not a cross-model GPU benchmark. The shared paths may also admit other native models under their existing guards. Automatic mode does not enable Forge's optional JIT pointwise/Triton features or resident graph capture; dependency-internal compilation can still occur. The experimental mode prefers combined FLUX RMSNorm/RoPE/QKV assembly, then per-stream fused QK RoPE, then ordinary normalization and rotary. A resident native CFG1 FLUX/Z-Image graph is considered only when existing capture, memory, model and input guards pass. Warmup/capture locally suppress competing denoiser features and invariant caches without changing global flags; if admission declines, regular optimizations remain available. Actual capture/device errors still propagate rather than attempting an unsafe retry. Graph capture is experimental, not a guaranteed speedup.

The independent advanced controls `--cuda-allocator {native,async,expandable}` and `--residency-plan PATH` select an allocator override and optional trace-derived file, respectively; neither is a performance mode.

### Upgrading old launch scripts

Legacy performance flags are accepted with a deprecation warning, so existing
`COMMANDLINE_ARGS` do not fail argument parsing. Remove retired per-feature
switches and budgets (including `--cuda-stream [N]` and `--pin-shared-memory`):
the hardware policy now owns those settings. Legacy experimental flags do not
implicitly enable the new, broader experimental mode; opt in explicitly if wanted.

`--cuda-malloc` maps to `--cuda-allocator async` and
`--expandable-segments` maps to `--cuda-allocator expandable`.
An explicit `--cuda-allocator` takes precedence regardless of argument order.
If both legacy allocator flags are present, async takes precedence; remove both
and select one explicit allocator. Unknown flags still fail strict parsing.

## Shared memory and execution internals

Shared runtime controls use architecture-independent internal names: `adaptive_weight_residency`, `resident_weight_transfers`, and `experimental_memory_optimizations`. These are internal profile fields, not additional launch switches. The existing automatic and experimental admission rules are unchanged.

The common batch guard and activation-workspace state live in `backend/execution/workspace/batch_runtime.py`. Read-only allocation fallback and cache-error classification live under `backend/memory/recovery/`; tensor fingerprints and bounded CPU output storage live in `backend/sampling/cpu_cache.py`. Individual architectures still supply their own safe geometry, feature suppression and model-specific cache policies.

The stage-fitting planner accepts explicit eligible stage prefixes, with the original native block contract as its default. Its cached geometry uses the same admission predicate and replays the original budget and scratch checks. The current fresh-placement optimization remains admitted only by the existing Krea request contract; other architectures are not automatically enabled without validation. The generic stage-placement cache uses a new schema, so older optional fit records are rebuilt on demand.

## Multiple GPUs

Forge does not automatically enlist an unused GPU. `--multi-gpu` selects all visible CUDA devices by default, or an explicit comma-separated list of additional indexes. The memory-based planner selects replicas, N-device sharding, or single-device fallback; replica mode uses only as many devices as there are independent predictions and can measure adaptive CFG-1 batch allocation. Precision and quantization guards remain authoritative. See the [Multi-GPU guide](../guides/multi-gpu.md).

For each probed device, Forge derives independent denoiser, text-encoder and VAE profiles, including the corresponding component's explicit FP32 setting. Native placement and execution boundaries install request-local profiles and select the executing CUDA device without mutating launch flags. Shared linear, LoRA and transfer operations consult the scoped feature values rather than the old global booleans. Independent single-device components retain their existing guarded optimizations even when another component uses a different GPU. Actual shard/replica execution continues to admit only the conservative device-local paths. Unscoped callers and unprobed devices remain conservative.

Process-owned host pin registration and maximum stream scratch accounting remain global. For heterogeneous CUDA architectures, automatic third-party attention selection still uses PyTorch SDPA unless explicitly overridden. These global ownership and attention contracts are not changed by component-local profiling. Existing sharded CPU-stage hooks and all per-operation guards remain authoritative.

The implementation lives in `backend/performance/performance_profile.py` and `component_runtime.py`. Replica placement additionally selects a live memory-feasible subset and reserves workspace for each assigned slice instead of charging every GPU for the original batch. If the parallel path declines, ordinary sampling restores its full-workload reserve (including updated activation/conditioning bounds) before prediction. Recoverable placement failures can retry a smaller group only after replica cleanup; fatal device and uncertain CUDA completion errors cannot authorize placement replay.

Individual experimental switches and the separate stream/pinning and allocator switches are removed from the parser. Remove them from existing launch scripts. Internal feature fields remain to preserve guarded call sites and focused tests. The individual legacy experiments and earlier CPU-only validation history are available in [the previous documentation](https://github.com/Ariq139/sd-webui-forge-classic/blob/3adf079063dba7264bd1bb8a4c810159d2891f9a/docs/performance/single-gpu-performance.md).
