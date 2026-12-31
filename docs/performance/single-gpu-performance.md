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

## Multiple GPUs

Forge does not automatically enlist an unused GPU. Existing `--multi-gpu` (optionally with a secondary CUDA index) requests two-device execution. Its existing memory-based planner selects replicas, sharding, or single-device fallback, and the replica path measures adaptive batch splitting. The existing precision and quantization guards remain authoritative.

For selected devices, independently probe capability and memory and choose local transfer stream counts, native Flash GQA (with actual per-call eligibility), and Qwen intermediate shortcuts. For heterogeneous CUDA architectures, automatic attention selection uses PyTorch SDPA rather than a process-global third-party kernel, unless the user explicitly selects an attention implementation. Global scratch accounting conservatively uses the maximum selected stream count. Unprobed devices use the baseline. Model-wide caches, pinned-weight registration, prefetch/recycling, packing, graph capture and other single-device experiments remain disabled for distributed/separate-device configurations until their cross-device ownership and lifetime contracts are validated. Existing sharded CPU-stage hooks remain unchanged.

Individual experimental switches and the separate stream/pinning and allocator switches are removed from the parser. Remove them from existing launch scripts. Internal feature fields remain to preserve guarded call sites and focused tests. The individual legacy experiments and earlier CPU-only validation history are available in [the previous documentation](https://github.com/Ariq139/sd-webui-forge-classic/blob/3adf079063dba7264bd1bb8a4c810159d2891f9a/docs/performance/single-gpu-performance.md).

## Validation requirements

The new Qwen3-VL intermediate-only path is restricted to the native 4B configuration, requested pre-layer hidden states, no deepstack/visual positional masks, no observable forward hooks, and no requested final-layer normalization. Krea image conditioning keeps the original path. It skips the unused tail of the encoder rather than changing quantization.

Coalesced projection registration retains the entire source owner, uses existing pin limits and overlap protection, and unregisters the entire group once before migration. No asynchronous combined-copy lifetime change is made. Independent packed staging still rejects partial-storage slices. Eligible single-CUDA staging buffers can now be reused across denoising steps and across equal-capacity shapes within the live budget. Runtime residency records consumed-copy service and exposed waits and considers measured swaps on fresh placement without increasing the original resident/scratch ceilings. These paths still require hardware profiling; live weight migration and generic non-prefetched staging reuse are not implemented.

Run `python -m pytest -q tests/test_performance_profile.py tests/test_projection_pinning.py tests/test_qwen_shortcut.py tests/test_residency_policy.py tests/test_weight_prefetch_pool.py tests/test_packed_projection_groups.py tests/test_single_gpu_integration.py` in the normal Forge environment. Compare the baseline opt-out, automatic mode and experimental mode with identical checkpoint, resolution, seed, steps, CFG and LoRA settings. Record at least five warm generations, denoise and end-to-end time, peak host RAM/pinned RAM/VRAM, H2D service and exposed waits, output differences, repeated model swaps, interrupt/OOM recovery, and actual CUDA dispatch. Do not claim a speedup or production readiness without real hardware evidence across the admitted architectures/backends. In particular, validate GTX 1080 Ti (SM61), RTX 2080 (SM75), RTX 3060 Ti (SM86), RTX 4050 (SM89), larger-memory GPUs, and available non-CUDA backends; source-level capability checks and mocked tests are not GPU benchmarks.