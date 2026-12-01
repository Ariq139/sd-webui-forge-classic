# Single-GPU performance profiles

## Default

No launch arguments are needed on a compatible single GPU. Device/backend, compute capability, VRAM/RAM, stream APIs, host registration, PyTorch Flash Attention, Comfy-Kitchen CUDA backend, Triton and graph facilities are detected independently after device selection and before stream/pinning globals initialize. There is no GPU model allowlist or upper VRAM cutoff. The installed PyTorch, driver and model format must already support the device; this profile cannot restore architectures omitted from a CUDA build.

| Facility | Admission |
| --- | --- |
| Guarded native CFG, token assembly, Qwen shortcuts | Single CUDA, ROCm, XPU or MPS device |
| Async offload streams | CUDA/ROCm/XPU stream APIs, at least 2 GiB VRAM and 8 GiB host RAM |
| Existing host registration, packed staging, buffer reuse | NVIDIA CUDA with host register/unregister APIs and at least 12 GiB RAM |
| Native GQA | NVIDIA SM80+ or ROCm with PyTorch Flash Attention available, and actual per-call flash eligibility |
| Shared eager INT8 rows (experimental) | NVIDIA SM75+, ordinary eager dispatch and supported layout |
| Native CUTLASS INT8 rows/packing (experimental) | SM80+, enabled pinned Comfy-Kitchen CUDA backend, existing device/shape/registry checks |
| Triton/graph (experimental) | Compatible runtime and capability; individual kernel/capture checks remain |

The default staging ceilings for approximately 2, 4, 6, 8, 12 and 16+ GiB VRAM are 16, 32, 64, 128, 256 and 512 MiB respectively. With 12–24 GiB host RAM, cap staging at 64 MiB and host registration at 25% of physical RAM; with 24+ GiB RAM cap host registration at 45%, subject to the existing platform and available-memory limits. Below 12 GiB RAM, no automatic host registration or staging; below 8 GiB RAM, no automatic transfer streams. These are upper bounds, not allocations. Fully resident weights are not staged. Krea can look two blocks ahead if the first block has pending copies and at least half the staging budget remains. Each allocation still obeys the existing free-VRAM and source-version checks. This is budget-adaptive, not a measured latency controller.

Fresh native Krea loads on CUDA/ROCm prefer main blocks over prompt-only text fusion in equal-size residency groups; a valid explicit trace plan takes precedence. Scratch-reserve arithmetic and live eviction order remain unchanged. CPU, unsupported backends, multiple visible GPUs, explicit distributed/separate-device modes and deterministic mode keep baseline behavior. GPU-only/high-VRAM/no-VRAM modes suppress the transfer profile but retain eligible non-transfer shortcuts; FP32 modes retain memory improvements without half-precision/native INT8 experiments. Experimental features are admitted individually; unsupported graph mode returns to the ordinary automatic profile.

## Public controls

| Option | Behavior |
| --- | --- |
| `--disable-auto-performance` | Return to baseline on compatible hardware. Useful if pinned RAM, staging allocations, or numerical/kernel compatibility cause regressions. |
| `--experimental-performance` (or `balanced`) | Add bounded invariant/conditioning caches, shared INT8 row/output storage, activation-space LoRA, sampler control snapshots, guarded output/head and image postprocessing paths, and immutable Krea edit prefetch. Some may change numerical rounding. |
| `--experimental-performance packed` | Balanced plus eligible combined CPU INT8 projection transfers/GEMMs and group-owned host registration. One registration covers the entire backing allocation and is released before any member migrates; unsupported or unpinned sources fall back. |
| `--experimental-performance compiled` | Balanced plus pointwise and INT8 activation fusion, newer fused FLUX assembly/residual paths, and segmented INT8. Compiler/kernel admission remains guarded. |
| `--experimental-performance graph` | Isolated resident CFG1 FLUX/Z-Image CUDA graph experiment, not Krea. Other conflicting denoiser experiments are disabled. |
| `--cuda-allocator native\|async\|expandable` | Independent allocator selection before CUDA initialization; native leaves allocator configuration untouched. |
| `--residency-plan PATH` | Optional trace-guided equal-size residency priority. Generate using `python -m backend.residency_policy trace.json plan.json` and the same model/checkpoint. |

Individual experimental switches and the separate stream/pinning and allocator switches are removed from the parser. Remove them from existing launch scripts. Internal feature fields remain to preserve guarded call sites and focused tests. The individual legacy experiments and earlier CPU-only validation history are available in [the previous documentation](https://github.com/Ariq139/sd-webui-forge-classic/blob/3adf079063dba7264bd1bb8a4c810159d2891f9a/docs/single_gpu_performance.md).

## Validation requirements

The new Qwen3-VL intermediate-only path is restricted to the native 4B configuration, requested pre-layer hidden states, no deepstack/visual positional masks, no observable forward hooks, and no requested final-layer normalization. Krea image conditioning keeps the original path. It skips the unused tail of the encoder rather than changing quantization.

Coalesced projection registration retains the entire source owner, uses existing pin limits and overlap protection, and unregisters the entire group once before migration. No asynchronous combined-copy lifetime change is made. Independent packed staging still rejects partial-storage slices. Persistent staging across denoising steps and actual GPU-timed adaptive residency/prefetch remain future work pending hardware profiling; current buffer reuse is scoped to a forward.

Run `python -m pytest -q tests/test_performance_profile.py tests/test_projection_pinning.py tests/test_qwen_shortcut.py tests/test_residency_policy.py tests/test_weight_prefetch_pool.py tests/test_packed_projection_groups.py tests/test_single_gpu_integration.py` in the normal Forge environment. Compare the baseline opt-out, automatic mode and each experimental profile with identical checkpoint, resolution, seed, steps, CFG and LoRA settings. Record at least five warm generations, denoise and end-to-end time, peak host RAM/pinned RAM/VRAM, H2D service and exposed waits, output differences, repeated model swaps, interrupt/OOM recovery, and actual CUDA dispatch. Do not claim a speedup or production readiness without real hardware evidence across the admitted architectures/backends. In particular, validate GTX 1080 Ti (SM61), RTX 2080 (SM75), RTX 3060 Ti (SM86), RTX 4050 (SM89), larger-memory GPUs, and available non-CUDA backends; source-level capability checks and mocked tests are not GPU benchmarks.