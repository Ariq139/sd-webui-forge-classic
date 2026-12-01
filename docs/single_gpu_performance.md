# Single-GPU performance profiles

## Default

No launch arguments are needed on a single CUDA SM86 GPU (6–12 GiB VRAM, at least 24 GiB physical RAM). The profile is resolved after device selection, before stream and host-pinning globals initialize. CPU, unsupported hardware, explicit multi-GPU modes, deterministic/FP32, GPU-only, high-VRAM and no-VRAM modes keep baseline behavior. The existing pin limits, RAM pressure and native operation eligibility checks still apply.

The automatic profile uses two asynchronous transfer streams, packed-weight and ordinary host pinning, a bounded 128 MiB staging budget, completed-buffer reuse, guarded native GQA/CFG and Qwen intermediate output shortcuts. Krea can look two blocks ahead if the first block has pending copies and at least half the staging budget remains. Each additional staging allocation still obeys the existing free-VRAM and source-version checks. This is budget-adaptive, not a measured latency controller. Fresh native Krea loads prefer main blocks over prompt-only text fusion in equal-size residency groups; an optional valid trace plan takes precedence. The scratch-reserve calculation and live eviction order remain unchanged.

## Public controls

| Option | Behavior |
| --- | --- |
| `--disable-auto-performance` | Return to baseline on the target hardware. Useful if pinned RAM, staging allocations, or numerical/kernel compatibility cause regressions. |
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

Run `python -m pytest -q tests/test_performance_profile.py tests/test_projection_pinning.py tests/test_qwen_shortcut.py tests/test_residency_policy.py tests/test_weight_prefetch_pool.py tests/test_packed_projection_groups.py tests/test_single_gpu_integration.py` in the normal Forge environment. Compare the baseline opt-out, automatic mode and each experimental profile with identical checkpoint, resolution, seed, steps, CFG and LoRA settings. Record at least five warm generations, denoise and end-to-end time, peak host RAM/pinned RAM/VRAM, H2D service and exposed waits, output differences, repeated model swaps, interrupt/OOM recovery, and actual CUDA dispatch. Do not claim a speedup or production readiness without SM86 CUDA evidence.