# Experimental single-GPU performance batch

Scope: native Anima, FLUX.1 / FLUX.2 Klein, Z-Image / Lumina, Krea. Intended for a single RTX 3060 Ti (8 GiB); no multi-GPU scheduling changes. The flags are disabled by default (except the pre-existing opt-in activation-space LoRA flag, whose supported paths are extended). Not a measured GPU speedup or a merge-ready performance guarantee.

| Launch flag | Behavior |
| --- | --- |
| `--invariant-cache-mib 32` | Sampling-scoped Anima position/cross-KV, FLUX text projection and RoPE, Z-Image text/refiner/RoPE, converted online LoRA adapters. Conservative admission and revision/group/version guards. |
| `--activation-space-lora` | Eligible online LoRA adapters preserve packed GGUF base execution; fallback computes the base once plus the activation delta. |
| `--shared-activation-quantization` | Reuse dynamic INT8 row quantization for compatible unrotated weights on the pinned comfy-kitchen 0.2.40 eager backend. Native and Triton kernels keep their existing path. |
| `--weight-prefetch-mib 64` | Stage pinned ordinary weights or original packed GGUF bytes one block ahead on an independent stream, with event readiness and a bounded two-block window. |
| `--fused-denoiser-pointwise` | Optional torch.compile for pure modulation, compatible resident LayerNorm/RMSNorm+modulation, and gated MLP expressions. Eager fallback for compiler rejection. Krea's existing fused RMSNorm is retained. |
| `--native-lumina-gqa` | Avoid explicit K/V expansion where unmasked PyTorch flash SDPA supports native GQA; otherwise retain expansion. |
| `--direct-full-area-cfg` | Avoid unit-weight full-image accumulators for one cond/uncond pair and redundant standard CFG1 condition copies on audited native model paths. |
| `--vae-direct-pixels` | Full native VAE float32 pixels without the latent-dtype round trip. Slight rounding differences are intentional. |
| `--fast-image-postprocess` | Convert CHW float pixels directly to contiguous HWC uint8, avoiding an image-sized floating scratch buffer. |

### Validation and limitations

Run from the full Forge checkout in its normal Python environment:

```bash
python -m pytest -q tests/test_invariant_cache.py tests/test_cache_batch_review.py tests/test_single_gpu_helpers.py tests/test_single_gpu_integration.py tests/test_shared_int8_rows.py tests/test_quant_execution_review.py tests/test_image_output_review.py tests/test_cfg_allocations.py tests/test_performance_optimizations.py tests/test_gguf_fastpath.py tests/test_krea_cache.py tests/test_sampling_condition_cache.py tests/test_vae_allocation_paths.py tests/test_vae_device_routing.py
```

The development environment was CPU-only and did not have a complete Forge checkout. The final isolated CPU review reran the invariant cache, INT8 rowwise arithmetic, compiler fallback and image-output tests: 26 passed and 2 skipped. Exact helper-file blob hashes were verified. Earlier batches separately tested prefetch event accounting with mocked CUDA streams. The full application integration tests, real dependency equivalence, CUDA tests, and RTX 3060 Ti benchmarks remain unexecuted. The preview latent remains a detached clone because interruption recovery and asynchronous preview consumers require an immutable snapshot; it is now separately profiled. Mixed-precision tensor-subclass offload weights that are not pinned ordinary parameters or original packed GGUF bytes retain the existing transfer path. Unknown wrappers, masks, patched model paths, unsupported layouts and compiler failures are not evidence of fast-path coverage. Generation-scoped prompt caches exclude online weight wrappers; converted standard adapters can still use the separate bounded cast cache. Nunchaku-specific kernels and non-native VAE paths are not claimed to be accelerated.

Start by enabling one flag at a time on one visible GPU (`--gpu-device-id 0` for the correct physical device). Compare identical prompt, seed, sampler, resolution, steps, batch and precision, warm up the compiler separately, then record at least five warm generations. Record denoise time, end-to-end time, peak allocated/reserved VRAM, H2D transfer waits, per-step output differences, OOM/interrupt recovery, and whether the intended profiling regions actually execute. Reject a flag that does not help the measured workload or materially changes output beyond the intended numerical tolerance. Keep the draft unmerged until the RTX 3060 Ti validation is completed.

Final audit notes: native CFG condition reuse checks the diffusion module (not the KModel wrapper's training flag) and rejects custom fields and hooks. Direct pixels require the original native VAE and decode methods and exclude interrupted/skipped output. New invariant caching requires an exact supported native model class; inherited Nunchaku Z-Image models do not enter native block prefetch. All new optimizations remain experimental. The original sampling path remains authoritative for unsupported layouts, regions, masks, custom conditions, decoder overrides and extension hooks. Do not interpret these guards as a claim of complete runtime coverage or an observed speedup. Separate profiling of the retained preview snapshot does not accelerate it. Packed GGUF prefetch requires actually pinned original bytes, and ordinary mixed-precision tensor-subclass storage remains excluded.

## Z-Image / FLUX.1 / FLUX.2 Klein follow-up

The new opt-in flags below are experiments for one RTX 3060 Ti 8 GiB, not measured speedups. Existing flags and fallback behavior are retained.

| Flag | Added path |
| --- | --- |
| `--native-token-assembly` | Z-Image no-op pad elimination, broadcast pad/position assembly, batched uniform unpatchify. |
| `--static-sigma-control` | Versioned schedule snapshots for DPM++ 2M, LCM, Euler churn and rectified-flow Euler ancestral control flow; GPU arithmetic is retained. |
| `--qwen-intermediate-only` | Native Qwen3 4B/8B stops after required hidden states; no final output is consumed by these conditioning engines. |
| `--qwen-batched-prompts` | Two equal-length, single-section unweighted prompts, only for resident native encoder with conservative VRAM headroom. |
| `--flux-fused-qk-rope` | Eligible native CUDA/Triton RMSNorm+rotary in FLUX double/single streams. |
| `--native-int8-mlp-activation` | Pinned Comfy-Kitchen 0.2.40 CUDA ConvRot activation producer; packed GELU/SiLU in native FLUX and BF16 paired activation in ZIT/YakMLP. |
| `--fused-flux-residual` | In-place gated residual multiply/add for matching dtype and nonsegmented modulation. |
| `--flux-reference-cache` | Requires invariant cache budget; versioned reference transfer/patchification and eligible resident dense image projection, plus reference-layout RoPE. |
| `--target-only-output-head` | Dense, tokenwise native FLUX reference and ZIT caption/padding head trimming. |
| `--assembled-condition-cache` | Requires invariant cache and direct full-area CFG flags; reuse eligible assembled native conditioning. |
| `--pin-quantized-weights` | Requires existing shared-memory pinning; register original full-storage packed GGUF bytes, retain registration owner, unregister before model migration. |

The CFG schedule allowlist now permits ordinary `sampling_sigmas` metadata. Uncached Nunchaku FLUX no longer reads a timestep scalar unnecessarily. Both are source-level fixes. Existing prefetch now allows a large eligible allocation to occupy the remaining byte budget; in-flight allocations still count. CPU helper tests cover layer selection conventions, schedule metadata, uniform unpatchify, snapshot mutation and reference identity/version. Full Forge integration and GPU tests remain required. Run `python -m pytest -q tests/test_additional_static_paths.py tests/test_qwen_shortcut.py tests/test_single_gpu_integration.py` in the real installation.

Deferred hardware work: load-time packed INT8 gate/up weight packing with zero duplicate permanent storage; general quantized tensor-subclass pin/stage reconstruction; single-stream segmented activation quantization and producer QKV destinations; cross-step Nunchaku packed rotary caching; full CUDA Graph replay; full assembled conditioning reconstruction and predictor coefficient precomputation. These require real layout/kernel/lifetime validation and are not represented as completed. Native ZIT already has RMS+RoPE and Nunchaku already packs gate/up; no redundant implementation. Existing outer WebUI prompt conditioning cache remains authoritative; no additional cross-job text cache. Reference projection and head trimming, fused RMS/rotary and native INT8 producer may change numerical rounding. Custom extension mutation via untracked tensor storage is not supported by snapshot reuse. Test each flag independently and record actual kernel dispatch, output tolerance, VRAM, host pinning and timing before merging.


## Follow-up review of PR #1

- `--nunchaku-rope-cache` uses the existing sampling invariant budget for native Nunchaku Z-Image packed rotary views; per-forward packing now retains source views and distinguishes layout/version instead of only pointer and shape. Exact native type, geometry and hook guards remain required.
- `--conditioning-reconstruction-cache` retains at most one native reconstructed conditioning entry, up to 32 MiB with conservative CUDA headroom; version/storage-aware schedule signatures invalidate changed sources. Inference-mode entries still depend on the native read-only schedule contract. Custom conditioning and extension paths are excluded.
- `--static-sigma-control` also reuses fixed log/logit transforms for eligible DPM++ solvers. Intermediate solver sigmas and original GPU arithmetic remain authoritative.
- Prefetch snapshots retain actual source storage, reject pointer/layout/quantized-metadata changes, and hold partial-copy owners until cleanup. Earlier INT8 data and scale registration/staging is restricted to the pinned layout. Native FLUX passes optimization-only arguments only to its unchanged implementation.
- Remaining: resident CUDA Graph replay, zero-duplicate load-time INT8 gate/up packing, segmented quantization, direct QKV output-buffer producers, additional quantized layouts beyond supported GGUF and weight-only INT8, and broader dynamic predictor coefficient reuse. They require full runtime/kernel/lifetime validation.

Focused local CPU regression suite: 43 passed, 3 skipped (two CUDA cases and one pinned dependency case). This is not the full Forge test suite. Helper/test blob hashes were checked against the tested files. CUDA model generation, actual kernel dispatch, memory transfers, performance and numerical equivalence remain unverified; keep the PR draft until those checks are complete.


## Expanded packed-weight staging

The existing opt-in `--pin-quantized-weights` and `--weight-prefetch-mib` now admit compatible Comfy-Kitchen 0.2.40 FP8 E4M3/E5M2, AWQ W4A16, ConvRot W4A4, and canonical (non-MMA-interleaved) W4A8/W6A8 layouts. Packed data, scales, zeros, and optional correction/codebook tensors move together. Exact parameter classes, shape/dtype, full independent CPU storage, version counters and metadata are checked; unknown layouts and transposed or partial-storage weights fall back. Pinning owns detached storage aliases, and all prefetched fields remain charged to the existing byte budget. The checkpoint format and normal linear dispatch are unchanged. This is a transfer optimization, not native FP8 compute on Ampere.

Focused CPU helper suite: 52 passed, 9 skipped. Nine additional storage-contract tests use simulated parameter wrappers; six actual pinned-dependency cases are skipped because Comfy-Kitchen is unavailable locally. Existing CUDA tests remain skipped. Helper/test bytes were checked against Git blobs. Full Forge integration, pinned DMA and RTX 3060 Ti timings remain unverified. Load-time INT8 gate/up coalescing, segmented activation kernels, direct shared QKV output producers, and resident CUDA Graph capture remain pending: the independent module load/unload and LoRA ownership contracts cannot safely be bypassed by retaining duplicate packed weights or using untested CUDA buffer views. MMA-interleaved grouped weights, MXFP8 and NVFP4 remain on their original transfer path.


## Packed staging review and native CUDA row reuse

The preceding packed-storage change was rechecked against Comfy-Kitchen 0.2.40 and the isolated helper suite. Exact wrapper identity now precedes attribute access; INT8 reconstruction uses captured metadata rather than rereading mutable source parameters. The supported packed layouts and original transfer fallbacks are unchanged.

The experimental `--native-shared-int8-rows` flag requires `--shared-activation-quantization`. In an audited read-only mixed-precision projection group, it reuses unrotated or eligible fused ConvRot-256 INT8 activation rows and scales with the existing pinned CUDA CUTLASS epilogue. SM86 only; 32 MiB total per group; stream, rotation mode, source storage and version separate cache entries. Backend choice, layout, dtype, alignment and native kernel eligibility are checked; small GEMV, unsupported and declined CUTLASS paths fall back. A declined kernel drops its cached rows. No new permanent weight allocation or change to named parameters/checkpoints; no custom compiled CUDA kernel. This is not load-time gate/up packing or direct shared QKV output production.

Local isolated helper suite: 57 passed, 11 skipped. New tests cover cache policy, wrapper rejection, and mocked native producer/epilogue dispatch and decline handling. Two new actual SM86 parity tests are unexecuted; six earlier pinned dependency cases and three earlier CUDA/dependency cases remain skipped. Actual CUDA kernel execution, full model integration, DMA and performance remain unverified. The new route calls version-pinned private dependency functions and must remain opt-in until hardware verification. Remaining implementation work: zero-duplicate load-time gate/up packing, segmented activation quantization, direct shared QKV output producers, resident CUDA Graph replay, and other unadmitted storage layouts.


## Remaining optimization experiments

| Flag | Scope and trade-off |
| --- | --- |
| `--shared-qkv-output` | Requires both shared-activation-quantization and native-shared-int8-rows. Eligible native SM86 CUTLASS Q/K/V(/gate) projections write disjoint contiguous destinations within one at-most-32-MiB allocation. This is shared storage, not a single fused QKV GEMM. |
| `--pack-int8-gate-up` | Coalesce two eligible offloaded CPU INT8 gate/up matrices at load into adjacent row views, preserving parameter names and separate scales; one transient GPU packed transfer/GEMM. Native ZIT, Krea and YakMLP; no persistent duplicate GPU weights. Incompatible with quantized pinning; patched, tied, already pinned, and unsupported weights fall back. |
| `--segmented-int8-linear` | Optional Triton producer for native FLUX/Klein single-stream attention + activated MLP segments; one unrotated per-row INT8 scale and packed output without floating-point cat. Resident, contiguous, eligible SM86 INT8 only; ConvRot, other layouts and offloaded weights keep the original path. |
| `--resident-denoiser-graph-mib 512` | Experimental single-job, single-slot native resident FLUX/Klein or ZIT CFG1 replay. Requires direct-full-area-cfg, PyTorch SDPA, exact supported models/conditions and resident versioned dense or INT8 weights. Warmup, input/weight fingerprints, weak owners, stream ordering, copied inputs and cloned outputs. Shape/model change or ineligibility releases and disables the slot. Other denoiser experiments are incompatible initially. The number is an admission/retention target, not a hard cap on CUDA capture allocation. Capture/device failures propagate. |

Local CPU helper suite: 66 passed, 15 skipped. The three shared-storage tests, two segmented arithmetic cases and four graph signature/ownership tests passed. Tests requiring pinned Comfy-Kitchen, Triton or CUDA are not executed here. The actual CUDA kernels, complete Forge integration, graph capture, numeric parity and RTX 3060 Ti latency/VRAM are not verified. There is no demonstrated speedup yet. Run these flags individually; do not enable quantized pinning with gate/up packing or combine graph replay with the other denoiser experiments. Broader ConvRot segmented kernels, resident GPU weight coalescing, graph replay for Krea/Anima/Nunchaku and true fused QKV GEMM remain outside these narrowly implemented paths.


## PR #1 compatibility and memory-budget review fixes

- Anima retains legacy preparation/position-embedder call signatures for overrides and ordinary paths. Lumina reads native rotary geometry only when the original EmbedND path is eligible; custom rotary providers retain eager execution.
- Instance-level forward overrides disqualify bypass/caching dependencies; FLUX sequential MLP dispatch also checks original container and activation method identities. Pointwise norm and SiLU shortcuts reject instance overrides. Lumina also verifies the original gating method before native MLP fusion.
- Ordinary conditioning-device cache keys accept additional exact, versioned tensor fields without admitting them to the native reconstruction cache. Unknown tensor subclasses, unversioned custom fields and unsupported containers still decline safely; native read-only inference tensors retain their existing semantic contract.
- Shared activation storage is limited to 32 MiB across eager, quantized-input and native row caches per projection group. Retained backing storage and scale storage count, including entries from earlier versions. Eager and native admission check CUDA headroom; rejected paths use ordinary quantization/dispatch. Native retention also accounts for actual backing storage. Shared output destinations retain their separate existing budget.

Added CPU/helper and full-environment compatibility regressions. These changes do not demonstrate GPU speedups or full-model parity. Existing pinned-registration overlap protection is retained pending profiling rather than weakening ownership checks. Keep the PR draft until full Forge and actual SM86 tests pass.


## Additional single-GPU performance follow-up

- Krea text caching accepts normal sampling_sigmas metadata. Native CFG1 can use its own cache without the invariant-cache flag; immutable native reference editing may reuse prompt-only fusion when krea-reference-cache is enabled. Cache accounting charges backing storage and checks CUDA headroom.
- Host registration overlap checks use a sorted interval index; mutations are serialized with actual registration/unregistration. Lookup is logarithmic, insertion/deletion still move list entries. No overlap protection removed.
- The existing static-sigma-control flag batches DPM++ 2M fixed coefficients; changed tensor version/storage or unsupported inference tensors refresh or fall back. Original arithmetic order and callback order are preserved; GPU vector/scalar rounding still needs measurement.
- The existing fused-denoiser-pointwise flag now permits Anima's dtype-converting gated residual expression to compile, retaining out-of-place accumulation and ordinary eager fallback.
- Generalized CPU INT8 coalescing to ordered unequal-width projection groups, preserving the existing pair APIs and rejecting partial/aliased/pinned storage. This helper alone does not implement fused QKV dispatch.

Run python -m pytest -q tests/test_next_performance_helpers.py tests/test_krea_cache.py tests/test_single_gpu_integration.py in the full installation. The isolated helper tests cover interval lookup against a linear oracle, DPM coefficients, storage rebinding and group coalescing. Real GPU kernel parity, complete integration and throughput remain unverified. Keep draft.


### Packed attention projection groups

New flag: --pack-int8-qkv. Uses load-time CPU INT8 row coalescing for native Anima self-QKV/cross-KV and Krea QKV+gate, including unequal GQA widths. Preserves separate named parameters and scales; one transient combined transfer and CUTLASS GEMM only for eligible pinned-dependency SM86 weight-only INT8. Each individual and combined shape must select the audited CUDA route; contiguous output copies preserve the existing RoPE/attention contract. Incompatible with quantized pinning; tied, patched, partial-storage, unsupported or non-coalesced weights fall back. Runtime checks also reject replaced mixed-precision class forward methods. No permanent duplicate GPU weight. Real GPU tests in tests/test_packed_projection_groups.py are unexecuted here; contiguous output copies and larger GEMM shape may offset benefits. Do not claim a measured speedup.

The sampler's CPU control snapshots and reference signatures also include source storage identity. Anima residual conversion preserves the original block-entry cast dtype even when optional position additions promote the residual. The preceding isolated helper suite actually ran: 6 passed, exact helper/test blob hashes verified. Full-environment Krea, model, CUDA and integration tests remain pending.


### FLUX attention assembly experiment

--fused-flux-attention-assembly replaces the three text/image Q/K/V concatenations in native FLUX double-stream blocks with one optional SM86 Triton launch into disjoint contiguous planes. It accepts strided FP16/BF16 input views, is capped at 128 MiB output with conservative CUDA headroom, rejects unknown options/hooks, and falls back for unsupported shapes/compiler rejection/speculative allocation OOM. Existing Q/K normalization, RoPE and attention dispatch are unchanged; this is a copy-launch experiment, not fused attention math. Peak allocation order differs from the original sequential cats, so actual memory and performance must be measured. Local isolated helper tests: 7 passed, 2 CUDA tests skipped (includes prior 6 tests). Triton compilation and execution were not tested locally.


### Completed staging-buffer reuse

--reuse-prefetch-buffers requires a nonzero --weight-prefetch-mib. Retain at most one matching idle buffer group per shape/dtype within the same existing byte budget and forward scope. A copy-completion event must finish for an unused allocation; an explicitly acknowledged original dense Forge Linear consumer additionally requires its compute-completion event. Arbitrary consumed packed wrappers, unacknowledged consumers and custom forwards are never recycled. Idle buffers are charged and evicted before new allocation; closing clears the pool and retains the original transfer-owner fencing. Native FLUX may bridge its double/single block scopes and stage the first single block while the final double block computes. This does not persist GPU weights or change model residency policy. CPU pool admission/alias/budget tests passed (combined isolated suite: 9 passed, 2 CUDA tests skipped); the mocked retirement-event test also passed in the isolated harness. Actual CUDA H2D/reuse/interrupt behavior still requires full integration validation. Adaptive residency ordering remains deferred until actual transfer/compute profiles identify a beneficial policy.


### Residency evidence and verification

The existing WebUI CPU/CUDA profiler now emits nested per-module ranges for weight preparation/transfer, prefetch copies and waits, and native dense/mixed-precision linear compute. Original aggregate ranges are preserved. Module paths are registered only during profiling and cleared on exit; no model ownership is retained. Capture the Chrome trace with CPU and CUDA activities and compare exposed H2D waits, reuse counts and actual kernel timelines by module before changing the load/unload ranking. Host duration is not a substitute for GPU transfer duration. Model residency ranking remains unchanged, because the existing offload scratch reserve depends on size-sorted placement and no real RTX 3060 Ti trace is available.

Final isolated follow-up regression run: 17 passed, 8 skipped, one PyTorch profiler warning. CPU PyTorch 2.10.0; command python -m pytest -q tests in the isolated helper checkout with only backend.args stubbed. The staged helper sources/test files were checked against the Git blobs; tests requiring CUDA (six packed attention cases and two assembly cases) were collected and skipped. The full Forge installation, pinned Comfy-Kitchen and CUDA hardware are unavailable. This is not a full PR test suite or a speedup measurement.

Reproduce the new regression subset in a real installation:

```bash
python -m pytest -q tests/test_next_performance_helpers.py tests/test_next_cache_residual.py tests/test_flux_attention_assembly.py tests/test_staging_buffer_pool.py tests/test_weight_prefetch_pool.py tests/test_residency_profile.py tests/test_packed_projection_groups.py
```

Profile/benchmark each flag independently before combining them: --pack-int8-qkv, --fused-flux-attention-assembly, --weight-prefetch-mib 64 --reuse-prefetch-buffers, --static-sigma-control and --fused-denoiser-pointwise. Krea cache and host registration corrections use their existing scopes. Compare against the same commit with experiment flags disabled, including model loads, denoising, peak VRAM, LoRA, interrupt and OOM recovery. Full adaptive residency, packed-consumer recycling and fused QK normalization/RoPE into assembly are not implemented by this batch.


### Native INT8 packed staging reuse

The existing --reuse-prefetch-buffers path can now recycle consumed TensorWiseINT8Layout raw/scale allocations when the pinned native shared-row CUTLASS path succeeds. Requires --pin-quantized-weights --shared-activation-quantization --native-shared-int8-rows and a nonzero prefetch budget. The original mixed-precision methods, exact staged storage, matching compute stream and completed retirement event are mandatory. Rebuilt/cast allocations and unsuccessful native dispatches decline. GGUF, other quantization formats and arbitrary external consumers remain excluded. The isolated prefetch pool tests ran on CPU (2 passed); real CUDA reuse and parity are unverified.


### Trace-guided equal-size residency priority

Opt-in --residency-plan path/to/plan.json. Capture a representative run of the same checkpoint and workload with both CPU and CUDA profiler activities, ideally with all candidate tie-group weights offloaded. Generate a plan using python -m backend.residency_policy trace.json plan.json (gzip traces are also supported; existing output files are not overwritten). Only unique GPU HtoD memcpy correlations matched to named CPU transfer ranges contribute. GPU copy-engine service time is not necessarily exposed stall time. The trace must contain one model structural signature; structure matching is not a checkpoint hash, so the same model and quantization are the user's responsibility. A fresh native single-GPU unpatched load can prioritize the greater observed GPU-copy cost within fully measured groups with identical resident and offload sizes. At least two correlated copies per member are required. Unmeasured/ambiguous groups, resident models, mismatched plans, LoRAs, full loading, and multi-GPU retain original placement. Size order and scratch reserve formula remain unchanged; eviction is unchanged. This is an offline profile-guided experiment, not online adaptive migration or a proven performance improvement. Three CPU policy tests and two CPU profiler tests passed locally; the trace join fixtures are synthetic, not GPU measurements. Real Kineto trace ingestion and model loading on the target machine still need verification.


### Experimental combined FLUX RMSNorm/RoPE/assembly

--fused-flux-rms-rope-assembly adds a tiled one-launch SM86 Triton producer of final joint QKV. It normalizes raw text/image Q and K in FP32, casts to the original projection dtype before adjacent-pair rotary, and copies V directly; the reference arithmetic was checked against Comfy-Kitchen v0.2.40 eager rope.py. It preserves separate norm weights and epsilons, broadcast or per-batch FP32 matrices, and rejects unsupported widths/strides/dtypes, hooks, custom methods, extra options, low headroom and segmented modulation. Native image normalization is delayed only for admitted blocks; a declined allocation or compilation uses the original normalization/attention path. This flag is independent of plain copy assembly and declines when --flux-fused-qk-rope is enabled. Different reduction order can change rounding. Four CPU geometry/reference tests passed, four CUDA parity tests skipped. The Triton kernel was syntax-checked as Python only; Triton, CUDA, pinned Comfy-Kitchen and full-model runtime are unavailable locally. Benchmark against both existing FLUX paths before retaining this experiment.
