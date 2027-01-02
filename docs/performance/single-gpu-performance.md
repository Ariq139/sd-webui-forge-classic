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

The established staging ceilings on smaller cards remain 16, 32, 64, 128 and 256 MiB at approximately 2, 4, 6, 8 and 12 GiB VRAM. At 16 GiB the ceiling is 512 MiB; above that it scales with capacity (approximately 1/32 of VRAM, rounded down to 64 MiB increments). Host RAM also bounds the ceiling: the former 64 MiB limit for 12–24 GiB RAM now increases with capacity. Host registration remains limited to 25% of RAM below 24 GiB and 45% at or above 24 GiB. Below 12 GiB RAM there is no automatic host registration or staging; below 8 GiB RAM there are no automatic transfer streams. These are ceilings, not allocations.

The stream profile preserves the established one/two-stream configuration if copy-engine capability is unavailable. Reported additional copy engines can increase the configured count when VRAM and RAM budgets permit; completed copy/compute/wait measurements activate the additional streams without replacing in-flight stream owners. Placement reserves scratch for the full configured stream count. Host pressure and device-local feature suppression remain authoritative.

Native prefetch lookahead uses completed transfer latency versus compute time and the number of remaining stages, rather than a six-stage maximum. The existing one/two pending-stage admission remains bounded by the live staging budget, activation headroom and source-version checks. Experimental completed-content staging pools use their byte budget rather than a fixed two-content limit; exact source identity, independent storage and completion-event ownership remain mandatory. Idle retention may increase with measured stalls, but is trimmed against live physical VRAM and host pressure.

Fresh native Krea loads on CUDA/ROCm prefer main blocks over prompt-only text fusion in equal-size residency groups; a valid explicit trace plan takes precedence. Scratch-reserve arithmetic and live eviction order remain unchanged. CPU, unsupported backends and deterministic mode keep baseline behavior. GPU-only/high-VRAM/no-VRAM modes suppress transfers but retain eligible non-transfer shortcuts; FP32 modes retain memory improvements without half-precision/native INT8 experiments. Multiple visible GPUs no longer disable the single-device policy. Experimental features are admitted individually.

## Shared execution admission

Denoiser, text-encoder and VAE SDPA calls use the same exact dispatch and
compact-GQA capability probe on the consumer device. Krea and Lumina share
their native compact-K/V admission without replacing the selected attention
backend or extension override. Native compact Flash and efficient attention retain their audited eligibility;
ordinary masked SDPA retains its established cuDNN route. Parallel GPU
workers use PyTorch's own dispatch without changing process-wide backend
flags. The existing bounded fallback remains available under its original
memory policy.
Explicit CK, Sage, Flash, xformers, VAE slice and model-specific mask/causal
contracts are not replaced with a universal kernel.

Optional eager CUDA attention/MLP, text-prefix, VAE strip, packed projection
and LoRA paths share actual-device capture, autocast, compiler and gradient
admission. Mixed-precision linears use the current component profile rather
than the primary denoiser's LoRA and experimental flags. Existing numerical,
shape, ABI, hook, ownership and memory checks remain authoritative. No new
performance switch is required; these are source-level consolidations, not
a measured cross-model speedup.

Transfer ownership is shared by ordinary linear staging, native denoiser
prefetch, sharded stages and VAE prefetch. Destructive placement drains
retired ordinary transfers before mutating weights or registrations;
optional transfers decline during placement. Failed completion retains
its owners and requires a process restart instead of speculative replay.
Nested placement that would invalidate an active transfer is rejected.
Ordinary allocator-only trimming remains available without retiring those
owners.

Common policy helpers are consolidated, with short imports such as
`backend.attention_policy`, `backend.performance_profile`,
`backend.memory_errors`, `backend.compute_capacity` and
`backend.transfer_ownership`. Former nested and flat module names remain
same-object aliases. No additional runtime package is required.

## Public controls

| Mode | Behavior |
| --- | --- |
| No performance arguments | Established guarded optimizations. On compatible NVIDIA SM80+ with non-FP32 inference, also admit native shared INT8 rows, projection packing, eligible activation-space LoRA, conditioning/invariant caches, Qwen batching, static sigma handling, Krea edit prefetch and Anima shared modulation. Existing model, shape, batch and memory guards remain. |
| `--experimental` | Additionally admit native stage fitting and Krea-specific streaming, resident CPU originals, Comfy-inspired deferred pinning and staging, VAE phase placement, CUDA Graph capture, Triton/pointwise/compiler fusions and the remaining experimental paths. `--experimental-performance` and `--experimental-comfy-memory` remain compatibility aliases for the same profile. |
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

Explicit allocator selection is applied before PyTorch imports. Both PyTorch
allocator environment aliases receive the same effective configuration;
duplicate backend and expandable-segment entries are replaced, while other
effective settings are preserved. With no override, inherited settings are
left alone. A caller that has already imported PyTorch must not change the
allocator backend in the same process. AIMDO retains its separate early
initialization and runtime feasibility checks.

The pinned Comfy-Kitchen 0.2.45 release retains the 0.2.44 native INT8 row,
CUTLASS, canonical packed-weight and W4A8/W6A8 projection contracts. Those
source-audited paths are again eligible under `--experimental`, including
grouped projection and small-M reuse. All device, workspace, ownership,
layout and callback guards remain. This restores admission, not a measured
GPU speedup. Unsupported newer versions still decline these paths.

## Shared memory and execution internals

Shared runtime controls use architecture-independent internal names: `adaptive_weight_residency`, `resident_weight_transfers`, and `experimental_memory_optimizations`. These are internal profile fields, not additional launch switches. The existing automatic and experimental admission rules are unchanged.

The common batch guard and activation-workspace state live in `backend/execution/workspace/batch_runtime.py`. Read-only allocation fallback and cache-error classification live under `backend/memory/recovery/`; tensor fingerprints and bounded CPU output storage live in `backend/sampling/cpu_cache.py`. Individual architectures still supply their own safe geometry, feature suppression and model-specific cache policies.

The stage-fitting planner accepts explicit eligible stage prefixes. With the experimental profile, fresh placement may improve packing for exact native models in the stage architecture registry, including non-Krea architectures. This requires immutable, unpatched native storage, no competing measured plan, and the existing callback/reference guards. Krea-specific phase feedback is retained. Cached geometry replays the same budget, scratch and candidate checks; unsupported models and existing measured plans keep their ordinary path.

### Adaptive compute and hardware admission

Projection, MLP, normalization and packed dense row tiling use estimated live workspace, output storage and activation reserves instead of fixed tile-byte or tile-count limits. Full native execution remains preferred when it fits. Alignment, legal final tiles and minimum workspace savings remain authoritative; retryable allocation failures reduce tiles without swallowing unrelated device failures. Invariant, shared INT8 and packed projection budgets retain their small-device baselines and can scale above 16 GiB of VRAM, subject to live headroom and competing transfer ownership. Optional CPU packing also respects available host memory and Windows commit headroom.

Experimental packed Triton kernels check the executing device and matching CUDA compiler target rather than an SM86/SM89 allowlist. Signed index ranges, grid geometry, accumulator range, supported formats, alignment and kernel resource requirements still apply. Existing tuned tiles remain available for their measured device class; additional devices use the generic tile and existing compilation or numerical admission where applicable.

Experimental resident stage graphs and staged-weight mirrors are enabled through component-local hardware policy, not retired switches. Contiguous native spans may grow with available graph and activation headroom rather than a two/three-stage ceiling. Only one graph pool is owned at a time, with existing source-identity, warmup, capture, replay and final-stage restrictions; staged mirrors additionally require transfer mode. The default profile does not enable these experimental graphs. New GPU architectures and workloads still require CUDA runtime, numerical and performance validation.

### Adaptive memory safeguards

The minimum inference reserve keeps the established 0.8 GiB baseline and scales with device capacity above that baseline (1/64 of VRAM), in addition to configured reserved memory. Placement and replica admission also preserve the workload's actual workspace estimate; independent replicas use their own device's reserve.

Batch safeguards consider the model's estimated activations, missing resident weights, current available memory and computation dtype. Registered native single-device denoisers can use the shared strict batch guard under pressure. Krea retains its proven smaller-device safety floor and adds workload-based admission on larger GPUs, including prompt-dependent activation estimates. Unsupported architectures, explicit memory modes and actual distributed forwards retain their existing contracts; requested image count and precision are not silently changed.

Deferred allocation-pressure eviction follows the observed deficit instead of the former 256 MiB/two-attempt ceiling. Only measured, versioned CPU-shadow-backed weights may be released at a clean sampling boundary. Previously released weights are not repeatedly selected during the same request; a failed observation requires materially increased pressure before another attempt. No in-flight transfer or committed denoiser work is replayed. VAE allocation recovery halves the failed native batch down to one image when needed, preserving completed CPU rows. Independent text/VAE placement no longer prevents native device-local OOM cleanup solely because an auxiliary component is on another GPU; actual denoiser distribution remains excluded from ordinary placement replay.

## Adaptive conditioning and VAE execution

Eligible native text-only Qwen encoders group equal-length, unweighted prompts using the current execution device's workspace budget and the model's declared context length. Recoverable allocation failures reduce the group before committing its results; completed prompt outputs remain independently owned. Native Krea text experiments additionally obey their quantized linear arithmetic limits. Divergent-prefix execution retains its audited paired algorithm; it is not generalized to arbitrary multimodal inputs, custom encoders or weighted prompts. Complete-prefix planning and candidate pairing no longer require all-pairs searches.

Optional CPU conditioning caches derive their individual retention budgets from physical RAM, available host memory and Windows commit headroom when available. Token identities and tensor payloads count against the byte budget; fixed prompt-entry and token-count ceilings no longer determine admission. Explicit cache limits remain supported. Cache identity, model revision and independent output ownership remain mandatory.

Eligible resident native 2D VAE decoders group adjacent equal-shaped tiles by live execution-device and host workspace capacity. Recoverable allocation failures shrink a group before stitching its rows, and the smaller limit is retained for the remainder of that tiling pass. Raster accumulation order and output geometry are unchanged. Optional latent staging uses live spare memory rather than a fixed 8 MiB ceiling; the existing single-frame video restriction remains. Automatic video tiling uses the actual temporal extent rather than a fixed frame-count sentinel, while explicit temporal tile sizes remain authoritative. Phase evidence can cover larger native model trees and additional stages, but outstanding timing events and per-module sampling remain bounded.

These paths retain their existing component-local feature gates, model/precision contracts and ordinary fallback paths. No additional launch arguments are required. Native CUDA execution, numerical equivalence and throughput on supported devices require hardware validation.

## Wan causal video execution

The experimental native Wan path extends the existing one-stage VAE prefetch
scope across recurrent encoder/decoder windows. A deferred encoder tail or a
recursive temporal upsample branch may revisit a stage; unused lookahead is
retired through the existing transfer owner. Native dense causal convolutions
may reuse an admitted staged weight across spatial strips and completed
transfer contents within the same VAE invocation. Streaming uses the causal
window workspace estimate; ordinary full-output decode keeps its full
geometry estimate. Other VAE architectures retain their existing admission.

Native CUDA causal feature history retains a small, live-headroom-admitted
spare-buffer pool (at most 32 MiB per clip). An old cache allocation becomes
eligible only after every overlapping spatial strip has consumed it. Reuse
requires exact shape, dtype, device and compute stream. No temporal history
is shared between clips, tiles or model revisions; the first-frame and
two-frame causal sequence is unchanged.

Wan self-attention can use the existing packed quantized QKV projection
dispatcher when its ABI, geometry, live-memory and hook contracts admit the
combined projection. Otherwise the original sequential Q/K/V path remains
authoritative. Native long-sequence SDPA retains every key and value while
bounding query workspace when a full score matrix would exceed headroom,
or after a genuine device allocation OOM. Admitted fused kernels are
preferred; explicit CK/Sage/Flash/xformers, extension overrides, masks and
causal contracts are not replaced.

Native dense and audited weight-only UMT5 equal-length, unweighted
integer-token prompts using native SDPA or basic attention can be encoded
in groups up to eight under the existing physical VRAM and
allocation-retry policy. The original per-prompt EOS/padding mask, output
zeroing, token cache and conditioning order are preserved. Weighted,
embedded, multi-section, unsupported quantized or otherwise unaudited
prompts retain the original encode path. Quantizing or custom attention backends are not
assumed to have independent per-row quantization statistics.

Dense Wan safetensors experts can use the existing metadata-first component
loader and streamed transformer parameter consumption, reducing the eager
checkpoint materialization peak. Outgoing Wan refiner experts do not publish
a warm replica immediately before full model retirement. Eligible mapped
GGUF Wan experts now retain their ordinary quantized leaf loader while
dense auxiliary safetensors are deferred by the same metadata plan.
Experts are not simultaneously retained and auxiliary components are not
assumed identical across checkpoint revisions.

## GGUF shared execution policy

GGUF CUDA binding and Triton failures use the common fatal/host/allocation
classification. Packed-row overlap retains source and destination owners
until proven completion. Device-specific format support and calibration
reuse immutable capability metadata; unsupported routes remain bounded
and retain the existing native/dequantized fallback order.

The existing prefetch and sharded-stage pools can retain exact unbaked
GGUF contents after an audited packed consumer completes. Source identity,
version, format, storage layout, device and completion event must match.
AIMDO can lease eligible CPU-backed Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q4_0/Q8_0
linear weights through the existing packed residency adapter. A dense
fallback uses private storage rather than baking borrowed mapped pages.
Unsupported codecs, callbacks, unsafe layouts and declined mappings
remain ordinary.

The shared projection dispatcher admits same-format GGUF QKV and gated
MLP groups only when their individual packed kernel family, combined
geometry and workspace fit. Combined packed operands can be reused on the
same stream in the existing request pool. Small decoded fallback weights
(up to 32 MiB, also limited by the shared cap) can use that pool when no
native packed route is admitted. Neither creates a persistent model copy;
prefetch, live workspace, source revisions and LoRA guards take priority.

Eligible weight-only GGUF UMT5 and native Qwen equal-length prompt groups
use the existing adaptive batching. Prefix replay remains dense-only.
The new admission excludes llama.cpp linear routes whose batched
activation-quantization equivalence is not established, unknown codecs,
weight callbacks and unsupported embedding contracts. No GGUF file is
requantized or converted into a different checkpoint format. These
experimental routes require target-GPU numerical and throughput validation.

## Multiple GPUs

Forge does not automatically enlist an unused GPU. `--multi-gpu` selects all visible CUDA devices by default, or an explicit comma-separated list of additional indexes. The memory-based planner selects replicas, N-device sharding, or single-device fallback; replica mode uses only as many devices as there are independent predictions and can measure adaptive CFG-1 batch allocation. Precision and quantization guards remain authoritative. See the [Multi-GPU guide](../guides/multi-gpu.md).

For each probed device, Forge derives independent denoiser, text-encoder and VAE profiles, including the corresponding component's explicit FP32 setting. Native placement and execution boundaries install request-local profiles and select the executing CUDA device without mutating launch flags. Shared linear, LoRA and transfer operations consult the scoped feature values rather than the old global booleans. Independent single-device components retain their existing guarded optimizations even when another component uses a different GPU. Actual shard/replica execution continues to admit only the conservative device-local paths. Unscoped callers and unprobed devices remain conservative.

Process-owned host pin registration and maximum stream scratch accounting remain global. For heterogeneous CUDA architectures, automatic third-party attention selection still uses PyTorch SDPA unless explicitly overridden. These global ownership and attention contracts are not changed by component-local profiling. Existing sharded CPU-stage hooks and all per-operation guards remain authoritative.

The implementation lives in `backend/performance/performance_profile.py` and `component_runtime.py`. Replica placement additionally selects a live memory-feasible subset and reserves workspace for each assigned slice instead of charging every GPU for the original batch. If the parallel path declines, ordinary sampling restores its full-workload reserve (including updated activation/conditioning bounds) before prediction. Recoverable placement failures can retry a smaller group only after replica cleanup; fatal device and uncertain CUDA completion errors cannot authorize placement replay.

Individual experimental switches and the separate stream/pinning and allocator switches are removed from the parser. Remove them from existing launch scripts. Internal feature fields remain to preserve guarded call sites and focused tests. The individual legacy experiments and earlier CPU-only validation history are available in [the previous documentation](https://github.com/Ariq139/sd-webui-forge-classic/blob/3adf079063dba7264bd1bb8a4c810159d2891f9a/docs/performance/single-gpu-performance.md).

### Video-specific memory paths

The experimental native Wan path builds rotary matrices from separable
temporal/height/width coordinates rather than evaluating identical
trigonometry for every video token. The original coordinate precision and
dense attention-facing layout are preserved. Per-frame modulation broadcasts
over spatial token groups instead of allocating repeated scale/shift/gate
tensors. Ordinary scalar modulation and unsupported shapes retain the
original arithmetic.

Eligible latent-only I2V requests reuse the CPU endpoint conditioning's
device transfer within the existing sampling-revision invariant budget.
The CPU source is versioned and weakly tracked; changed or unsupported
sources and insufficient workspace retain the ordinary transfer path.
No endpoint copy is kept across requests or model revisions. Native streamed
VAE decoding can transfer the existing FP16/BF16 chunk to CPU before
FP32 normalization using the existing host-tile transfer policy. These
changes do not lower precision, change frame counts, approximate attention,
or modify the separate LTX path. Actual speed and peak-memory improvements
depend on the workload and device; GPU validation is required.

Wan uses the shared Forge loader, pressure budgets, adaptive placement, and
eligible AIMDO weight consumers. Its UMT5 encoder can keep an audited embedding
table on CPU and gather only requested token rows. The dedicated Video page
creates one prompt/seed stream for a clip and does not duplicate the first
image across the frame count. Endpoint masks are compact temporal values;
eligible native Wan VAEs encode first/last/neutral frames as causal windows.
This preserves the actual encoded neutral frames and causal feature history,
rather than substituting zero latent frames. Unsupported and explicitly tiled
VAEs use the existing path.

Under the experimental memory profile, eligible multi-frame native Wan
decoders release each decoded temporal chunk after CPU transfer. Dedicated
video requests that do not retain individual frames or require image callbacks
can send those chunks directly to the atomic movie writer. Allocation failure
unwinds the causal history before the existing tiled VAE recovery. Latent-only
I2V can use the native text/geometry invariant and resident-block graph paths
when its exact geometry, native model and sampler guards pass. Shared
activation quantization and compatible packed cross-attention projections
remain subject to the normal quantization and hook guards.

LTX uses a separate Diffusers owner. Automatic CPU offload considers local
checkpoint metadata, live physical VRAM, temporal/spatial workspace and host
pressure; explicit offload choices are respected on the first attempt.
A confirmed CUDA allocation retry can select stricter existing offload,
enable VAE tiling and disable compilation without changing resolution,
frames, dtype or seed. Host exhaustion and fatal CUDA context errors are
not replayed as ordinary CUDA allocation failures. Quantized and two-stage
workflows retain their existing offload compatibility constraints.
LTX prompt-cache and latent-upsampler retention use live host/commit
headroom; streamed group transfers reduce speculative pinning under pressure.
With compilation explicitly enabled, an eligible fully resident native
transformer can use the compiler's static-shape reduce-overhead mode;
Inductor decides whether CUDA graph capture is supported.

Direct Forge AIMDO leases and Forge packed-weight kernels are **not** installed
into arbitrary Diffusers/Accelerate modules: those modules do not implement
the audited ModelPatcher lease and transfer ownership contract. LTX continues
to use its native checkpoint quantization/NF4 and offload hooks. Its VAE
decoding remains Diffusers-owned; supported RGB/audio export streams conversion
and encoding without allocating a second full uint8 clip. These paths require
GPU parity and performance validation on the respective models and devices.

## Model capability boundaries

Shared processing uses the loaded engine's sampling geometry, frame lattice,
generation modes, independent clip batching, pixel-space initialization and
still-image gallery contract. A temporal VAE is not a declaration that a
model produces video. Krea's audited still-image gallery path remains
separate from its microbatch path; PiD owns its pixel-space initialization.
Legacy `is_wan`, `dynamic_args.wan` and `dynamic_args.pid` remain available
for extensions. The native loader publishes these legacy flags from the
matched engine, not a checkpoint repository-name substring.

The VAE wrapper accepts an optional `VAEGeometry` describing latent rank,
channels, scale/index formulas, workspace estimates and dtype support.
Existing constructor keywords translate to the original geometry. Native
phase residency, resumable encode, single-frame convolution and streamed
decode still require the audited VAE implementation and method contracts.

The Video UI, legacy controls, progressive workflow and agent tools use a
common frame/FPS/resolution/endpoint profile. Pipeline directory validation,
model selection, decoder controls and native lifecycle use the native
pipeline registry. Existing Wan/LTX adapters remain distinct; registering
a new profile alone does not authorize a new generation or continuation
implementation. Models with different temporal lattices or packed
audio/video latents must supply their own geometry and request adapter.

The existing stage registry centralizes exact native eligibility for
conditioning casts, full-area CFG, invariant caches, parallel batches and
specialized workspace estimates. Text batching and placement likewise
share exact encoder identity checks and unweighted-token admission.
Original numerical, hook, ABI, source revision and memory safeguards are
not relaxed by this refactor. No new model or measured speedup is implied.
