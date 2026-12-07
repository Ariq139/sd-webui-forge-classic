# Automatic memory safeguards

The automatic single-CUDA profile now includes bounded memory paths independently of the experimental performance toggle. The existing disable-auto-performance switch disables the automatic admission policy. No model quantization, precision, image size, or requested image count is silently reduced.

- Supported packed embedding formats gather the required rows. Eligible GGUF linear layers can use bounded dequantization and retry allocation OOMs with smaller tiles.
- On constrained hosts, available physical RAM and Windows commit headroom govern transfer concurrency, prefetch budgets and new pinned-memory registrations. At safe model placement boundaries, critical pressure can release idle registrations after synchronizing outstanding transfers. Re-registration occurs on subsequent eligible placement.
- Owned checkpoint dictionaries are consumed by subtree where the loader contract permits it. This reduces concurrent source and destination tensor lifetime; audited dense safetensors paths can additionally defer file reads until module construction. Original offloaded GGUF data can remain packed until required.
- Inactive eligible text encoder storage can become file-backed under critical host pressure. Temporary backing is private, bounded to 12 GiB with at least 2 GiB of free disk headroom, and preserves tied storage. File backing makes pages reclaimable; it does not guarantee an immediate reduction in resident RAM. Disk latency can increase.
- Standard eligible 2D LoRA merges can bound their dense intermediate tiles. Unsupported adapter layouts, callbacks and mutation-sensitive cases keep their original paths.
- Adaptive VAE OOM retries shrink legal tiles and reuse output accumulation buffers; the output dimensions are unchanged.
- Eligible finite native txt2img jobs keep already-saved PNGs as file references rather than decoded images. Unsaved and auxiliary images remain intact. Admission excludes overwrite settings, explicit grid requirements, extension callbacks and custom gallery truncation. Missing or changed files produce a partial-result warning.
- Eligible native txt2img batches on small CUDA GPUs may split into smaller batches when the existing memory estimate requires it. Selected scripts, batch-observing hooks, retained latent/pixel requirements and unsupported models keep their original batch contract. Batch shape and tiled arithmetic can alter floating-point rounding.

These are guarded optimizations, not an OOM-free guarantee. Test cold model loading, sustained generation, model changes, VAE retries, host commit pressure, and result recovery on real 6 GiB VRAM / 16 GiB RAM hardware before merging. The full application and Windows/CUDA integration are not established by CPU helper tests.


## Re-audit corrections

- Q8_0 fallback decodes signed bytes; the new tests use known negative codes rather than comparing a decoder with itself.
- GGUF bounded execution can stage CPU packed row slices directly. Transfer and dense/native GEMM failures share an OOM boundary; a failed initial tile attempt retries fewer rows. The packed fast path is preferred where it fits.
- Automatic CPU embedding gathering includes the validated INT4 metadata layouts without requiring the three resident/experimental switches. The single automatic embedding setting can disable this policy; existing explicit experimental switches retain their previous meaning.
- VAE retry records the fitted geometry before execution and also adapts forced tiled decode/encode under automatic policy.
- Inactive audited bundled callbacks (including ControlNet and LoRA scheduling) no longer block ordinary native jobs. Unknown and active extensions remain conservative.
- Numbered RGB PNG saves can compact on successful atomic no-clobber publication. Unsupported filesystems and collisions keep decoded pixels; earlier retained samples are materialized before an in-job overwrite. A retained-gallery job uses synchronous saving. Recovery still reports missing or externally changed files.
- Optional pin reclamation continues after recoverable unregister refusals, retaining the original owners and suspending further registrations until all outstanding pins are released. Device errors still propagate.

## Faster memory paths

- The native Qwen text-only encoder can use implicit causal attention under the existing unpadded-input and CUDA capability guards. Selected Qwen/Krea hidden states can be assembled directly; Klein avoids re-stacking the same three layer slices in automatic mode.
- Compatible staging allocations may persist across denoising steps. Equal element counts and dtypes can reuse full storage across shapes. Runtime budgets trim idle buffers. Larger partial allocations and unknown consumers are not recycled by this pool. Eligible ordinary transfers have a separate experimental request pool.
- Residency evidence values exposed compute-stream waits over copy service time. Measured swaps replay the existing resident/scratch ceilings. Evidence remains model/device/revision keyed; unknown resident weights are not evicted speculatively, and live migrations are not performed.
- Audited native Krea/Lumina attention prefers Flash GQA, then eligible native efficient GQA, then group-wise attention under severe replication pressure. An experimental pressure-dependent masked fallback is available for audited mask geometry; other unsupported cases keep their original paths. Group-wise execution is a memory fallback, not an assured speedup.
- Supported all-safetensors checkpoints can be planned from metadata and small real detection tensors. Components are materialized only as they are constructed. Windows keeps pread; unsupported source formats and metadata transformations retain the eager path. Audited dense components now support module-level materialization, including safetensors descriptors in mixed GGUF/safetensors plans. The GGUF reader and unsupported or quantized components remain eager.
- Fused GGUF packed GEMM (including new Q4_0/Q8_0 routes), small packed GEMM tiles and two-slot asynchronous pinned-CPU transfers remain under experimental performance until GPU validation. The tile pipeline waits for consumer completion before reuse, and allocation retries retain the blocking path.
- Eligible SiLU gates and native RMSNorm residuals reuse disposable outputs without intentionally changing separate multiplication/addition rounding. Compiler fusion and fused FLUX rounding changes remain experimental.
- CPU pixel conversion writes directly to uint8. Native 2D VAE legacy decoding can assemble signed FP16/BF16 output per chunk instead of retaining an entire float32 host batch before casting. Full-float callback contracts and the experimental direct pixel route remain unchanged.

These changes do not establish measured CUDA or Windows memory savings or speedups. Validate the native loader with the pinned safetensors version on Windows, GPU numerical equivalence, warm denoising time, allocated/reserved VRAM, host commit, and repeated model swaps before merging. The baseline opt-out remains available.


## Follow-up: bounded native workspaces

Audited dense safetensors components can now consume deferred entries at the destination module rather than materializing the whole component. Mixed checkpoint plans can retain safetensors descriptors while using the existing GGUF reader for GGUF sources; quantized or unsupported components keep eager materialization. GGUF itself is not a deferred tensor reader. Native dense offloaded embeddings gather only requested CPU rows. Native Qwen3.5 hidden-state assembly preserves its unconditional final-state append.

Experimental mode additionally admits resident dense MLP token tiles, bounded Qwen3.5 gated-delta groups with triangular solve, shared-prefix KV workspace reuse, pressure-gated masked GQA grouping and bounded activation-space LoRA residuals. These paths change GEMM/solve shapes and require CUDA numerical and throughput validation; no new automatic numerical kernel is enabled.


Further experimental work adds event-retired ordinary dense weight/bias transfer buffers and selected packed-row tile transfers (32 MiB request cap, no reuse before consumer completion); bounded dense fallback for audited INT8, AWQ, NVFP4 and non-MMA W4A8 layouts; and deterministic unscaled FP8 activation reuse across audited mixed projections. Ordinary native quantized kernels remain authoritative. The VAE raster stripe path keeps one output and bounded overlap stripes, adding the later two decode passes directly into the first; fused multiply-add blending is experimental. The stripe path preserves the original unfused multiply/add/divide order.

GPU arithmetic, allocation behavior and full application integration remain unverified. These are bounded admission paths, not guarantees for every layout or extension.


Experimental residency now records repeated actual dense CPU-to-device placement intervals, without additional transfers or an extra synchronization. A padded maximum is an eviction-cost proxy only for baseline resident candidates; incoming candidates still need measured runtime transfer evidence and all original placement ceilings remain unchanged. Placement service is not equivalent to exposed compute stall, and actual benefits require workload measurements.


## Follow-up: lower-memory text and VAE execution

- Experimental native dense MLP staging visits gate, up and down weights once each, keeps a single full gate/product intermediate, and bounds token GEMM outputs. This is not an all-layout offload implementation. No extra residency is required.
- Experimental Qwen3.5 unpadded text may use implicit causal SDPA; padded, visual and unknown paths retain the original mask. Gated-delta head repetition occurs inside bounded groups, and audited projection groups share eligible activation quantization. Shared-prefix snapshots fill output slots directly; exclusively owned RMSNorm intermediates may be normalized in token tiles.
- Experimental native Qwen3/Qwen3.5/T5 GGUF checkpoints preserve audited packed embedding rows and retain legacy FP16 decode precision. Qwen3.5 remapping tiles CPU packed-row and dense-column permutations; the remapped output projection remains dense. Unsupported quantization geometry uses the previous route. This is not universal deferred GGUF loading.
- Ordinary and prefetch buffers avoid coexistence; experimental activation retention shares a request workspace cap with known transfer charges. Reap completed transfer owners after CUDA synchronization before allocator cleanup. Bounded mixed GEMM retries shrink until one row on typed OOM; the existing ConvRot full-precision fallback may tile output rows with the original epilogue order.
- Two-dimensional VAE blending uses circular stripe storage. Stripe-aware estimates reserve output, overlap, tile work and mask storage; compatible encode/decode passes accumulate directly into the first output. Video/unsupported geometry retains the previous estimate and path.

The public progress API constructor no longer passes an undeclared task identifier. The regression workflow tests both the older Hub range and the actual pinned Hub version. These checks are focused CPU/UI contracts, not end-to-end generation or CUDA benchmarking.


Experimental metadata planning also admits audited canonical INT8, FP8, NVFP4, AWQ and W4A8 leaf markers. Only small marker payloads are loaded for dispatch before the destination module consumes its weight and companions. Unknown or implicit formats, mismatched storage dtypes, unexpected quantization companions and custom non-leaf loaders keep eager loading. The mixed-precision decoder and layout constructors remain unchanged.


Experimental GGUF checkpoint paths now include additional independent CPU codecs (Q4_1, Q5_0, Q5_1, IQ4_NL/XS and, for dense remapping only, BF16/NVFP4). Eligible large CPU Q4_0/Q4_1/Q4_K/Q8_0 weights bake block tiles into the final packed allocation instead of allocating full-sized bake intermediates. The dense remapping fallback also decodes row groups, preserving the original decoder dtype. Native GPU kernel eligibility is unchanged; original mapped storage remains immutable. Added codec tests cover packed byte equivalence; runtime and host-peak measurements still require real checkpoints.


The bounded GGUF linear fallback now selects smaller tiles from available headroom and retries explicit allocation failures down to one row, dropping transfer overlap after the first failure. Experimental additional row-decodable codecs may use this fallback; native packed kernels remain first choice when the complete transfer fits. Overlapped staging charges known retained transfer and activation storage against the existing workspace cap. Non-allocation CUDA errors remain authoritative.
