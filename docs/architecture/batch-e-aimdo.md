# Batch E — optional AIMDO / VBAR weight residency

Base: `daea00547d0312873c37cec1583dddd0732b66c2` (`neo`).

This checkpoint adds an **opt-in** upstream `comfy-aimdo` backend for CPU-offloaded
native weights while keeping Neo's existing PyTorch allocator and ordinary weight
transfer path as the default and fallback. No precision, checkpoint, sampler,
VRAM-mode or default feature-profile behavior is changed.

## E0 — runtime feasibility and compatibility

Evaluated `comfy-aimdo==0.6.2` (GPL-3.0, `Comfy-Org/comfy-aimdo` wheel for
`cp39-abi3-win_amd64`) rather than reimplementing CUDA virtual memory:

- Wheel public surface used: `comfy_aimdo.control.init()/init_device()`,
  `ModelVBAR`, `vbar.fault()/unpin()/prioritize()/free_memory()/loaded_size()/
  get_residency()/close()`, `aimdo_to_tensor`, `vbar_signature_compare`.
- Upstream requires PyTorch 2.8+, CUDA 12.8+ and Windows/Linux support. Neo only
  enables this backend for single-device NVIDIA CUDA in this checkpoint.
- Upstream's required order is preserved: `comfy_aimdo.control.init()` runs in
  `modules_forge.initialization.initialize_forge()` **before** `backend.memory_management`
  and `torch` are imported. `control.init_device()` and the feasibility probe run
  after Neo warms the selected CUDA device.
- The runtime probe performs a real allocate → map → write → unpin → evict
  (`free_memory`) → `prioritize` → remap → rewrite/verify cycle. If any transition
  fails, AIMDO stays disabled and Neo continues on its native backend.
- The package is optional and is intentionally **not** added to the pinned
  `requirements.txt`. Install it explicitly: `python -m pip install comfy-aimdo==0.6.2`.
- Neo keeps its existing PyTorch caching allocator. The upstream pluggable-allocator
  path is not used.

## E1 — native AIMDO backend and ownership

New modules:

| File | Responsibility |
| --- | --- |
| `backend/memory/aimdo/runtime.py` (+ lazy `probe.py`) | Early init before torch, version/device checks, real CUDA feasibility probe, single-GPU runtime lifecycle, telemetry, reclaim, fatal-context classification, fallback status |
| `backend/memory/aimdo/allocator.py` | VBAR region layout, 512-byte aligned module slots/parts, one model-owned `ModelVBAR`, fault/unpin/prioritize/free/close |
| `backend/memory/aimdo/residency.py` (+ `sources.py`, `entries.py`) | CPU source snapshots, version/revision tracking, demand materialization, signature-based recopy, stream-safe deferred unpinning, idle-region reclaim, deterministic owner close |
| `backend/memory/aimdo/policy.py` (+ `safety.py`) | Static/per-forward admission, packed-layout audit, graph/compile decline, priority-order preservation, disjoint memory breakdown |

Each `ModelPatcher` owns at most one VBAR region. A module slot can contain a
dense weight and bias, or audited packed-quantized parts plus bias, contiguously
inside one region. Lower offsets follow the existing measured/runtime placement
order, so AIMDO's lower-address priority uses the same order that Neo already
computes for residency planning.

Region destruction is explicit: `ModelPatcher.load()` and `unpatch_model()` close
the previous owner, synchronize stream/event consumers when needed, clear module
mapping attributes and close the VBAR. No mapping is reused across a replacement
model.

## E2 — demand-driven weight execution

- `ModelPatcher.load()` registers eligible CPU-resident native modules after the
  existing placement pass (including text encoders, VAE and quantized mixed
  modules that use `weights_manual_cast`).
- `weights_manual_cast()` asks the AIMDO manager for a mapping before the ordinary
  CPU→GPU cast path. A lease is returned only when a page was faulted and the
  source is current. The lease is passed through the existing signal tuple and
  released by `main_stream_worker()` after compute is submitted.
- Reuse is copy-free: if the returned signature still matches the stored
  signature, the existing mapped pages are used. If pages were evicted/remapped
  or the CPU source version/revision changed, the mapped parts are repopulated
  from the current CPU source before use.
- Unpinning is deferred behind a CUDA event on the consuming stream; completed
  events are flushed before reclaim/close. No tensor is returned before a
  successful fault.
- VBAR allocation failures (`MemoryError`/no slot) and `fault() is None` decline
  the mapping and fall back to the existing transfer path. CUDA context/driver
  errors (`fault` raises, stream/event failure) are not swallowed as recoverable.
- Prefetch staging and specialized pooled/file-backed CPU projections skip
  managed modules, avoiding duplicate H2D copies; mapped weights run through the
  normal native kernels.

## E3 — unified pressure, accounting and adaptive budgets

- Reclaim integrates with `memory_management.free_memory()` (reclaims only enough
  idle VBAR residency to cover the current shortfall, preserving kept target
  models), `cuda_oom_recovery.reclaim_cuda()`, and terminal OOM cleanup.
- `adaptive_oom_budget` reports driver-free memory, PyTorch reusable reservations
  and reclaimable VBAR pages as separate categories; only reclaimable pages are
  added to usable capacity, capped by device total. Resident mapped pages already
  reduce driver-free memory and are never double-counted.
- `runtime.telemetry()` exposes driver free/total, PyTorch allocated/reserved/
  active/reusable, physical free, VBAR virtual/resident/reclaimable bytes, slot
  counts, copies/reuses, leases/pending unpins and reclaim statistics. Model-switch
  diagnostics report AIMDO resident/reclaimable/virtual bytes separately.
- Loading/activation of a model re-prioritizes its VBAR; reclaim selects idle
  regions by least-recent use, skips kept/active/pending regions, and never evicts
  a page whose consuming compute event has not completed.
- Adaptive reserve keeps the prior caller/configured floors and adds only the
  measured reclaimable VBAR category to capacity; no fixed reserve is introduced.

## E4 — quantized compatibility (implemented boundary)

- **Dense**: FP32, FP16, BF16 and other dense strided CPU tensors are mapped as
  raw storage and viewed back into their original dtype/shape. No FP16
  materialization is introduced.
- **Packed quantized**: only layouts admitted by Neo's existing
  `quantized_storage.packed_storage()` audit are mapped. The packed parts (qdata,
  scales, zeros, correction/channel metadata as present) are mapped individually
  in the same 512-byte layout, then reconstructed through the existing
  `storage.rebuild(parts)` contract. Supported audits include TensorWiseINT8,
  TensorCoreFP8 variants, AWQ W4A16, NVFP4, MXFP8, ConvRot W4A4 and W4A8 where
  `packed_storage` accepts them. Versions of all parts and source are checked on
  every acquisition; a changed packed value recopies, a changed layout falls back.
- **Fallback preserved**: GGUF, unsupported/un-audited QuantizedTensor layouts,
  Nunchaku/SVDQ, GPTQ/AWQ layouts not admitted by `packed_storage`, sparse/strided
  formats, callbacks and non-CPU sources stay on the existing native path. A
  layout change disables that slot permanently for the region rather than
  reinterpreting it.

## E5 — pipeline coverage

Registration lives in the shared `ModelPatcher` load path, so it applies to
whatever native denoiser, text encoder or VAE modules meet the admission contract
without per-architecture AIMDO managers. Model switching closes obsolete regions
through the common detach/unpatch lifecycle. Modules that remain fully resident
are on the ordinary PyTorch path; only CPU-offloaded modules with the audited
manual-cast execution path are mapped.

## E6 — LoRA, extensions and CUDA graphs

- Modules with active weight/bias callbacks, online wrappers, separate FP8 scale
  paths, forced-cast flags or custom non-`backend.*` classes decline mapping and
  keep existing LoRA/extension behavior. Immutable plain base weights are mapped
  without creating duplicate merged weights; callback-based merged paths remain
  ordinary.
- Source identity and version tracking recopies after in-place weight changes and
  disables on layout changes. Scheduled/randomized/online LoRA revisions continue
  through their existing paths.
- Current CUDA graph capture or compiler compilation declines acquisition at the
  policy boundary. Graph paths that require fixed captured weight addresses stay
  on ordinary execution.

## E7 — recovery hardening

- VBAR reservation/region-creation failures disable that region with a logged
  fallback; per-slot faults returning `None` re-prioritize once and otherwise
  fall back to ordinary transfer.
- Copy/transfer OOM during materialization unpins the slot, clears its invalid
  signature and retries once after reclaiming other idle VBAR regions; if still
  unavailable it falls back to ordinary transfer, which feeds Neo's existing
  typed CUDA OOM recovery.
- Event-completion failures synchronize before unpinning; if synchronization
  fails the CUDA error surfaces. `aimdo_runtime.is_fatal_cuda_context_error()`
  classifies context/driver markers; `fault` RuntimeErrors and CUDA context errors
  are not treated as recoverable allocation declines.
- Interrupted placement/unpatch closes Runtimes deterministically even on unwind;
  the existing placement rollback and terminal job cleanup remain the outer
  recovery owners.

## Validation performed in this environment

Hardware available in the development environment: **NVIDIA GeForce RTX 4050
Laptop GPU, 6 GB**, driver CUDA 13.5 / PyTorch `2.15.0+cu134`; **not** the target
RTX 3060 Ti 8 GB. `comfy-aimdo 0.6.2` was installed into an isolated temporary
`PYTHONPATH` target, not `requirements.txt`.

- Temporary local CPU checks (not retained as test files) passed for
  layout/alignment/priority, disjoint accounting, admission/refusals, ownership
  and close, reuse without copy, source version recopy, layout-change disable,
  reclaim/eviction/remap copy, kept/pinned reclaim guards, failed-fault fallback,
  cross-owner state cleanup, and packed TensorWiseINT8 mapping/revision.
- Temporary local CUDA/VBAR checks (not retained as test files) passed on the
  available GPU: real feasibility probe (evicted + remapped, signature changed,
  values equal), manager materialization/reuse/revision/reclaim/remap,
  `weights_manual_cast` execution parity, callback/graph decline, and real
  `ModelPatcher.load()` of a CPU-offloaded native module followed by a mapped
  forward.
- Existing tracked CPU suites (`test_adaptive_oom_budget`, `test_cuda_oom_recovery`,
  `test_model_reload_lifecycle`, `test_placement_recovery`) still pass together:
  **63 tests, OK**.

```powershell
python -m unittest tests.memory.test_adaptive_oom_budget tests.memory.test_cuda_oom_recovery tests.loading.test_model_reload_lifecycle tests.memory.test_placement_recovery
```

No new test files are kept in the repository.

## Acceptance status (not met/complete yet)

These are acceptance gates, not claims. No full-model benchmark has been run in
this environment.

| Gate | Status |
| --- | --- |
| Actual allocation/map/evict/remap on **RTX 3060 Ti 8 GB** | **Outstanding** (passed only on RTX 4050 Laptop 6 GB) |
| Fixed Anima (+Turbo LoRA), Z-Image Turbo, Flux/Klein, Krea benchmarks vs `8ed7259` / `daea005` | **Outstanding** |
| ≥10% latency or transfer-wait reduction | **Not measured** |
| ≥256 MiB physical VRAM reduction | **Not measured** |
| ≤3% regression on unaffected workloads | **Not measured** |
| Precision reductions = 0 | No precision conversion code added; full numerical matrix not measured |

Recommended next gate on the RTX 3060 Ti:

1. Install `comfy-aimdo==0.6.2` explicitly and launch with `--aimdo`; verify the
   startup `passed allocate/map/evict/remap feasibility` log and no fallback warning.
2. Run fixed Anima/ZIT/Flux-Klein/Krea seeds/settings with AIMDO off/on and record:
   physical/allocated/reserved VRAM, VBAR virtual/resident/reclaimable bytes
   (`runtime.telemetry()`), H2D/D2H bytes, transfer wait, mapping overhead,
   first/warm latency, CPU RAM/pinned bytes.
3. Exercise warm model switches (Krea INT8↔INT4 TE), scheduled/randomized LoRA,
   Hires/refiners, VAE tiled/untiled, interruption, forced VBAR fault/region
   creation failure, CUDA graph capture and extension hooks.
4. Broaden quantized benchmarks only after the dense/audited packed path passes;
   track GGUF, AWQ/GPTQ and Nunchaku/SVDQ separately with native fallback intact.

Known limitations: VBAR virtual reservation can add fragmentation/PTE pressure;
mapped pages still consume physical VRAM while resident and are only reclaimable
when unpinned and idle; the CPU source still occupies host RAM; deferred event
unpinning adds small per-layer event overhead; reclaim is region-granular for
idle models; graph capture and callback/mutable paths intentionally fall back.

## Batch E corrective checkpoint — VBAR ownership and shared workspace protection

Base: `200e439d6010e059da77ce02d20aa0edebb77a19`. Address the seven source-review findings while keeping AIMDO experimental and opt-in. No allocator replacement, precision conversion, or new dependency.

- A native pin remains owned until the exact consumer/copy stream completes. Failed copy retirement drains the stream first. Deferred retirement removes each successfully completed record immediately; a later failure cannot replay earlier unpins. Publish leases under the owner lock, retain owners strongly in the runtime registry, and refuse to close or mutate a region with live leases. If synchronization, native unpin, mapping, or region destruction leaves ownership uncertain, poison the manager and propagate an explicit restart-required error rather than retrying/falling back. Startup probe cleanup drains CUDA before destroying its region; keep failed probe resources alive. The runtime no longer drops its registry on failed shutdown. The upstream close API does not expose all native driver return codes; Forge cannot guarantee recovery from a damaged CUDA context.
- Carry the actual shared loader workspace floor (including adaptive OOM retries and configured reserve) into the active VBAR owner after placement of all requested models. Also protect the existing weight-transfer scratch budget. Before a new fault, estimate missing physical pages from the native page flags, require actual driver free memory for those pages, and preserve remaining workspace using driver-free plus reusable Torch allocator bytes, without counting reclaimable pages as already free. Positive Torch allocation growth since placement consumes the reserved workspace. Warm activation can reclaim previously mapped pages to make room for a changed reserve. Resident hits do not require a new optional allocation. Missing telemetry declines new mapping. Ordinary transfer can request reclamation from idle VBAR owners. These are conservative admission checks, not a reservation of physical allocator blocks or a guarantee against fragmentation, other allocators, or later activation growth. No new fixed 4 GiB policy.
- Resolve keep-list records through their actual patcher owners, including LoadedModel wrappers. Count only resident, unpinned native pages in reclaimable telemetry and exclude owners with outstanding leases/events. Propagate AIMDO ownership errors through model placement and adaptive OOM recovery rather than treating them as ordinary allocation errors.
- Preserve existing regions across unchanged partial placement when the ordered admitted layout, revision, scope and owner still match. Revisions, full unpatch, clone detach, actual resident-placement changes and partial eviction retain the conservative teardown path. Revalidate CPU source identity, version, address and packed-layout metadata, and drain prior consumers before rewriting a changed mapping. Use the scoped, measured placement rows rather than named_modules order when building slots. Bound the planned region by the actual native virtual range. Re-prioritize after explicit reclamation only at an admitted fault.
- Admit only exact native dense linear/convolution/norm/embedding consumers or audited mixed linear methods. Exclude grad-enabled execution, training, autocast, capture/compilation, mutable callbacks, changed native methods/kernels, and embedding max_norm/sparse paths. Disable optional shared/chunked INT8 compute paths while a mapped lease is active; their retained-alias lifetimes are not yet proved. Mixed embeddings, GGUF, dedicated quantized backends and other unaudited consumers use existing ordinary transfer. Unchanged supported packed linear storage is retained rather than converted to a new precision.

Validation: source inspection against Forge and the upstream comfy-aimdo v0.6.2 Python/native VBAR contracts (32 MiB page size, resident/pinned flags, capacity, watermark, fault and unpin semantics). CPU tests explicitly skipped at the user's request; no new automated test results are claimed. The corrective implementation has not been run on a CUDA device, and the full application/import paths have not been validated here. Earlier reported RTX 4050 tests and CPU results refer to the preceding implementation, not this checkpoint.

Remaining acceptance: fault-injection and event-ordering tests, repeated warm switching and placement, native dense and packed numerical parity, LoRA/scheduled LoRA and graph/extension fallback, VAE and TE phases, OOM cleanup, bounded repeated-run allocations, and all-model physical-VRAM/latency benchmarks on the target RTX 3060 Ti. The guards may reduce mapped coverage or add synchronization/telemetry overhead; do not promote the backend to default without the existing acceptance gates.
