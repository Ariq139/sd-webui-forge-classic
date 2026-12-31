# Batch E — AIMDO/VBAR weight residency and integrated recovery

## Checkpoint E — optional AIMDO/VBAR weight residency prototype

Base: `daea00547d0312873c37cec1583dddd0732b66c2`. See `docs/architecture/batch-e-aimdo.md` for the full checkpoint notes, API/version/license evaluation and acceptance status.

### Changes

- Add optional `--aimdo` backend using upstream `comfy-aimdo==0.6.2` (not added to pinned `requirements.txt`). Early `control.init()` runs before `backend.memory_management`/`torch` import; device init runs after warmup and requires a real allocate/map/unpin/evict/prioritize/remap/verify probe before enabling residency. Failures leave Neo on the existing backend.
- Add `backend/memory/aimdo/{runtime,probe,allocator,policy,safety,sources,entries,residency}.py`: one model-owned VBAR per patcher, aligned module slots, CPU source snapshots/revisions, signature-based demand recopy, stream-safe deferred unpinning, idle-region reclaim, deterministic owner close, disjoint memory accounting and fatal-context classification.
- `ModelPatcher.load()` registers eligible CPU-resident native modules (denoiser, text encoder, VAE, audited packed quantized modules using the manual-cast path); `unpatch_model()`/`load()` close stale regions. `weights_manual_cast()` leases mapped weights and releases them from `main_stream_worker`; valid mappings are reused without copying. Prefetch and pooled/file-backed CPU projection paths skip managed modules.
- Dense weights map natively; quantized wrappers map only through the existing `quantized_storage.packed_storage()` audit and `rebuild(parts)` contract. Unsupported quantized layouts, GGUF/Nunchaku/SVDQ and callback/extensions remain on the native fallback. Callback-based LoRA stays ordinary; graph capture/compilation declines acquisition.
- Integrate reclaim into `memory_management.free_memory`, `cuda_oom_recovery.reclaim_cuda` and terminal OOM cleanup; report reclaimable VBAR bytes separately in `adaptive_oom_budget` and model-switch diagnostics. VBAR allocation/fault failures fall back; copy OOM unpins, reclaims other idle regions, retries once and otherwise falls back to existing typed CUDA OOM recovery. Fatal context/driver errors are not swallowed.

### Validation and remaining gates

Temporary local CPU and real CUDA/VBAR checks (not retained as test files in the repository) passed. Real GPU validation ran on the available **RTX 4050 Laptop 6 GB** (driver CUDA 13.5 / PyTorch 2.15.0+cu134), not the target RTX 3060 Ti 8 GB, using `comfy-aimdo 0.6.2` installed in an isolated temporary path. The probe confirmed real eviction (32 MiB freed), signature change and remap/value equality; model-owned residency, `weights_manual_cast` execution parity and real `ModelPatcher.load()` registration also passed. The existing 63 tracked CPU tests still pass, and no new test files are kept.

No full-model Anima/ZIT/Flux-Klein/Krea benchmark, ≥10% latency/transfer target, ≥256 MiB VRAM target or ≤3% regression gate has been measured. RTX 3060 Ti 8 GB feasibility and all full-model, LoRA/randomized, graph, extension, warm-switch, quantization-format and numerical parity acceptance gates remain open. No precision conversion, allocator replacement or default-profile promotion is introduced.

