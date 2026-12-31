# Native bounded workspace expansion

This follows the multi-model host invariant cache changes. These are native Forge adaptations, not an AIMDO or ComfyUI runtime replacement.

## Scope

- Whole-chain token tiling for audited dense and supported TensorWiseINT8 MLPs in Anima, FLUX (including the shared Chroma blocks), Krea, Lumina/ZIT, Wan, Qwen Image and 2.1, native UNet, and MOSS. Eligibility depends on the individual projection and activation contracts. The last projection in Qwen 2.1's fused path and MOSS must be dense and must not substitute for the existing fused FP16/packed activation implementation. Unsupported, patched, training, capture, distributed and non-native paths retain their existing implementation.
- Prepare each participating weight once, hold it through the tiles, and account for simultaneous transfers and additive adapter casts. Require pressure, a 512 MiB margin, an estimated saving of at least 16 MiB, and at most 16 aligned token tiles. Do not retile on every projection transfer. Ordinary allocation and native fused paths remain the fallback.
- FLUX single-stream projections can produce independent QKV and MLP storage on the existing bounded dense path, and tile the final concatenation with supported dense or native INT8 weights. Attention still sees the complete sequence.
- Dense LoRA merges tile base conversion, ordered additive deltas, and final deterministic FP16/BF16/FP32 casts. The full final result remains required. Only exact plain additive adapters without offsets, model-strength modifications, DoRA, reshaping or custom callbacks are admitted. Independent CPU backup copies may use the existing private file backing under critical host pressure.
- Native image VAE encode/decode retains already completed CPU images after a typed CUDA allocation OOM. Only the remaining chunks use the tiled fallback, with exact output shape/dtype/device checks. Wan temporal VAE and replaced/patched VAE implementations retain their prior behavior. If recovery declines, release partial outputs before the ordinary full tiled retry.
- Inactive unpatched native denoisers can use byte-preserving OS-backed temporary weight storage when host pressure is critical. Uses existing alias, storage, disk-space and global live-byte checks, not active direct SSD-to-GPU streaming. Does not force a resident denoiser unload merely to spill weights.
- Pinned host invariant cache allocations share the existing pin admission lock and budget.

All new admissions are opt-in through the existing single-GPU memory adaptation flag. No default profile or attention sequence semantics are changed.

## Validation and limitations

Focused regression contracts are included in the manual Forge validation workflow. CPU tests were not executed by request, and no CUDA generation or measured VRAM/speed regression results are available. Changes to GEMM shape, fused/unfused adapter arithmetic, and mixed tiled/untiled VAE execution may change floating-point rounding. Compare image/latent parity, peak allocated/reserved VRAM, host commit, pinned bytes, and elapsed time against the previous commit on the actual GPU before enabling broadly.

Global-scale packed requantization, general multi-block resident graph spans outside Krea, active direct SSD streaming, and reference/vision KV variants without an audited invariant identity are intentionally not implemented here. Those need separate exactness and lifecycle contracts.
