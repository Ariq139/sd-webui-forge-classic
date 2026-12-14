# PR 8: single-GPU model-fitting follow-up

The goal is to fit and retain more model weights without changing the minimum
inference-memory reserve or assuming an unmeasured CUDA speedup.

## Implemented

- Fresh native Krea placement: bounded whole-module packing under the existing
  resident and offload-scratch budget. Explicit measured residency plans are
  not demoted; shared or previously patched parameters decline the new plan.
- Resident text-fusion blocks: independent layer taps are processed in bounded
  chunks, using an owned retry-safe destination. The path declines when a
  block has offloaded parameters, so chunking does not multiply transfers.
- Stream-local activation scratch: retained bytes are charged against the
  common optional workspace. Pressure trimming and failed speculative paths
  release idle storage. Scalar scale expansion is included in the INT8
  tile estimate.
- Native image VAEs: encoder-only and decoder-only placement for integrated,
  Flux2 and Qwen2D VAEs, using the existing scope reconciliation. Warm
  unscoped models are not detached just to narrow their scope. Inactive
  auxiliary models are preferred for eviction before denoisers.
- Native streamed INT8: one versioned output-row prefix (at most 16 MiB) may
  remain resident in a sampling session only when spare transfer budget and
  driver headroom allow it, without shrinking the current native tile width.
  It is dropped under pressure, revision/geometry changes, or failed paths.
- Wan single-frame slicing: resident weights keep the ordinary path, and
  the existing cuDNN 3D workaround remains active for supported offloaded
  half/bfloat16 weights.

The new fitting, prefix and image VAE placement paths are guarded by the
experimental single-GPU performance profile. They do not enable additional
weight quantization.

## Validation and limitations

The focused CPU helper suite ran locally: 14 passed, one CUDA stream test
skipped. Its tested helper and test-file Git blob hashes were verified when
creating the commits. An additional isolated check of the updated
segment-width arithmetic passed 18 scalar/per-row scale budget combinations;
the equivalent parameterized regression test is included in the repository.

These are helper-level checks, not a full Forge test run. The integration
edits were reviewed at source level. GitHub DNS resolution prevented a
full local checkout, and the execution environment has CPU-only PyTorch.
CUDA kernels, image equivalence, memory-pressure recovery in live generation,
and actual performance are not verified.

No automatic lowering of the minimum VRAM reserve is introduced. True
persistent arbitrary sub-layer residency beyond the single optional streamed
tile, general immutable CPU shadow weights, an allocator backend redesign,
and offloaded-layer text-fusion chunking remain deferred. They require
additional integration and real-device testing.

## GPU acceptance checks

Compare the PR with experimental performance disabled and enabled on the same
checkpoint, precision, seed, sampler and device. Record resident weight bytes,
peak allocated and reserved CUDA memory, PCIe transfer bytes and generation
time. Cover short/long prompts, batch 1 and 2, multiple resolutions, repeated
requests, LoRA changes, txt2img/img2img, VAE encode/decode transitions, temporal
VAE decoding, and recovery after an allocation failure. Compare native INT8
streamed versus ordinary output numerics. Do not treat a memory estimate or
helper-level oracle as a measured improvement.
