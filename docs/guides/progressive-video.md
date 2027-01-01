# Progressive video generation foundation

Progressive generation is an internal, model-neutral orchestration layer, not
a new sampler or a user-selectable generation mode yet. Existing Wan and LTX
requests continue unchanged. No adapter claims FramePack compatibility simply
because it can generate video.

## Architecture

The package `modules.video.progressive` exposes:

- `VideoRequest`: exact output frame count, size, FPS and resolved seed.
- `SectionPolicy`: adapter-selected maximum new frames per section, adjacent
  history window, direction and maximum context payload bytes per section.
- `Plan`: lazy, deterministic section ranges and independent per-section seeds.
- `Adapter` and `Session`: model-specific planning, loading, conditioning,
  sampling, decoding and cleanup. The core does not own model weights.
- `SectionResult`: iterable of new chronological uint8 RGB frames and optional
  named, contiguous CPU NumPy context arrays (no object/pickle data).
- `HistoryView`: one committed output frame or model-defined context record at
  a time, by global frame index or generation-section index respectively.
- `run_progressive`: synchronous runner with disk-backed history, progress,
  cancellation, resource admission, and atomic output via the existing writer.

## Adapter contract

Call the runner from the existing serialized model worker, with the existing
request interrupt check and progress callback. Do not start a nested queued
GPU job. The caller resolves model identity, prompt, inputs, seed and export
settings and supplies an adapter instance plus the raw RGB FFmpeg argument
list (without its output filename). A session is a context manager and must
release device, reference-latent and model-specific state on all exits.

The adapter's policy chooses a section size based on its checkpoint's actual
temporal geometry and live workspace admission. A section describes only
new output coordinates. Its adjacent context range identifies existing
history, not additional output frames. The adapter can also read committed
anchors or packed context records outside that range. It owns internal
padding, latent indices, overlap, context compression and final trimming.
Return exactly `section.stop - section.start` new RGB frames in increasing
playback order, even when the sections themselves run backward. The core
never silently drops frames, blends seams, changes duration or lowers quality.

Use `section.seed` to seed model-specific noise. The same request and policy
derive the same section seeds without using the global RNG. This does not
promise numerical reproducibility across devices or equivalence with a
monolithic diffusion request.

Return context records only after their corresponding frame iterable can
finish. Both iterators are owned before section admission, consumed synchronously
and closed even when staging fails. Cancellation is checked before and after
advancing them. A context record
can contain latent tensors represented as CPU numeric arrays, packed tokens,
position indices or anchor state; it is not necessarily a decoded image.
Every adapter must bound its own retained device tensors and host arrays.
Do not accumulate all prior history in the model session. Call the cancellation
callback inside long denoising and decoding operations, not just at boundaries.
Progress is emitted after a complete section is committed.

## Memory, disk and interruption

Only the active section and explicitly retrieved context need be resident.
RGB history is appended to a private request-local disk spool; chronological
index arithmetic handles forward and backward generation without a growing
RAM index. Context records use safe NumPy numeric storage. Uncommitted
sections are not visible to the adapter. Live Forge host/Windows commit
admission protects history reads and contiguous frame copies. The disk owner
preflights remaining raw output bytes, checks context writes and supports
an optional scratch-byte budget and disk reserve. It does not guess an
encoded file's size. Scratch space and encoded output need adequate disk space.

Raw RGB storage costs width × height × 3 × frames bytes, plus context. For
example, 60 seconds of 720p at 30 FPS requires about 4.64 GiB for raw RGB
history alone. This trades disk use for bounded orchestration RAM; it does
not bound an adapter's denoising activations or weight residency by itself.

After all sections commit, the model session closes and the existing atomic
video writer reads the spool in chronological order. Scratch storage is closed
and removed before atomic publication; a cleanup error or cancellation at
that boundary preserves any earlier output. The runner attempts to remove
request-local scratch data on failure. Cancellation is cooperative; the adapter
must interrupt its own GPU work, and a blocking encoder pipe or final encoder
flush may delay the next cancellation check.
The runner does not automatically retry a partially generated section.
Persistent crash recovery, audio continuity/muxing, streaming previews and
live forward encoding are future contracts, not enabled functionality.

## Model integration

- FramePack/F1: supply a compatible trained checkpoint and native history
  packing/sampling adapter. The runner supports backward and forward section
  ordering and model-owned context records.
- Wan: implement an explicitly selected continuation adapter using the
  checkpoint's supported conditioning, with validated overlap and trimming.
  Ordinary I2V is not trained FramePack context packing.
- LTX: implement a compatible native continuation adapter, preserving the
  existing Diffusers offload and audiovisual ownership. An audio timeline
  contract is required before progressive audio generation can be exposed.

Do not add a Video UI option or enable an architecture until its actual
adapter and GPU parity/quality tests exist. The foundation introduces no
new launch flags and does not change current generation routes.

## Tests

Run `python -m unittest discover -s tests/interface -p test_progressive_video.py`
from the repository root. The synthetic adapter tests planning, history
bounds, disk/host admission, cleanup, interruption, output ordering and
FFmpeg export (when installed). They require NumPy but no model weights or
GPU, and do not assert real model quality or constant VRAM.
