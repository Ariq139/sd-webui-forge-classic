# Progressive video generation foundation

Progressive generation is an optional, experimental Video-page mode on the
existing model-neutral orchestration layer. It reuses the native Wan and LTX
samplers instead of loading a new sampler or training a model. Whole-clip
generation remains the default. FramePack/F1 is not integrated.

## Using progressive video

Select the matching model in the global preset/checkpoint selectors and open
**Video → Progressive generation and resume**. Enable **Progressive video
(experimental)** and set the section length (including its shared endpoint).
Wan sections must have 4n+1 frames, LTX sections 8n+1. The default is 33
frames; choose a smaller or larger legal value for the available memory and
desired context. Total output frames, size and FPS are not reduced.

- Wan: choose **Image to video** and an I2V checkpoint, supply the first
  and/or last frame. Both endpoints use forward generation with the final
  section conditioned on the last frame; a last-frame-only job generates
  backward. T2V checkpoints cannot provide native endpoint continuation.
  Individual frame saving must be disabled for progressive mode.
- LTX: choose T2V or I2V. The initial section uses the selected conditioning;
  subsequent sections use the preceding decoded endpoint. Existing native
  audio, precision, offload, workflow and refinement options are retained.
- FFmpeg must be on PATH. A model-compatible section fits in memory more
  readily than a long monolithic clip, but a low-VRAM guarantee is not made.
  Continuation can drift or produce visible seams; it is not FramePack's
  learned history packing or numerically equivalent to whole-clip sampling.

Copy the saved job ID before generating. Resume is available after interruption,
failure or restart by selecting the original model, entering the ID, and
clicking **Resume saved job**. It uses saved inputs and settings, not edits
currently displayed on the page. Use **New job ID** for a fresh request.
**Discard checkpoint** deletes retained scratch data and saved settings, not
completed movies. Saved jobs retain raw frames even after successful export;
they are stored locally under the data directory's progressive-video folder.

Resume checks the saved preset, model file paths, sizes and modification times,
selected component files, request signature and endpoint image digests. It does
not rehash all model weight bytes or guarantee identical output across changes
to drivers, other global settings, or external LoRA files. Jobs use exclusive OS
locks and fsynced section commits; after a crash the uncommitted tail is removed.
Only incomplete sections are regenerated; a fully committed job can be
re-exported without another sampling pass. Power-loss durability depends on the
underlying filesystem.

LTX audio is assembled from independent generated sections with one shared
frame interval removed at each join and a short amplitude taper. The PCM
sample boundaries are computed on the global video timeline, avoiding
cumulative rounding drift. Small codec-duration deficits may be zero-padded;
larger deficits and incompatible sample rates or channel counts are rejected.
This is timing-aligned audio, not continuous learned speech or music context.

## Architecture

The package `modules.video.progressive` exposes:

- `VideoRequest`: exact output frame count, size, FPS and resolved seed.
- `SectionPolicy`: adapter-selected maximum new frames per section, adjacent
  history window, direction, optional initial extra frames and maximum
  context payload bytes per section.
- `Plan`: lazy, deterministic section ranges and independent per-section seeds.
- `Adapter` and `Session`: model-specific planning, loading, conditioning,
  sampling, decoding and cleanup. The core does not own model weights.
- `SectionResult`: iterable of new chronological uint8 RGB frames and optional
  named, contiguous CPU NumPy context arrays (no object/pickle data).
- `HistoryView`: one committed output frame or model-defined context record at
  a time, by global frame index or generation-section index respectively.
- `run_progressive`: synchronous runner with disk-backed history, progress,
  cancellation, resource admission, persistent section checkpoints, and
  atomic output via the existing writer.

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
video writer reads the spool in chronological order. Transient export scratch
and file handles are released before publication; persistent job history is
retained until discarded. A cleanup error or cancellation at that boundary
preserves earlier output. The runner attempts to remove request-local scratch
data on failure when persistent resume is not selected. Cancellation is
cooperative; the adapter must interrupt its own GPU work, and a blocking
encoder pipe or final encoder flush may delay the next check. A confirmed CUDA
OOM may use the existing worker retry and resume the saved section prefix.
Streaming previews, live forward encoding and learned audiovisual history
conditioning remain future work.

## Model integration

Wan and LTX adapters capture native decoded output directly before movie
encoding. Each section is sampled with a deterministic section seed. Native
temporal alignment is preserved by giving the initial section one extra
output frame and trimming the one shared endpoint from later sections.
The runner does not have to encode/decode intermediate lossy clips.

FramePack/F1 requires a separate trained history-packing adapter and is
intentionally not implemented. No new launch arguments are required. The
experimental UI is opt-in and ordinary sampling routes remain the default.
Real checkpoint GPU parity, memory measurements, long-video quality and
full browser integration validation are still required.

## Tests

Run `python -m unittest discover -s tests/interface -p "test_progressive*.py"`
from the repository root. Tests cover planning, history bounds, resource
admission, cancellation, persistent recovery, native-adapter routing with
injected generators, sample-aligned audio and real FFmpeg export (when
installed). They require NumPy and Pillow but no weights or GPU. These
tests do not establish real checkpoint quality or constant VRAM.
