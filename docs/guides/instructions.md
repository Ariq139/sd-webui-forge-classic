# Neo Instructions

This is the [Forge Neo project guide](https://github.com/Ariq139/sd-webui-forge-classic/tree/neo)
for edit/reference and video-generation workflows. For model downloads and
inference examples, the following pages remain maintained by upstream:

- [Download Models](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Download-Models)
  lists checkpoints, text encoders, VAEs, model folders, and model-specific
  downloads.
- [Inference References](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Inference-References)
  contains example outputs and recommended parameters.

## Checkpoints, text encoders, and VAEs

For normal Forge image models, use these folders:

- `models/Stable-diffusion` for checkpoints, UNets, and DiTs
- `models/text_encoder` for text encoders
- `models/VAE` for VAEs

Use the model-specific download table before combining components. A filename
match does not guarantee compatibility; a wrong VAE or text encoder can cause a
state-dict/tensor mismatch or incorrect output.

## Mobile tab navigation

Under **Settings → UI Alternatives → Mobile tab navigation**, select
**Overflow button** (default) or **Scroll**, then Apply settings. Overflow
uses the native menu for tabs that do not fit; Scroll allows horizontal
swipes across the tab strip. The preference applies to all native tab
bars on narrow or touch-first devices, including nested img2img modes,
resize and batch tabs, Extra Networks, and extension tabs. Desktop
scrolling and the Settings category sidebar are unchanged.

## Straightforward img2img and inpainting

1. Select a compatible image model and open **img2img**. Add a source image by
   uploading, dropping, pasting or sending an image from a gallery. Use **Use
   source size** in the Resize to controls when you want to match the input
   resolution, rounded to the current UI resolution step and range.
2. For a whole-image edit, stay in img2img, describe the result and choose
   **Subtle**, **Restyle**, **Strong**, or manually set Denoising Strength.
   These shortcuts only change that slider. Instruction/edit checkpoints
   may need their own recommended high-denoising settings.
3. For a local edit, send the source to **Inpaint**, then brush over the area
   to change. Use the Eraser toggle (or Shift), Undo/Redo, or Clear mask.
   Replacing the source clears the previous drawing, even at the same size.
   On phones and touch-first tablets the toolbar stays visible. Use **Pan**
   to move the image instead of painting, **Draw** to return to painting,
   **+ / −** to zoom and **Fit** to reset the view. Scroll the page outside
   the canvas; undo history is also byte-bounded on mobile to reduce memory use.
4. Choose **Retouch** (original content, 0.35 denoising) or **Replace** (latent
   noise, 0.85 denoising) as starting points, or set the controls yourself.
   **Only masked** samples the selected crop at Width × Height and pastes it
   back into the original; **Whole picture** uses the output resolution.
   Only masked uses Resize to rather than Resize by. Mask blur and padding
   are adjustable; the original fill and inversion choices remain available.
5. Optionally click **Preview selected area**. The red overlay shows the
   effective selection, including inversion and color-sketch dilation,
   **before** blur. The preview is a snapshot, not a model prediction; refresh
   it after editing. Generate always validates the actual current input.
6. Describe the replacement, select your sampling settings and click
   **Generate**. Use the existing gallery actions to send the result back
   for further editing.

Inpaint upload supports a separate black/white or transparent PNG mask.
For transparent inputs the alpha channel defines the mask; otherwise
luminance is thresholded. Same-aspect masks at a different resolution are
aligned to source coordinates with nearest-neighbor resizing. Different
aspect ratios, missing sources/masks and empty effective selections are
rejected with a message instead of silently processing the wrong image.
These input changes apply to the shared single-image UI path, not the API
or directory batch interface.

## Video generation

For longer videos, the optional **Progressive generation and resume**
accordion supports bounded-section Wan I2V and LTX T2V/I2V generation,
persistent checkpoints and LTX sample-aligned audio export.
[Progressive workflow, limitations and adapter documentation](progressive-video.md).
FramePack is not integrated; whole-clip generation remains the default.

Open **Video** and choose a Wan or LTX preset and matching checkpoint in
the global model selectors. The dedicated page adapts its controls to the
active model.

1. Choose **Text to video** or **Image to video**.
2. For I2V, upload the first frame, last frame, or both with a compatible
   Wan I2V checkpoint. At least one is required. LTX uses the first frame
   only. No ImageStitch configuration is needed in Video.
3. Describe the scene, motion and camera movement in the prompt. Set the
   resolution manually or use **Use source size**.
4. Enter **Duration (seconds)**, **Frames**, or **FPS**. Duration and frame
   count are synchronized; the actual export duration is displayed.
   Wan uses 4n+1 frames (minimum 5), LTX uses 8n+1 (minimum 9).
   The dedicated page has no fixed clip-length ceiling. Long requests
   still depend on model geometry and available memory. Wan FPS controls
   export playback; LTX FPS also conditions generation (1–60).
5. Set steps, guidance and seed. Wan includes sampler, scheduler, shift,
   denoising and Refiner controls. For split Wan high/low-noise models,
   choose the matching low-noise checkpoint and switch point in the
   Refiner accordion. Video uses the standard full-checkpoint refiner
   reload path rather than the experimental in-place state-dict swap.
   LTX includes its existing workflow, audio, decoder and memory options.
6. Choose output settings and click **Generate video**. The player and
   session clip history display completed outputs; Interrupt targets
   the running request from this session. The existing output-directory
   settings are used. Wan supports MP4/MKV and optional individual frame
   saving; LTX retains its MP4/audio export path.

The **Video** page uses the existing model backends and serialized GPU
worker. It does not activate arbitrary image-tab extensions or scripts.
LoRA prompt syntax remains available in the native Wan path. Video-specific
duration, frame and motion controls are kept out of the image tabs by default.
Wan still-image generation remains available (one frame per batch; Batch
Count remains available). The LTX preset uses the Video and advanced LTX
Video pages. To restore the old image-tab video workflows, enable
**Settings → UI Alternatives → Show legacy video controls on image tabs**
and reload the UI. Legacy controls also remain available if the dedicated
Video tab is explicitly hidden. Existing API and native processing routes
are retained; use Video for longer clips.

## Wan 2.2 text-to-video and image-to-video

Neo's Wan backend currently targets the supported 14B models, not the
5B models. Use the appropriate T2V or I2V checkpoint and matching text
encoder/VAE. I2V normally uses full denoising (1.0). The dedicated Video
page takes both endpoint images directly; the legacy ImageStitch extension
still accepts the last frame when generating through txt2img or img2img.

## LTX-2.3 text-to-video and image-to-video

LTX supports both workflows:

1. Place a complete Diffusers-format LTX model under
   `models/Stable-diffusion`.
2. Select **UI Preset → ltx2** and the LTX model in the global model dropdown.
3. Use **txt2img** for text-to-video or **img2img** with a source image for
   image-to-video.
4. Set **Frames**, width, height, steps, CFG, and the LTX options on the
   **LTX Video** page when needed.

The LTX model must contain its compatible transformer, Gemma text encoder,
connectors, video/audio VAEs, and vocoder. Forge's generic VAE/text-encoder
selector is not applied to LTX. The optional decoder can be selected from the
global **VAE / Decoder** quicksetting when a compatible local decoder is
installed in `models/VAE`; the selector is empty when none is available.

## Ideogram 4

Ideogram 4 is text-to-image only in this integration. Select **UI Preset →
ideogram** and use **txt2img** or the **Ideogram 4** page. The **img2img** page
is hidden for this preset. Ideogram's VAE and text encoder are loaded from the
complete selected Diffusers model; normal Forge VAE/text-encoder, negative
prompt, sampler, scheduler, and Hires controls are not used.

## Edit and reference models

### Common ImageStitch workflow

ImageStitch is the Neo control for reference images and multi-image edit inputs.

1. Select the checkpoint and its matching external text encoder/VAE, if the
   model requires them.
2. Open **Generation → ImageStitch Integrated**.
3. Add a source image with **Image to Upload**, then click **Append Pasted
   Image**. Use **Replace Selected Image** or **Delete Selected Image** to
   maintain the reference list.
4. Enter an instruction, such as `Change the jacket to red while preserving
   the character, pose, and background.`
5. Generate from the model's required tab below.

The **Maximum Side Length** control can reduce VAE-encoding VRAM usage. Set it
to `0` for no resize limit.

### Flux.2-Klein edit

1. Select the **klein** preset and a matching Flux.2-Klein 4B or 9B
   checkpoint.
2. Select the matching Qwen3 text encoder and Flux.2 VAE from the
   [Download Models](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Download-Models)
   table.
3. Use **txt2img**, add the source image through **ImageStitch Integrated**,
   and describe the edit.
4. Follow the
   [Klein inference references](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Inference-References#flux2-klein).

Klein reference mode is enabled by default. For regular img2img, enable
**Settings → Stable Diffusion → [Klein] Disable Reference**.

### Qwen-Image-Edit

1. Select a Qwen-Image-Edit checkpoint and matching Qwen text encoder and
   `qwen_image_vae`.
2. Use **img2img** with the source image, or add images through ImageStitch.
3. Enter an editing instruction and generate.
4. Keep denoising strength at or above `0.9`.

Neo detects this mode when the checkpoint path contains both `qwen` and `edit`.

### Flux Kontext

Select a compatible Kontext checkpoint and modules, ensure `kontext` appears in
the checkpoint path, then use **txt2img** with ImageStitch references.

### Anima and Krea 2 edit modes

Install the required model-specific edit LoRA, enable the matching reference
setting under **Settings → Stable Diffusion**, then use **txt2img** with
ImageStitch and an edit instruction.

## Troubleshooting

- If the UI behaves like ordinary txt2img, verify the checkpoint detection
  name and the relevant reference setting.
- If Klein ignores a reference, ensure **Disable Reference** is off and the
  image was added to ImageStitch.
- If Qwen edit is weak, use denoising strength `0.9` or higher and confirm the
  checkpoint path contains `qwen` and `edit`.
- For a tensor mismatch or missing VAE state dict, remove unrelated modules and
  select the model-specific VAE/text encoder.
- If a module is not listed, place it in the correct folder and refresh the
  model list.

## Scope and attribution

The combined workflow notes and Neo-specific behavior were written by Codex for
this fork. They are not upstream Forge documentation and may change as Neo
changes. Model authors, licenses, and upstream Forge documentation remain the
authoritative sources for downloads and baseline inference guidance.

### Dedicated Video workspace

With **Remember generation workspace on this browser** enabled, the Video
tab restores prompts, resolution, FPS, effective clip duration, sampler,
seed, Wan refiner/export controls, LTX performance/audio settings and
progressive job IDs after preset hydration. Source images and arbitrary
local component paths are not saved; reattach source images for a new
I2V job. Resume still uses the progressive checkpoint's saved inputs.

**Apply video preset** offers nominal 360p, 480p, 720p and 1080p
resolution/FPS combinations. It keeps the current clip duration as closely
as the selected model's frame lattice permits, preserves landscape or
portrait orientation, and aligns both dimensions. For LTX 2x workflows
the preset describes the base resolution before refinement. It does not
change the selected checkpoint or sampler, or automatically submit a job.

Completed clip history stores only opaque file recovery receipts. Use
**Play** to reopen a restored clip. Receipts expire under the existing
generation-result recovery lifetime and entry limit, and are lost on
server restart; completed videos on disk remain intact. Deleted or
replaced files are not restored. The workspace does not reconnect an
in-flight ordinary Video job or store source frames as browser payloads.
