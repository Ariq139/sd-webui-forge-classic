# Krea batch and workspace recovery validation

This PR responds to the reported RTX 3060 Ti / Krea INT8 regression: 48 seconds upstream, 96 seconds with the fork's automatic profile, and much worse with experimental paths enabled. Those are user measurements, not measurements of this PR.

## Scope

For native single-device Krea on CUDA devices up to 8.5 GiB, automatic mode reserves additional activation memory for actual batches larger than one. It temporarily suppresses speculative projection/MLP packing, shared INT8 activation reuse, speculative weight prefetch, extra offload streams, experimental row kernels and frequency-based placement. Native INT8 dispatch, native GQA and the requested batch geometry are unchanged. Grouped GQA is an allocation-OOM fallback instead of a predicted-pressure fallback. Explicit GPU-only/high-VRAM/no-VRAM modes, larger GPUs and disabled auto performance retain their previous policy. The activation formula uses image patch geometry, a 1024-token text allowance and the model's actual linear widths; it is not a measured peak guarantee. Long/reference-heavy workloads may need more memory.

Short text-only conditioning uses existing partial eviction with an estimated reserve. Reference-heavy, long or unsupported prompts and OOM retries retain the conservative path. Existing conditioning caches remain; no new cross-request cache changes conditioning identity.

Mobile recovery stores the server instance for authorized task responses, releases obsolete task controls when the new server authoritatively reports the task missing, and preserves saved settings. A mounted native Gradio initialization button applies the server-side schema. Missing mount or hydration response gets one bounded fresh-document retry with the same workspace query and hash; a manual reconnect is offered if that retry fails. No interrupted job is automatically resubmitted.

## Manual validation (do not start GitHub Actions)

1. Use identical INT8 checkpoint, VAE, encoder, prompt list, seed list, resolution, sampler, CFG 1 and eight steps. Disable extensions, live previews and Torch Compile for the initial comparison.
2. Compare upstream, the previous fork head, and this PR with no experimental flag, with experimental flag, and with disable-auto-performance. Record exact commits and runtime versions.
3. Warm each configuration and measure three or more full batches of 1, 2 and 4 images. Keep batch count 1, record effective batch (never count a silently split batch as batched throughput), sampler seconds/step, total seconds, images/minute, peak allocated/reserved VRAM, dedicated/shared GPU memory, host RAM and paging. Use identical prompt matrix settings where applicable.
4. Check the Krea batched native plan and conditioning-time console lines. The profiler's forge::krea_grouped_gqa_after_oom range identifies actual grouped fallback. Compare outputs with the original native INT8 route and check non-OOM errors are propagated.
5. In the mobile browser, save a prompt/settings workspace, start a job, restart Forge, and reopen the same workspace URL. Verify saved fields, generation controls, a clear expired-job message, no automatic generation, and successful explicit Generate. Repeat with no running task, with a finished task, with delayed preset initialization, without persistent workspace storage, and while offline then reconnecting. Repeat on desktop and a second tab.
6. Only merge after batch throughput and output quality are verified on actual hardware and mobile/desktop Gradio 5.29.0 integration passes.

Focused CPU policy and JS state-machine tests are included; they are not GPU or browser integration benchmarks.
