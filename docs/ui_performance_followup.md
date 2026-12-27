# UI performance and execution flow

## Browser and startup

- Preload up to four following classic JavaScript assets without changing the existing sequential execution order, retry handling, extension ordering or readiness event. Module loading remains unchanged. Preloading is optional and may not reduce downloads if the browser cannot reuse the response.
- Reuse the parsed settings snapshot while the raw settings JSON is unchanged. Preserve fallback options and fresh object values for callers of getUIOption.
- Restrict built-in settings and tab-bar reconciliation to relevant DOM changes. Keep global extension mutation callbacks and their timing intact.
- Reuse settings navigation lookups, batch category toggle updates, and avoid unchanged text, style and ARIA writes.
- Skip unnecessary Extra Networks search-text extraction, redundant sort passes and moves of already ordered cards/categories. Resolve the current filter handler after controls are remounted.
- Avoid duplicate startup-indicator reconciliation and unchanged progress bar DOM writes.
- Suspend desktop preview requests when a task is not active, previews are disabled or the gallery is detached. The independent status poll remains authoritative. Preview requests resume on the next eligible timer, which can add up to the idle polling interval to first-frame delivery.

## Server and execution flow

- Copy pending tasks only for a queued, nonactive request that needs its position; retain time-based ordering, response fields, private task checks and epoch validation. Use the existing task-control lock for queue snapshots.
- Return already encoded previews without waiting for an unrelated encode. Serialize misses and recheck cache epoch and task identity before encoding or publishing. Preserve existing cache limits and image formats.
- Wake all condition waiters on worker submission, so a result waiter cannot consume the sole worker notification. Normal submission remains event-driven; idle fallback polling changes from 100 ms to 1 s for legacy extensions that mutate the queue directly without signaling.
- Preserve the default callback cleanup contract. Only the built-in PNG Info metadata callback opts out of unnecessary GPU cache cleanup.
- Flatten prompt schedules in a single traversal and compute the maximum token count without allocating an extra results list. Extension callbacks and tokenizer calls remain in order.
- Remove unused Extra Networks HTML input payloads from the two JavaScript-only continuation events. Existing page outputs and refresh behavior remain unchanged.

## Compatibility and validation

The changes use the existing Forge/WebUI layers, settings, events, queues, API response shapes and preview ownership rules. No new dependency, model execution path, branch, test file or regression workflow is added. No GPU queue is bypassed for tokenization or model changes.

Review boundary: pre-change branch head 0a7057a03d64b7454fb23cc3b800f63d98d88e56. Frontend commit: 724bd9e571db6a38b6e9de7478cf714f32018d81.

Changed classic JavaScript files and the generated JavaScript loader template were syntax-checked without executing them. Python changes were reviewed using the remote source and unified diffs. A local checkout was unavailable because direct GitHub access from the execution environment failed. No runtime tests, browser profile, generation benchmark or third-party extension validation was performed. Performance improvements are expected from eliminating work, not measured speedup claims.

Manual verification: compare cold page loading, settings navigation, searches/sorts with large Extra Networks lists, desktop/mobile previews, queued and cancelled jobs, interrupted generation, private result recovery, PNG Info and extension load order. Check request counts, browser main-thread activity, startup time, preview latency and UI correctness.

## Additional chokepoint follow-up

Review range: `b5a5fee7` through `e275830b`. Concurrent branch updates in that range were retained rather than overwritten.

- Hand off the FIFO lock to its oldest waiter. Defer automatic token-counter requests during active generation, while retaining the GPU lock for model-dependent operations. Avoid duplicate native job cleanup when the original state cleanup succeeded. Preserve cleanup on failure, extension replacement and explicit invalidation.
- The experimental `forge_reuse_job_allocator` setting retains eligible allocator state only when the single-NVIDIA-GPU memory safeguards allow it. Final cleanup and OOM recovery remain available.
- Throttle intermediate previews to match browser refresh and decoding costs. Optional `forge_async_rgb_preview` uses a bounded CPU snapshot for supported RGB previews; the final preview, unsupported models/layouts and native VAE decode retain their original paths. CPU preview colors may differ slightly.
- Private desktop previews use binary delivery, with task ownership and stale-response checks. Older servers retain the JSON fallback. Hidden tabs poll less frequently and busy encoders can drop intermediate preview work.
- Reuse checkpoint legacy hashes and LoRA header keys by file identity. Share a recently prepared native Extra Networks item index across the two generation tabs. Optional `forge_lazy_extra_networks` postpones native page rendering until selection; extension pages stay eager. Explicit refresh still enumerates files and rebuilds metadata. Reload the UI after changing this option.
- Cache encoded thumbnails within an 8 MiB budget without retaining original image objects. Authorized cache hits validate saved-file identity and do not occupy a thumbnail decode slot. Avoid redundant file stats in recovery.
- The existing experimental `forge_bulk_async_save` allows two eligible RGB PNG writes with bounded pixel admission. Maintain ordered completion and serialize aliased destination filenames; failed saves are not reported as completed. Preserve synchronous fallback for callbacks, unsupported formats and file-gallery requirements.
- Batch draft field updates over 250 ms; flush on submission, draft restoration and page visibility transitions. Actual result receipt persistence is not deferred. An abrupt browser/process failure may lose the last unflushed draft changes.
- Index card search text with container-scoped mutation invalidation. Limit gallery reconciliation to affected generation panels while retaining full recovery and startup paths.
- Avoid duplicate preset configuration saves on the native preset-loading path and repeated LTX decoder-choice enumeration. Extension-replaced preset loaders retain their previous call sequence.

All four experimental settings named above default to off. These changes do not establish measured speedups. The five changed JavaScript files were syntax-checked at `e275830b`; Python source/diffs were reviewed, not executed. No tracked tests or regression workflow were reintroduced. GPU timing, browser interaction, extension compatibility and sustained CPU/RAM performance remain unverified. Full asynchronous model/VAE execution, unrestricted CPU/GPU queue splitting and per-client preset component-delta tracking are intentionally not included: these require stronger ownership and compatibility guarantees. Explicit model discovery, save callbacks and necessary GPU synchronization must remain authoritative.


## Final follow-up and isolated validation

Review snapshot: `ea637353` (with the follow-up changes from `9ca0881` included). Preserve the original per-file line endings on unchanged source lines to keep the review diff focused.

- Suppress unchanged scalar value-only updates on explicit preset input for txt2img steps and the configured hires preset fields; choices, visibility, ranges and other schema updates remain explicit. No per-client schema cache is assumed.
- Serialize settings before writing and skip an identical on-disk configuration, while respecting external modifications/deletions and frozen settings. The lock serializes writes within this process; it does not make the file atomic across processes or power loss.
- Use the recently prepared native Extra Networks index for eager initialization as well as lazy selection. The two-second reuse window is limited to startup; explicit refresh still enumerates files.
- Preserve immediate direct prompt persistence; other draft fields retain the bounded 250 ms coalescing window. Flush pending fields on submission, visibility changes and draft requests. Preserve legacy post-save infotext recomputation when save callbacks or replacement save functions are present.

Validation of the fetched source at this snapshot:

- Five changed JavaScript files parsed successfully (`workspaceRecovery.js`, `extraNetworks.js`, `ui.js`, `progressbar.js`, `token-counters.js`).
- Twelve isolated checks of the actual workspace-draft functions passed using mocked browser storage and timers: coalescing, no-op writes, immediate prompt persistence, pending-field merge, copied array values, pagehide/hidden flush, revoked/disabled workspace handling, submission and draft restore.
- Fifteen isolated Python unittest cases passed. The copied source fragments were matched against the fetched files using FNV-1a checksums (after newline normalization): bounded PNG writer, thumbnail cache, configuration save, scalar preset delta and allocator admission. Tests used real Pillow PNG encoding and temporary files, and mocked the GPU and Gradio dependencies. They cover concurrent workers, immutable snapshots, filename aliases, errors, numbering, thumbnail validation and eviction, weak ownership, pixel limits, external configuration edits, concurrent saves, serialization failures, frozen settings and allocator fallback gates.
- No regression tests were added to the repository. The local checkout is unavailable (GitHub DNS resolution fails); CUDA is unavailable (CPU-only PyTorch). These are focused checks, not end-to-end Forge integration, browser automation, extension compatibility or RTX 3060 Ti measurements.

Remaining boundaries: retain model-dependent locking and forced end-of-job GPU cleanup. Actual model/LoRA discovery still performs explicit filesystem walks, arbitrary VAE preview decode is not asynchronous, and unsupported save modes remain synchronous. Do not claim a measured speedup without paired runtime profiling on Anima, Flux/Krea and Z-Image Turbo.
