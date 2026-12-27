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
