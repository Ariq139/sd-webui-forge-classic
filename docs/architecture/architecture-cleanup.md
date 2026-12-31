# Architecture cleanup and style review

## Scope

Review boundary: the fork's `neo` branch at `71b781305cec10025bba726301915f9380bbe7a0` compared with the actual upstream merge parent `8b582a826d7e8e8f44b668c76305222a9268abf8` of Haoming02/sd-webui-forge-classic. This is a fork-delta review, not an author-attribution audit. No new branch, upstream merge, dependency update, or allocator replacement.

## Changes

- `f6d8deb`: removed 197 tracked test files and the regression workflow, ignored local tests and lint/test caches, excluded tests from Ruff, and recorded the policy in AGENTS.md. Vendored runtime code and benchmark utilities remain.
- `79c8059`: relocated shared performance helpers into their existing LoRA, VAE, GGUF, INT8, text-processing, and transfer subsystems. The older `remaining_performance`, `packed_weight_merge`, and `native_allocation_plan` module paths remain as compatibility entry points. Existing core call sites continue to use those paths. Public function signatures, configuration keys, and legacy CLI names were not intentionally removed.
- `ea535f1`: scanned 184 fork-added Python files; whitespace corrections in 70 files.
- `cff1942`: scanned 123 modified existing Python files against upstream; whitespace corrections in 48 files, restricted to lines not present in upstream.
- Follow-up: reviewed 32 changed JavaScript files and applied targeted spacing corrections in the image viewer, documented legacy gallery hooks, and refined remaining compact Python formatting and contributor guidance.

## Review and compatibility limits

The style passes are conservative token-preserving whitespace edits, not a full Ruff/Black run or comprehensive semantic audit. The subsystem consolidation intentionally keeps compatibility wrappers rather than deleting importable modules. Keeping imports and signatures does not prove compatibility with arbitrary extension monkey patches, reflective code, or private implementation dependencies. Legacy aliases, vendored runtime components, and historical documentation were kept when removal was not demonstrably safe.

Remote Git objects, diffs, and branch updates were inspected through the GitHub connection. A local checkout could not be obtained because direct GitHub access from the execution environment failed. Ruff/Black were unavailable; no CPU, GPU, UI, or extension runtime tests were executed. The repository test suite and regression workflow remain removed as requested.
