# Neo CLI arguments

This page lists launch arguments added or changed by Forge Neo relative to the upstream Forge Classic CLI. Upstream arguments keep their upstream behavior and documentation.

For a full guide to the multi-GPU options, automatic placement, sharding and replica execution, see [Multi-GPU guide](multi-gpu.md).

## Performance modes

| Argument | Description |
| --- | --- |
| `--disable-auto-performance` | Disable the automatic hardware/performance profile for troubleshooting. |
| `--experimental` | Enable newer experimental optimizations (memory, transfer, graph, compiler and related paths). Compatibility aliases: `--experimental-performance`, `--experimental-comfy-memory`. |

Automatic mode selects guarded optimizations from backend, compute capability, runtime facilities, VRAM and host RAM. `--experimental` opts into newer paths that remain individually guarded by hardware and workload checks.

## Experimental feature flags

| Argument | Description |
| --- | --- |
| `--experimental-resident-stage-graphs` | With `--experimental`, enable testing of a dense resident CUDA block graph for supported Wan or Qwen Image 2.1 models. |
| `--experimental-staged-weight-graphs` | With `--experimental` and `--experimental-resident-stage-graphs`, test a bounded fixed-address mirror of one CPU-offloaded native block. |
| `--experimental-gds-checkpoint` | With `--experimental`, use optional KvikIO/cuFile storage for eligible Linux CUDA checkpoint destinations. |
| `--experimental-complex-adapter-bypass` | With `--experimental`, test factorized additive LoHa/LoKr execution instead of merging a dense weight. |

## Memory and residency

| Argument | Description |
| --- | --- |
| `--cuda-allocator {native,async,expandable}` | Select the CUDA allocator override. `native` keeps the default PyTorch allocator behavior; `async` uses the async allocator; `expandable` enables expandable segments. |
| `--residency-plan PATH` | Optional checkpoint-specific trace-guided residency plan. See [Single-GPU performance profiles](../performance/single-gpu-performance.md). |
| `--aimdo` | Use the optional AIMDO VBAR backend for CPU-offloaded native weights. Requires an installed compatible `comfy-aimdo` package, PyTorch 2.8+, CUDA 12.8+ and a single CUDA device. Falls back to the ordinary backend if unavailable or if the device feasibility check fails. |

The legacy `--cuda-malloc` and `--expandable-segments` flags are accepted as deprecated allocator aliases: `--cuda-malloc` selects `async`, and `--expandable-segments` selects `expandable` unless `--cuda-allocator` is explicitly supplied. Retired per-feature performance switches are accepted with a warning but are ignored; use the automatic profile or `--experimental`.

## Multi-GPU and parallel execution

| Argument | Description |
| --- | --- |
| `--multi-gpu [CUDA_ID]`, `--multi-gpu-anima [CUDA_ID]` | Automatically use a second CUDA device (default `1`) for compatible models. Unless `--multi-gpu-sharding` is set, this enables automatic replica/sharding selection and the parallel CFG/batch flags for that device. |
| `--multi-gpu-auto` | Choose replicas or model sharding when the model loads. |
| `--multi-gpu-sharding` | Use model sharding instead of automatic replica selection. |
| `--multi-gpu-split {balanced_memory,prefer_primary}` | Select the memory-balanced or primary-biased split for sharded execution (default `balanced_memory`). |
| `--parallel-cfg CUDA_ID` | Evaluate CFG branches on an independent GPU replica at the given CUDA device index. |
| `--parallel-batch CUDA_ID` | Split eligible CFG-1 image batches across an independent GPU replica at the given CUDA device index. |
| `--parallel-batch-adaptive` | Measure and adjust parallel batch splitting during sampling. |
| `--parallel-cfg-keep-resident` | Keep an idle parallel CFG replica resident when possible; it remains eligible for memory eviction. |

Selected text-encoder and VAE devices can still be set with the upstream `--text-enc-device DEVICE` and `--vae-device DEVICE` options.

## VAE precision options

| Argument | Description |
| --- | --- |
| `--fp8_e4m3fn-vae` | Store eligible VAE convolution/linear weights in FP8 E4M3FN while keeping computation in the selected VAE dtype. |
| `--fp8_e5m2-vae` | Store eligible VAE convolution/linear weights in FP8 E5M2 while keeping computation in the selected VAE dtype. |