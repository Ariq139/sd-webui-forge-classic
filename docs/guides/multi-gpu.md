# Multi-GPU guide

Forge Neo supports explicit two-GPU execution for eligible CUDA setups. An idle GPU is never enlisted automatically; multi-GPU use requires at least one of the launch options below.

Multi-GPU execution is separate from normal single-GPU behavior:

- Single-device automatic optimizations remain selected independently per device.
- Model-wide caches, pinned-weight registration, prefetch/recycling, packing and graph capture stay disabled for distributed or separate-device configurations; each participating device gets its own device-local performance profile.
- `--text-enc-device` and `--vae-device` can place individual components on another device without enabling denoiser sharding or replication.

## Modes at a glance

| Mode | What it does | Best suited for |
| --- | --- | --- |
| **Sharding** | Splits the denoiser into contiguous stage groups across two CUDA devices. Sequential stages execute on the device that owns them; blocks that do not fit can be staged from CPU memory. | Large denoisers that do not fit as a complete copy on both GPUs. |
| **Replicas** | Keeps two complete, independent copies of the denoiser, one per device. Work is parallelized with parallel CFG or parallel batch splitting. | Models that fit completely on both GPUs and support the replica path. |
| **Component placement** | Keeps the denoiser on the primary device while assigning the text encoder and/or VAE to another device. | Separating encoder/VAE memory from the denoiser without splitting the model. |
| **Single-device fallback** | Keeps the ordinary single-GPU path when a second device is unavailable, the model is unsupported, or memory checks decline multi-GPU. | Default safe behavior. |

```text
--multi-gpu [CUDA_ID]  (unless --multi-gpu-sharding)
        │
        ▼
   automatic choice
        ├─ both GPUs fit a full replica and replicas are supported ──► replicas
        │        ├─ CFG: parallel CFG
        │        └─ CFG-1 batch: parallel batch (adaptive optional)
        ├─ sharding is supported and feasible ───────────────────────► sharding
        └─ otherwise ────────────────────────────────────────────────► single GPU
```

## Devices and indexes

- `CUDA_ID` values are CUDA device indexes after any `CUDA_VISIBLE_DEVICES` / `--gpu-device-id` visibility restriction, not physical PCI bus numbers.
- Primary device is `cuda:0` by default (or the current visible CUDA device). Secondary devices must be distinct, indexed CUDA devices.
- `--multi-gpu [CUDA_ID]` defaults to secondary device `1` when the index is omitted.
- Automatic mode only probes devices explicitly selected by multi-GPU/component arguments. It does not probe or enlist unused GPUs.
- If the requested secondary device is missing or equals the primary, automatic multi-GPU falls back to one device.

## Arguments

### Automatic selection

| Argument | Description |
| --- | --- |
| `--multi-gpu [CUDA_ID]`, `--multi-gpu-anima [CUDA_ID]` | Use a second CUDA device (default `1`). Unless `--multi-gpu-sharding` is set, this enables automatic mode and sets parallel CFG/batch options for that device, adaptive batch splitting and keep-resident behavior. |
| `--multi-gpu-auto` | Ask the loader to choose replicas or sharding based on current memory and model support. Pair with a secondary device index (`--multi-gpu-anima ID` or `--multi-gpu ID`); it does nothing useful without a secondary index. |
| `--multi-gpu-sharding` | Use model sharding instead of automatic replica selection. With a secondary index (`--multi-gpu ID` or `--multi-gpu-anima ID`), sharding is selected directly. |
| `--multi-gpu-split {balanced_memory,prefer_primary}` | Sharding split policy. `balanced_memory` (default) minimizes peak device utilization; `prefer_primary` pushes more blocks toward the primary device when both fits are feasible. |

### Replica execution

| Argument | Description |
| --- | --- |
| `--parallel-cfg CUDA_ID` | Run CFG conditional and unconditional branches on independent complete model replicas at the secondary device index. |
| `--parallel-batch CUDA_ID` | Split an eligible CFG-1 image batch across two independent complete replicas. |
| `--parallel-batch-adaptive` | Measure a request and adjust the batch split between the balanced split and a neighboring split. |
| `--parallel-cfg-keep-resident` | Keep an idle CFG replica on its GPU when possible; it remains eligible for ordinary memory eviction. |

`--parallel-cfg` and `--parallel-batch` can be used directly without the automatic multi-GPU option. When both are relevant, `--parallel-cfg` takes precedence for CFG execution and `--parallel-batch` applies to eligible CFG-1 batches.

### Component placement

| Argument | Description |
| --- | --- |
| `--text-enc-device DEVICE` | Load and execute the text encoder on the given device, for example `cuda:1`. |
| `--vae-device DEVICE` | Load and execute the VAE on the given device, for example `cuda:1`. |

These are independent of denoiser sharding/replication. They are useful for component separation even with a single denoiser device. Normal CPU/offload and VRAM-mode rules still apply to the component placement.

## How automatic selection works

1. The loader checks that both requested CUDA devices are distinct and available and that the model class supports at least one multi-GPU path.
2. It estimates the full model storage requirement and compares it with currently free memory on both GPUs, including the inference reserve. Automatic replica placement also requires enough available host memory to create an independent CPU copy plus a safety margin.
3. If replica support is available and both GPUs can hold a complete copy, **replicas** are selected.
4. Otherwise, if the model supports sharding, **sharding** is selected.
5. If neither path is eligible or a memory check fails, it logs the reason and uses **single-device execution**.

The decision is based on current free memory, host RAM and runtime/model support, not a fixed GPU capacity table. Automatic replica setup can still fall back to sharding when replica creation is declined at runtime.

## Sharding

Sharding splits the denoiser's ordered blocks at a contiguous boundary:

- The primary device owns blocks before the split; the secondary owns blocks after it.
- The planner accounts for fixed non-block weights, activation/workspace reserves and currently available memory on each device.
- If a contiguous resident partition cannot fit, whole blocks can be offloaded to CPU and staged to the owning GPU as forward passes reach them, reserving staging room so one block can be held per device.
- When the two GPUs are the same architecture and have different SM counts, a conservative compute-aware adjustment may move the split within feasible candidates only if it does not worsen memory utilization beyond a narrow allowance.
- `--multi-gpu-split prefer_primary` biases placement to the primary device; `balanced_memory` favors the most balanced feasible split.
- Stage staging/offload hooks are installed only for supported stage-wise model classes; unsupported architectures keep the single-device path.
- Sharding requires CPU model offloading to remain available. It is not available for Nunchaku models.

Sharding is sequential across the split boundary: activations cross between the devices at the boundary and blocks are not executed concurrently across both GPUs. A model that fits on one GPU is normally faster without sharding.

## Replicas and parallel execution

Replicas are two complete copies of the denoiser, one on each GPU:

- Replica creation requires the source model to be on CPU, enough host memory for an independent copy plus patch state and a safety margin, and enough free memory on both GPUs.
- The replica loader rejects unsafe or unsupported state instead of sharing mutable state: hooks, additional model patchers, ControlNet links, custom LoRA functions, custom online wrappers, unsupported patcher state, unsupported quantized/custom parameters and incompatible FP8/BF16 capabilities cause a decline or fallback.
- Replica precision is chosen conservatively for both devices: explicit FP32 is preserved; BF16 is used only when both devices genuinely support it; otherwise a common supported dtype such as FP16 or FP32 is selected. The sharded path preserves FP32 and avoids FP16 when the model does not support it.
- Quantized models can relax a per-device full-precision fallback only where the device combination supports the layout; existing user precision flags remain authoritative.

`ParallelCFG` runs the two timestep predictions concurrently on the two independent replicas. `ParallelBatch` instead splits one CFG-1 batch across replicas and is only admitted for eligible condition shapes, batch size at least two and compatible model options; otherwise execution falls back to the ordinary path. Adaptive batch splitting profiles a balanced split and a neighboring split for the request shape and reuses the result for matching workloads.

Nunchaku models are not supported by multi-GPU execution. Explicit BF16 UNet overrides also decline the automatic replica path.

## Component placement

Use `--text-enc-device` and `--vae-device` when the denoiser should stay single-device but the other components should live elsewhere:

```text
--text-enc-device cuda:1 --vae-device cuda:1
```

The selected devices are independently probed for capability and memory; they are not added to the performance profile of unused devices. If no explicit device is given, Neo follows its normal VRAM-mode, text-encoder and VAE placement defaults.

## Example launch configurations

Place arguments in the `COMMANDLINE_ARGS` variable of `webui-user.bat`, or pass them directly to `launch.py`.

```text
# Automatic two-GPU mode using secondary device 1
--multi-gpu

# Explicit secondary device index
--multi-gpu 2

# Force sharding with a chosen split policy
--multi-gpu 1 --multi-gpu-sharding --multi-gpu-split balanced_memory
--multi-gpu 1 --multi-gpu-sharding --multi-gpu-split prefer_primary

# Automatic mode without the shorthand-side-effects
--multi-gpu-anima 1 --multi-gpu-auto

# Parallel CFG replicas only
--parallel-cfg 1 --parallel-cfg-keep-resident

# Parallel batch splitting with adaptive split selection
--parallel-batch 1 --parallel-batch-adaptive --parallel-cfg-keep-resident

# Separate encoder/VAE placement
--text-enc-device cuda:1 --vae-device cuda:1

# Experimental features combined with multi-GPU
--experimental --multi-gpu 1 --multi-gpu-sharding
```

## Selection and troubleshooting

- **It stayed on the GPU:** check the startup log for `Automatic multi-GPU selected …` or `Using automatic model sharding after replica setup failed`. Unsupported classes, invalid/distinct-device indexes, CPU-only mode or failed memory checks keep the single-device path.
- **Replicas were declined:** verify that the model family is supported by the replica path, the model is fully on CPU when cloned, both GPUs have enough free VRAM, host RAM has room for a second model copy, and hooks/ControlNet/extension patch state are not active.
- **Sharding failed:** check that both GPUs are distinct CUDA devices, CPU offloading is available, and the model class supports stage-wise sharding. Use `--multi-gpu-split balanced_memory` if one device is much smaller.
- **BF16 or quantization fell back:** one device may not support the model's storage/computation layout; Neo conservatively avoids incompatible compute paths. Explicit FP32 keeps the sharded path conservative.
- **Only one device is visible:** verify `CUDA_VISIBLE_DEVICES`, `--gpu-device-id`, and that the secondary `CUDA_ID` exists after visibility filtering.
- **Very high VRAM / GPU-only modes:** sharding requires CPU offload state; use ordinary single-GPU placement if the model is fully resident.

## Implementation map

The multi-GPU subsystem lives in `backend/multi_gpu/`:

| Module | Responsibility |
| --- | --- |
| `planner.py` | Contiguous two-device split and optional whole-block CPU offload planning. |
| `placement_policy.py` | Feasible-split utilization, conservative compute-aware refinement, peer capability reporting and staging-window sizing. |
| `precision.py` | Conservative replica/shard compute dtype selection and automatic mode decision from live memory. |
| `replicas.py` | Independent CPU-first replica cloning and paired replica ownership for compatible models. |
| `parallel.py` | `ParallelPredictions`, `ParallelCFG`, `ParallelBatch` and adaptive batch-split profile support. |
| `patcher.py` | `ShardedModelPatcher` stage placement, CPU staging hooks and shard lifecycle. |
| `patches.py` / `residency.py` | Device-aware patch callbacks and logical parameter residency bookkeeping. |
| `batch_split_cache.py` | Reuse of adaptive batch-split measurements keyed by workload. |
| `krea_stage_pipeline.py` | Stage pipeline ownership for supported temporary/offloaded stage execution. |

Related integration points are `backend/args.py`, `backend/loader.py`, `backend/memory_management.py`, `backend/patcher/unet.py`, `backend/sampling/sampling_function.py`, and the CLI reference in [arguments.md](arguments.md).