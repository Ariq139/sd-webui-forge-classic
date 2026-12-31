# Multi-GPU guide

Forge Neo supports multi-GPU execution across an arbitrary number of visible CUDA devices for eligible models. Multi-GPU is opt-in: launching with `--multi-gpu` selects **all visible CUDA GPUs** by default. Without a multi-GPU option, the denoiser uses the ordinary single-GPU path.

Multi-GPU execution is separate from normal single-GPU behavior:

- Native denoiser, text-encoder and VAE execution use component-local performance profiles for their actual devices. Placing an auxiliary component elsewhere no longer blanket-disables the independent denoiser's guarded optimizations.
- Actual sharded and replicated forwards retain conservative device-local paths. Process-wide pinned-weight registration and unscoped paths remain conservative for multi-device configurations; shared cross-device ownership is not assumed safe.
- `--text-enc-device` and `--vae-device` independently place components and do not enable denoiser sharding or replication.

## Modes at a glance

| Mode | What it does | Best suited for |
| --- | --- | --- |
| **Sharding** | Places contiguous denoiser stage groups on multiple CUDA devices, optionally staging CPU-offloaded blocks. | Models too large to keep a complete copy on every selected GPU. |
| **Replicas** | Keeps independent complete denoisers on participating GPUs; splits CFG branches and/or image batches. | Compatible models that fit as complete replicas, with independent work to distribute. |
| **Component placement** | Keeps the denoiser on its primary device while assigning the text encoder and/or VAE separately. | Separating encoder/VAE memory from denoiser memory. |
| **Single-device fallback** | Uses ordinary single-GPU execution when automatic multi-GPU is unavailable or unsupported. | Small workloads or configurations that cannot safely use distributed execution. |

## Devices and indexes

- With `--multi-gpu` or `--multi-gpu all`, every visible CUDA device is selected. The current primary device is included automatically.
- To restrict the group, pass additional CUDA indexes: `--multi-gpu 1,2,3` selects four devices if the primary is `cuda:0`. A single index such as `--multi-gpu 2` remains valid.
- Indexes are logical CUDA indexes **after** visibility restrictions such as `CUDA_VISIBLE_DEVICES` or `--gpu-device-id`, not PCI bus numbers. The primary is normally `cuda:0` in the visible set.
- Explicit indexes must be distinct, non-negative, available, and different from the primary. Their order determines the shard order; replicas may be reordered by available memory and assigned workload.
- An all-device request with no additional visible CUDA device falls back to normal execution. An invalid explicit selection is declined in automatic mode.
- Selection does not guarantee utilization of every GPU for every request. Replica execution allocates only as many GPUs as there are independent predictions; sharding requires at least one stage per participating GPU.

## Arguments

### Automatic selection

| Argument | Description |
| --- | --- |
| `--multi-gpu [CUDA_IDS]` | Select all visible CUDA GPUs by default; optionally pass `all` or comma-separated additional indexes. Unless forced sharding is selected, enables automatic placement, parallel CFG/batch, adaptive batch splitting and keep-resident behavior. |
| `--multi-gpu-auto` | Choose replicas or model sharding when the model loads; uses all visible CUDA GPUs if no selection is supplied. |
| `--multi-gpu-sharding` | Force sharding instead of automatic replica selection; uses all visible CUDA GPUs if no selection is supplied. |
| `--multi-gpu-split {balanced_memory,prefer_primary}` | Shard placement policy. `balanced_memory` (default) minimizes peak device memory utilization; `prefer_primary` biases the partition toward the primary GPU. |

### Replica execution

| Argument | Description |
| --- | --- |
| `--parallel-cfg [CUDA_IDS]` | Parallelize conditional/unconditional predictions and eligible image slices on independent replicas. Defaults to all visible CUDA GPUs. |
| `--parallel-batch [CUDA_IDS]` | Split eligible CFG-1 image batches across independent replicas. Defaults to all visible CUDA GPUs. |
| `--parallel-batch-adaptive` | Measure the current request and test a neighboring batch allocation if memory permits. |
| `--parallel-cfg-keep-resident` | Keep idle replicas resident when possible; they remain eligible for ordinary memory eviction. |

The replica options may be used directly without automatic multi-GPU. CFG execution uses `--parallel-cfg`; CFG-1 batch execution uses `--parallel-batch` when both selections are compatible. All selection arguments accept a single index, a comma-separated list, or `all`.

### Component placement

| Argument | Description |
| --- | --- |
| `--text-enc-device DEVICE` | Load and execute the text encoder on the given device, for example `cuda:1`. |
| `--vae-device DEVICE` | Load and execute the VAE on the given device, for example `cuda:2`. |

These are independent of denoiser sharding/replication. Normal CPU offload and VRAM-mode rules still apply.

## How it works

### Automatic selection

```text
--multi-gpu [all | CUDA_IDS]
           |
           v
Resolve visible CUDA devices and primary
           |
           v
Check model compatibility, VRAM on each GPU, host RAM
           |
           +-- complete replicas feasible --> replica execution
           |                                  |-- CFG > 1: cond/uncond work
           |                                  `-- CFG = 1: image batch slices
           |
           +-- sharding supported ---------> contiguous stage placement
           |                                  `-- CPU staging if needed
           |
           `-- neither path eligible ------> ordinary single GPU
```

At model load, automatic mode estimates checkpoint storage plus inference reserve on each selected GPU. The primary must fit a complete replica; other GPUs are candidates. A smaller viable subset can be used even if one selected GPU cannot fit a copy, and host RAM limits the number of additional copies.

At sampling time, the planner rechecks live model and patch size, available VRAM and host RAM, device precision and the number of independent predictions. It selects the largest feasible balanced worker group containing the primary, preferring spare VRAM among secondary candidates and retaining a matching warm group when feasible. It charges each worker for its actual image slice, with extra gather/CFG workspace on the primary. The full group is loaded with individual device reserves, then residency and headroom are checked again. If the replica path is declined, the full ordinary sampling reserve is restored before normal execution.

Worker admission includes architecture-specific activation and conditioning floors. Compiled conditioning token bounds and changed workload geometry are checked before prediction. Incompatible cached replicas are released before a fresh cold-memory admission check. If cloning or placement fails recoverably, progressively smaller viable worker groups are attempted before automatic sharding or ordinary offloading. No denoiser forward or extension callback is replayed by the placement retry.

Replica-capable automatic models retain an ordinary patcher owner even if their initial memory snapshot favors sharding. A later request can reconsider replica placement; a working shard is kept if even reclaiming it would not make a replica group feasible. Switching requires successful shard teardown and a fresh live-memory check. Forced sharding stays forced, and architectures without the replica contract keep their existing placement path.

If the replica path is declined after conditioning changes, the ordinary full-workload reservation is restored before any native prediction. Fatal device or transfer-ownership errors propagate rather than authorizing a fallback. If automatic sharding cannot fit, ordinary single-device CPU offloading is the fallback. Memory estimates are conservative, not a guarantee that a later generation will fit.

### Replicas: parallel predictions

Each active GPU owns a separate complete denoiser with independent model/LoRA state. The primary retains sampler ownership. Independent predictions run concurrently; outputs return to the primary in original image order before the sampler combines CFG predictions or advances the next step.

For four selected GPUs and a CFG-1 batch of seven images:

```text
Primary / GPU 0    images 1-2  ----+
GPU 1              images 3-4  ----+
GPU 2              images 5-6  ----+--> gather 1-7 on primary --> next step
GPU 3              image  7    ----+
```

For four GPUs, CFG > 1, batch size two:

```text
GPU 0   conditional image 1    ----+
GPU 1   conditional image 2    ----+--> conditional predictions
GPU 2   unconditional image 1  ----+
GPU 3   unconditional image 2  ----+--> unconditional predictions
                                        |
                                        v
                              CFG combine on primary
```

With batch size one there is only one CFG-1 prediction, or two independent CFG predictions. Replica mode therefore uses one or at most two GPUs for those workloads, regardless of the selected device count. Increasing the batch size creates more independent work, up to the available GPU count. This is not tensor-parallel acceleration of an individual prediction.

Adaptive CFG-1 batch splitting begins with a near-even allocation. It measures branch timings and may transfer one image from a slower worker to a faster one if that neighboring allocation fits memory. It keeps the alternative only when measured step time improves sufficiently; an adaptive-trial OOM discards that decision and retries the balanced allocation. Cached decisions are scoped to workload shape, dtype, conditioning signature, ordered devices and model patch revision, with memory rechecks before reuse.

### Sharding: distributed model capacity

Instead of duplicating the model, sharding assigns each GPU a contiguous range of the denoiser's ordered stages. The primary owns fixed non-stage weights and final output processing. For example, one possible four-GPU partition is:

```text
Primary / GPU 0: input + stages 0..7
                     |
                     v
GPU 1:                   stages 8..15
                     |
                     v
GPU 2:                   stages 16..23
                     |
                     v
GPU 3:                   stages 24..31
                     |
                     v
Primary / GPU 0: output head + sampler
```

Actual stage counts and boundaries depend on the model, available VRAM, and reserve requirements. Shards execute **sequentially**; intermediate tensors move at each boundary. The planner:

1. Budgets fixed weights, activation/workspace reserves and patch/casting scratch on each GPU.
2. Finds feasible contiguous partitions with at least one stage per selected device, minimizing peak budget utilization or favoring the primary according to the chosen policy.
3. If resident placement fails and CPU staging is supported, considers whole-block offloading while reserving staging capacity on the owning device. It prefers less offloaded weight data.
4. On eligible experimental same-architecture configurations, may refine the partition using SM-count-based compute estimates within a small memory-utilization allowance.
5. Validates parameter and buffer residency, installs supported staging hooks and tracks all participating devices for eviction and recovery.

Before cold placement, the patcher reclaims idle models only on selected devices lacking inference/patch headroom. If resident placement still fails, the memory manager retries after reclaiming unused models on all participating devices before considering supported CPU staging.

Sharding increases usable model capacity but is not simultaneous computation across all GPUs. Inter-device transfers, CPU staging and heterogeneous hardware may reduce throughput. A model fitting on one GPU can be faster there.

## Compatibility and memory

### Sharding

- Supported stage-wise model families include eligible Anima, Krea, Flux/Flux2, Chroma, UNet, MOSS, Qwen Image/Qwen Image 2.1, Wan, Lumina/Z-Image and PiD implementations.
- CPU offloading must remain available. Unsupported architectures, object patches or incompatible stage-offload callbacks can prevent sharded execution.
- Nunchaku models are not supported by the multi-GPU denoiser path.
- Fixed weights on the primary, per-GPU inference headroom and staging reservations reduce usable model capacity; summed VRAM is not a guaranteed usable budget.

### Replicas

- Independent CPU-first cloning requires enough host RAM for every additional active copy plus patch state and a safety margin.
- The loader rejects unsupported patcher states, hooks, ControlNet links, additional model patchers, custom LoRA functions/wrappers, incompatible extensions and unsupported precision/quantization state rather than sharing mutable state.
- CFG-1 batching and N-way CFG require eligible condition shapes and compatible model options. Complex conditioning uses the ordinary sampler.
- Explicit FP32/FP16/BF16 choices are respected for multi-device compute. BF16 requires native support on each participating GPU; automatic selection can omit incompatible secondaries. Forced sharding rejects a precision-incompatible device group instead of silently changing an explicit dtype. For non-explicit choices the loader negotiates a common supported compute dtype, independent of quantized storage.
- Warm replicas can be retained across matching requests and reused while their model/patch revision and selected device group match. They remain subject to normal eviction; a changed device count or patch revision can rebuild the group.
- Replica selection maximizes the feasible worker count under the current balanced slice geometry, not measured throughput across every possible subset. Adaptive split profiling remains a separate policy. Sharding still uses the selected compatible stage devices. Runtime replanning is limited to native replica-capable models and the precision/quantization contract established at loading; it does not benchmark every possible execution mode.

## Example launch configurations

Place arguments in `COMMANDLINE_ARGS` in `webui-user.bat` or `webui-user.sh`, or pass them directly to `launch.py`.

```text
# Automatic mode: all visible CUDA GPUs
--multi-gpu

# Equivalent explicit spelling
--multi-gpu all

# Restrict the group to primary + GPU indexes 1, 2 and 3
--multi-gpu 1,2,3

# Backward-compatible explicit two-device selection
--multi-gpu 2

# Force sharding on all visible GPUs
--multi-gpu-sharding

# Force sharding on an explicit group
--multi-gpu 1,2,3 --multi-gpu-sharding --multi-gpu-split balanced_memory

# Prefer primary residency where feasible
--multi-gpu-sharding --multi-gpu-split prefer_primary

# Parallel CFG only, all visible GPUs
--parallel-cfg --parallel-cfg-keep-resident

# Parallel CFG-1 batches with adaptive allocation
--parallel-batch --parallel-batch-adaptive --parallel-cfg-keep-resident

# Explicit replica selection
--parallel-cfg 1,2,3 --parallel-batch 1,2,3

# Independent encoder/VAE placement
--text-enc-device cuda:1 --vae-device cuda:2

# Experimental features combined with sharding
--experimental --multi-gpu-sharding
```

## Selection and troubleshooting

- **Only one GPU was selected:** verify that CUDA exposes additional devices. `CUDA_VISIBLE_DEVICES` and `--gpu-device-id` can hide GPUs before selection.
- **Some GPUs are idle:** check batch size and CFG mode. Replica workers need independent predictions; small workloads cannot fill an arbitrarily large group.
- **Replicas were declined:** check supported model and conditioning, per-GPU free VRAM, aggregate host RAM for additional copies, and active extensions or patches. A smaller explicit device group may be appropriate.
- **Sharding failed:** check CPU offloading, available memory on each device, stage count, supported architecture and split policy. Automatic mode can fall back to a single GPU; forced sharding can fail.
- **Precision fell back:** one selected GPU may not support the model's precision or quantization layout.
- **Performance is lower:** compare warm end-to-end runs at the same model, resolution, batch size, CFG and steps. More GPUs do not guarantee higher throughput.
- **Very high VRAM/GPU-only modes:** sharding needs CPU offload state; use ordinary single-device execution if offloading is disabled.
- **Logs:** look for `Multi-GPU selected primary`, `Automatic multi-GPU selected`, replica readiness, `Parallel worker memory plan` (device, assigned image count, workspace MiB), stage-to-device placement, peer access and fallback messages.

## Implementation map

The multi-GPU subsystem lives in `backend/multi_gpu/`:

| Module | Responsibility |
| --- | --- |
| `devices.py` | CUDA index parsing, all-visible-device resolution and selection validation. |
| `planner.py` / `nd_planner.py` | Two-device and N-device contiguous placement and optional CPU-offload planning. |
| `layout.py` | Stage ownership and activation transfer boundaries. |
| `placement_policy.py` | Memory-feasible split ranking, conservative compute-aware refinement, peer capability and staging-window sizing. |
| `precision.py` | Common compute dtype negotiation and native device capability checks. |
| `selection.py` / `workload.py` | Checkpoint subset admission, live worker allocation and per-device workspace requirements. |
| `replicas.py` | Independent CPU-first replica cloning. |
| `parallel.py` / `nd_parallel.py` | Two-device and N-device prediction scheduling, batching and adaptive split profiling. |
| `batch_split_cache.py` | Reuse of validated adaptive allocation measurements. |
| `patcher.py` | Stage placement, CPU staging, residency and shard lifecycle. |
| `patches.py` / `residency.py` | Device-aware patch callbacks and parameter/buffer residency bookkeeping. |
| `stage_pipeline.py` | Shared ownership and read-only execution of supported temporarily staged/offloaded blocks. |

Integration points include `backend/args.py`, `backend/loader.py`, `backend/memory_management.py`, `backend/patcher/unet.py`, `backend/sampling/sampling_function.py`, and the supported denoisers in `backend/nn/`. See the [CLI argument reference](arguments.md).

N-device execution must be validated on the target hardware; this guide describes the implemented scheduling and placement policies, not measured scaling guarantees.
