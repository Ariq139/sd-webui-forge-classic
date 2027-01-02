"""Request-local replica admission using actual worker geometry and ownership."""
import torch

from backend.multi_gpu.precision import compatible_devices
from backend.multi_gpu.replicas import replica_host_bytes
from backend.multi_gpu.selection import choose_workers, host_replica_slots, worker_counts


def condition_token_bound(unet, *conditions):
    """Krea context is [batch, tokens, taps, width]; never guess from characters."""
    from backend.batch_admission import uses_specialized_batch_policy
    if not uses_specialized_batch_policy(unet.model.diffusion_model):
        return None
    from backend.model_specific.krea.krea_txt2img import current_text_sampling
    state = current_text_sampling()
    lengths = [state.tokens] if state is not None and state.patcher is unet else []
    for branch in conditions:
        for item in branch or ():
            condition = item.get("model_conds", {}).get("c_crossattn")
            tensor = getattr(condition, "cond", None)
            if isinstance(tensor, torch.Tensor) and tensor.ndim == 4 and tuple(tensor.shape[-2:]) == (12, 2560):
                lengths.append(tensor.shape[1])
    return max(lengths, default=None)


def inference_workspace(unet, shape, device, text_tokens=None, *, replica=False):
    """Retain the architecture's activation and long-prompt placement floors."""
    from backend import memory_management as mm
    from backend.batch_admission import uses_specialized_batch_policy
    base = unet.memory_required(list(shape))
    dit = unet.model.diffusion_model
    if not uses_specialized_batch_policy(dit):
        from backend.execution.workspace.batch_admission import native_batch_guarded
        from backend.memory.pressure.adaptive_policy import incremental_batch_reserve
        guarded = (not replica and native_batch_guarded(dit, shape, device, base,
                                                         missing_weights=missing_weights(unet)))
        if guarded:
            base = incremental_batch_reserve(base, unet.memory_required([1, *shape[1:]]),
                                             max(0, mm.minimum_inference_memory(device) - mm.extra_reserved_memory()))
        return base, guarded, 0
    from backend.model_specific.krea.krea_batch_policy import (
        activation_reserve, estimate_extra, limited_krea_batch,
    )
    from backend.model_specific.krea.krea_txt2img import live_reserve
    element = mm.dtype_size(unet.model.computation_dtype)
    if replica and text_tokens is None:
        # Before conditioning is compiled, use the existing conservative
        # prompt floor; recheck the actual bound before any prediction.
        text_tokens = 1024
    live = 0
    if text_tokens is not None:
        live = live_reserve(shape, dit.patch, dit.first.out_features,
                            dit.blocks[0].mlp.gate.out_features, element, text_tokens)
        base = max(base, live)
    if replica:
        # Allocation safety must not disappear when replica execution
        # suppresses speculative single-owner optimizations.
        from backend.args import args
        guarded = (device.type == "cuda" and shape[0] > 1
                   and not any(getattr(args, key, False) for key in ("gpu_only", "highvram", "novram")))
    else:
        from backend.single_gpu_fastpaths import single_gpu_flag
        available = (max(0, mm.get_free_memory(device) - missing_weights(unet))
                     if device.type == "cuda" and shape[0] > 1 and single_gpu_flag("memory_safeguards")
                     else None)
        guarded = limited_krea_batch(dit, shape, device, text_tokens=text_tokens or 1024,
                                     element_size=element, available=available)
    if guarded:
        extra = estimate_extra(dit, shape, element,
                               text_tokens=text_tokens if text_tokens is not None else 1024)
        base = activation_reserve(base, max(0, mm.minimum_inference_memory(device) - mm.extra_reserved_memory()), extra)
    return base, guarded, live


def worker_workspace(unet, x, count, primary, batch_mode, device=None, text_tokens=None):
    from backend import utils
    device = unet.load_device if device is None else device
    needed, _, _ = inference_workspace(unet, [count, *x.shape[1:]], device,
                                        text_tokens, replica=True)
    needed += unet.extra_preserved_memory_during_sampling
    if unet.has_online_lora():
        needed += utils.nested_compute_size(
            unet.weight_wrapper_patches,
            element_size=utils.dtype_to_element_size(unet.model.computation_dtype))
    if primary:
        needed += (3 if batch_mode else 4) * x.numel() * x.element_size()
    return max(0, needed)


def worker_reserve(unet, x, count, primary, batch_mode, device=None, text_tokens=None):
    from backend import memory_management as mm
    device = unet.load_device if device is None else device
    return max(mm.minimum_inference_memory(device),
               worker_workspace(unet, x, count, primary, batch_mode, device, text_tokens)
               + mm.extra_reserved_memory())


def missing_weights(patcher):
    resident = patcher.loaded_size() if patcher.current_device == patcher.load_device else 0
    return max(0, patcher.model_size() - resident)


def live_replica_candidates(unet, devices):
    from backend import memory_management as mm
    from backend.operations import ForgeOperationsFP8
    model = unet.model
    dtype = model.computation_dtype
    devices = compatible_devices(devices, dtype)
    if not devices:
        return ()
    admitted = getattr(model.diffusion_model, "_forge_replica_candidate_indices", None)
    uses_bf16 = dtype == torch.bfloat16 or any(
        (getattr(module, "factory_kwargs", None) or {}).get("dtype") == torch.bfloat16
        for module in model.modules())
    if uses_bf16:
        devices = compatible_devices(devices, torch.bfloat16)
    if not devices:
        return ()
    fast_fp8 = any(isinstance(module, ForgeOperationsFP8.Linear) for module in model.modules())
    def allowed(device):
        return ((admitted is None or device.index in admitted)
                and (not fast_fp8 or mm.supports_fp8_compute(device)))
    if not allowed(devices[0]):
        return ()
    return (devices[0], *(d for d in devices[1:] if allowed(d)))


def plan_live_workers(unet, devices, x, batch_mode, cached=(), *,
                      max_workers=None, text_tokens=None, reclaim_shards=False):
    from backend import memory_management as mm
    from backend.memory.recovery.memory_errors import fatal_cuda_error
    devices = live_replica_candidates(unet, devices)
    if len(devices) < 2:
        return (), ()
    cached = tuple(cached)
    previous = {p.load_device: p for p in cached}
    previous[unet.load_device] = unet
    released = {}
    if reclaim_shards:
        # Preflight estimate only: never spend these bytes before detaching
        # the actual sharded owner and taking a fresh memory snapshot.
        for tensor in (*unet.model.parameters(), *unet.model.buffers()):
            if tensor.device.type == "cuda":
                released[tensor.device] = released.get(tensor.device, 0) + tensor.numel() * tensor.element_size()
    available = {}
    for device in devices:
        try:
            owner = previous.get(device)
            missing = (unet.model_size() if owner is None or reclaim_shards and owner is unet
                       else missing_weights(owner))
            available[device] = mm.get_free_memory(device) + released.get(device, 0) - 1.1 * missing
        except Exception as error:
            if fatal_cuda_error(error):
                raise
            mm.logger.warning("Skipping unavailable replica candidate %s", device)
    host_free = mm.get_free_memory(torch.device("cpu")) - sum(released.values())
    slots = host_replica_slots(host_free, replica_host_bytes(unet))
    slots += sum(p.load_device in devices for p in cached)
    estimates = {}
    def reserve(device, count, primary):
        key = device, count, primary
        if key not in estimates:
            estimates[key] = worker_reserve(unet, x, count, primary, batch_mode, device, text_tokens)
        return estimates[key]
    group, counts = choose_workers(devices, available, x.shape[0], batch_mode,
        lambda count, primary: reserve(devices[0], count, primary),
        host_slots=slots, max_workers=max_workers, device_reserve=reserve)
    warm = (unet.load_device, *(p.load_device for p in cached))
    if len(warm) == len(group) and len(group) > 1 and all(d in devices for d in warm):
        warm_counts = worker_counts(x.shape[0], len(warm), batch_mode)
        if all(available.get(d, -1) >= reserve(d, n, i == 0)
               for i, (d, n) in enumerate(zip(warm, warm_counts))):
            return warm, warm_counts
    return group, counts
