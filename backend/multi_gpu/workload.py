"""Request-local replica admission, using the scheduler's exact slice sizes."""
import torch

from backend.multi_gpu.precision import compatible_devices
from backend.multi_gpu.replicas import replica_host_bytes
from backend.multi_gpu.selection import choose_workers, host_replica_slots, worker_counts


def worker_workspace(unet, x, count, primary, batch_mode):
    """Inference workspace before the memory manager adds its global reserve."""
    from backend import memory_management as mm, utils
    needed = unet.memory_required([count, *x.shape[1:]])
    needed += unet.extra_preserved_memory_during_sampling
    if unet.has_online_lora():
        needed += utils.nested_compute_size(
            unet.weight_wrapper_patches,
            element_size=utils.dtype_to_element_size(unet.model.computation_dtype))
    if primary:
        # Independent predictions are assembled in original batch order on
        # the primary. Reserve full-sized output/gather/CFG scratch there.
        needed += (3 if batch_mode else 4) * x.numel() * x.element_size()
    return max(0, needed)


def worker_reserve(unet, x, count, primary, batch_mode):
    from backend import memory_management as mm
    return max(mm.minimum_inference_memory(),
               worker_workspace(unet, x, count, primary, batch_mode) + mm.extra_reserved_memory())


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


def plan_live_workers(unet, devices, x, batch_mode, cached=()):
    from backend import memory_management as mm
    from backend.memory.recovery.memory_errors import fatal_cuda_error
    devices = live_replica_candidates(unet, devices)
    if len(devices) < 2:
        return (), ()
    cached = tuple(cached)
    previous = {p.load_device: p for p in cached}
    previous[unet.load_device] = unet
    available = {}
    for device in devices:
        try:
            owner = previous.get(device)
            missing = missing_weights(owner) if owner is not None else unet.model_size()
            available[device] = mm.get_free_memory(device) - 1.1 * missing
        except Exception as error:
            if fatal_cuda_error(error):
                raise
            mm.logger.warning("Skipping unavailable replica candidate %s", device)
    slots = host_replica_slots(mm.get_free_memory(torch.device("cpu")), replica_host_bytes(unet))
    # A matching warm group already owns its host/GPU copies. Clone admission
    # still rechecks actual RAM before each newly allocated copy.
    slots += sum(p.load_device in devices for p in cached)
    estimates = {}
    def reserve(count, primary):
        key = count, primary
        if key not in estimates:
            estimates[key] = worker_reserve(unet, x, count, primary, batch_mode)
        return estimates[key]
    group, counts = choose_workers(devices, available, x.shape[0], batch_mode, reserve, host_slots=slots)
    warm = (unet.load_device, *(p.load_device for p in cached))
    if len(warm) == len(group) and len(group) > 1 and all(d in devices for d in warm):
        warm_counts = worker_counts(x.shape[0], len(warm), batch_mode)
        if all(available.get(d, -1) >= reserve(n, i == 0)
               for i, (d, n) in enumerate(zip(warm, warm_counts))):
            return warm, warm_counts
    return group, counts
