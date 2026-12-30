"""Conservative Krea batching policy for constrained CUDA devices.

Native INT8 layout/dispatch and requested batch geometry stay unchanged.
The reserve is an estimate, not a measured CUDA workspace guarantee.
"""
from contextlib import contextmanager
from contextvars import ContextVar

MIB = 1024 ** 2
LIMITED_VRAM = int(8.5 * 1024 ** 3)
_BATCH = ContextVar("forge_krea_batch_guard", default=False)
_MODE = ContextVar("forge_krea_batch_mode", default="strict")
_WORKSPACE = ContextVar("forge_krea_batch_workspace", default=None)
_BATCH_FEATURES = ("remaining_experiments", "shared_activation_quantization",
                   "native_int8_mlp_activation", "pack_int8_gate_up",
                   "pack_int8_qkv", "weight_prefetch_mib", "adaptive_prefetch",
                   "reuse_prefetch_buffers", "krea_reference_cache",
                   "resident_denoiser_graph_mib", "krea_hot_residency",
                   "cuda_stream", "shared_qkv_output", "krea_comfy_memory",
                   "krea_resident_transfers", "krea_fit_packing", "krea_fit_text_fusion",
                   "krea_txt2img_bounded_swiglu", "krea_txt2img_modulation_cache", "krea_streamed_int8")
# CPU coalescing changes no GPU placement budget. Runtime admission is
# separate and still requires a live workspace and native INT8 operands.
_PLACEMENT_FEATURES = frozenset(("pack_int8_gate_up", "pack_int8_qkv"))
_BOUNDED_FEATURES = _PLACEMENT_FEATURES | frozenset(("shared_activation_quantization", "weight_prefetch_mib"))


def constrained_batch(batch, vram_bytes, *, enabled, explicit_mode=False):
    return enabled and not explicit_mode and batch > 1 and 0 < vram_bytes <= LIMITED_VRAM


def extra_activation_bytes(shape, patch, width, mlp_width, element_size, *, text_tokens=1024):
    """Incremental per-block live activation estimate relative to batch one."""
    if (len(shape) not in (4, 5) or shape[0] <= 1 or min(shape) <= 0
            or min(patch, width, mlp_width, element_size) <= 0
            or len(shape) == 5 and shape[2] != 1):
        return 0
    h, w = shape[-2:]
    tokens = ((h + patch - 1) // patch) * ((w + patch - 1) // patch) + text_tokens
    # Residual, normalized input, projection/gate/output and two wide MLP
    # activations. Avoid reserving every transformer block simultaneously.
    return (shape[0] - 1) * tokens * (4 * width + 2 * mlp_width) * element_size


def activation_reserve(base_estimate, minimum, extra):
    return max(base_estimate, minimum + extra) if extra > 0 else base_estimate


def limited_krea_batch(model, shape, device):
    from backend.args import args
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.nn.krea import SingleStreamDiT
    import torch
    if (type(model) is not SingleStreamDiT or device.type != "cuda" or len(shape) not in (4, 5)
            or len(shape) == 5 and shape[2] != 1 or shape[0] <= 1
            or not single_gpu_flag("memory_safeguards")):
        return False
    # Avoid allocator statistics / driver free-memory queries on every
    # denoiser forward. Device properties are fixed for this process.
    return constrained_batch(shape[0], torch.cuda.get_device_properties(device).total_memory,
                             enabled = True, explicit_mode=any(getattr(args, name, False)
                             for name in ("gpu_only", "highvram", "novram")))


def estimate_extra(model, shape, element_size, *, text_tokens=1024):
    return extra_activation_bytes(shape, model.patch, model.first.out_features,
                                  model.blocks[0].mlp.gate.out_features, element_size, text_tokens=text_tokens)


def batch_guard_active():
    return _BATCH.get()


@contextmanager
def batch_guard(enabled, *, mode="strict"):
    if not enabled:
        yield
        return
    if mode not in ("strict", "placement", "bounded"):
        raise ValueError("Invalid Krea batch guard mode")
    from backend.performance.performance_profile import suppress_features
    allowed = _BOUNDED_FEATURES if mode == "bounded" else _PLACEMENT_FEATURES if mode == "placement" else frozenset()
    # Nested scopes may suppress more features, never undo an outer guard.
    if batch_guard_active() and _MODE.get() != "bounded":
        mode = "strict"
        allowed = frozenset()
    token = _BATCH.set(True)
    mode_token = _MODE.set(mode)
    try:
        with suppress_features(name for name in _BATCH_FEATURES if name not in allowed):
            yield
    finally:
        _MODE.reset(mode_token)
        _BATCH.reset(token)


def bounded_batch_active():
    return batch_guard_active() and _MODE.get() == "bounded"


def workspace_margin(rows, width, mlp_width, element_size):
    """Reserve the next native block's live activations and one large INT8 weight."""
    if min(rows, width, mlp_width, element_size) <= 0:
        return None
    # Include two model-width and two MLP-width activations, a native
    # weight transfer, and a fixed allocator/kernel safety margin.
    return max(512 * MIB, rows * (2 * width + 2 * mlp_width) * element_size
               + max(width * mlp_width, width * width) + 128 * MIB)


def workspace_allowance(capacity, free, margin, charged=0):
    if margin is None:
        return 0
    return max(0, min(max(0, int(capacity) - max(0, int(charged))),
                      max(0, int(free) - int(margin))))


class BatchWorkspace:
    def __init__(self, device, margin, session=None):
        self.device = device
        self.margin = margin
        self.session = session
        self.failed = False

    @property
    def ready(self):
        return (self.margin is not None and not self.failed
                and not getattr(self.session, "batch_acceleration_failed", False))


@contextmanager
def batch_workspace(device, rows, width, mlp_width, element_size):
    if not bounded_batch_active():
        yield
        return
    from backend.memory.transfer.prefetch_runtime import current_prefetch_session
    state = BatchWorkspace(device, workspace_margin(rows, width, mlp_width, element_size),
                           current_prefetch_session())
    token = _WORKSPACE.set(state)
    try:
        yield
    finally:
        _WORKSPACE.reset(token)


def batch_workspace_ready(device=None):
    state = _WORKSPACE.get()
    return (bounded_batch_active() and state is not None and state.ready
            and (device is None or state.device == device))


def batch_optional_allowance(device, capacity, charged=0):
    if not batch_workspace_ready(device):
        return 0
    import torch
    return workspace_allowance(capacity, torch.cuda.mem_get_info(device)[0],
                               _WORKSPACE.get().margin, charged)


def decline_batch_acceleration():
    state = _WORKSPACE.get()
    if state is not None:
        state.failed = True
        if state.session is not None:
            state.session.batch_acceleration_failed = True


def optional_failed(feature):
    from backend.memory.transfer.prefetch_runtime import current_prefetch_session
    session = current_prefetch_session()
    return session is not None and feature in session.failed_optional_features


def try_readonly_optional(run, *, feature=None, cleanup=None):
    """Decline a read-only fast path on allocation OOM, outside CUDA capture."""
    import torch
    if feature is not None and optional_failed(feature):
        return None
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return run()
    try:
        return run()
    except torch.cuda.OutOfMemoryError:
        # Drop the failed frame before the caller retries the ordinary path.
        pass
    if feature is not None:
        from backend.memory.transfer.prefetch_runtime import current_prefetch_session
        session = current_prefetch_session()
        if session is not None:
            session.failed_optional_features.add(feature)
    if cleanup is not None:
        cleanup()
    return None


def try_batch_optional(run, *, feature=None, cleanup=None):
    """Retry only a read-only optional operation, never an in-place model block."""
    if not batch_guard_active():
        return try_readonly_optional(run, feature=feature, cleanup=cleanup)
    if not batch_workspace_ready():
        return None
    import torch
    try:
        return run()
    except torch.cuda.OutOfMemoryError:
        # The failed frame is unwound; do not swallow unrelated CUDA errors.
        pass
    decline_batch_acceleration()
    if cleanup is not None:
        cleanup()
    return None


def conditioning_reserve(prompt, minimum):
    """Short text-only prompts need less than the old fixed 4 GiB reserve."""
    if not isinstance(prompt, (list, tuple)) or not 0 < len(prompt) <= 4:
        return None
    if any(not isinstance(text, str) or len(text) > 4096 for text in prompt):
        return None
    return max(minimum, (1536 + 256 * (len(prompt) - 1)) * MIB)


def native_first(run, fallback, is_allocation_oom, cleanup):
    """Use a slow memory fallback only after a real allocation failure."""
    try:
        return run()
    except RuntimeError as error:
        if not is_allocation_oom(error):
            raise
    # The failed native allocation frame is now unwound.
    cleanup()
    return fallback()
