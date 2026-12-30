"""Request-owned modulation precomputation for native fixed-schedule Anima CFG1.

Only Euler without churn and DPM++ 2M publish a schedule. The original
sigma object must reach the audited full-area CFG1 call unchanged. No
nearest-timestep search, GPU scalar readback, or cross-request reuse.
"""
from contextlib import contextmanager
from contextvars import ContextVar

import torch

_EVALUATION = ContextVar("forge_fixed_modulation_evaluation", default=None)
_MODEL = ContextVar("forge_fixed_modulation_model", default=None)
_MAX_BYTES = 32 * 1024**2
_HEADROOM = 512 * 1024**2


def tensor_stamp(tensor):
    try:
        version = tensor._version
    except RuntimeError:
        return None
    return (version, tensor.data_ptr(), tensor.device, tensor.dtype,
            tuple(tensor.shape), tuple(tensor.stride()))


class FixedSchedule:
    def __init__(self, sigmas, ones, max_bytes=_MAX_BYTES):
        self.sigmas = sigmas
        self.ones = ones
        self.stamp = tensor_stamp(sigmas)
        self.max_bytes = max_bytes
        self.used = 0
        self.entries = {}
        self.owner = None
        self.times = None
        self.bulk_key = None
        self.disabled = self.stamp is None

    def close(self):
        self.entries.clear()
        self.used = 0
        self.times = None
        self.owner = None
        self.bulk_key = None
        self.disabled = True

    def valid(self):
        if not self.disabled and tensor_stamp(self.sigmas) != self.stamp:
            self.close()
        return not self.disabled

    def bind(self, owner, index):
        if not self.valid():
            return False
        if self.owner is None and index == 0:
            self.owner = owner
        if self.owner != owner:
            self.close()
            return False
        return True

    def enable_bulk(self, model):
        # Exact schedule bytes, not a hash of rounded or nominal sigma values.
        # Reading at most 65 values once per image is deliberately bounded.
        from modules.generation.batch.batch_resources import current_bulk
        if (self.bulk_key is None and current_bulk() is not None
                and self.sigmas.dtype in (torch.float32, torch.float64)
                and self.valid() and self.owner is not None):
            from weakref import ref
            values = self.sigmas.detach().cpu().contiguous().numpy().tobytes()
            self.bulk_key = (ref(model), self.owner, self.sigmas.dtype, self.ones.dtype, values)

    @staticmethod
    def persistent_stamp(stamp):
        # Parameter stamp tuples have seven fields. Versionless inference
        # weights are allowed in the original single-run cache, not this one.
        return stamp is not None and all(len(item) != 7 or item[1] is not None for item in stamp)

    def restore_bulk(self, key, stamp, device):
        from modules.generation.batch.batch_resources import current_bulk
        bulk = current_bulk()
        if bulk is None or self.bulk_key is None or not self.persistent_stamp(stamp):
            return None
        values = bulk.modulations.get((self.bulk_key, key, stamp))
        if values is None:
            return None
        return tuple(value.to(device=device, copy=True) for value in values)

    def publish_bulk(self):
        from modules.generation.batch.batch_resources import current_bulk
        bulk = current_bulk()
        if bulk is None or self.bulk_key is None or not self.valid():
            return
        for key, (stamp, values) in self.entries.items():
            if not self.persistent_stamp(stamp):
                continue
            namespace = (self.bulk_key, key, stamp)
            if bulk.modulations.get(namespace) is None:
                cpu = tuple(value.detach().to(device="cpu", copy=True) for value in values)
                size = sum(value.untyped_storage().nbytes() for value in cpu)
                bulk.modulations.put(namespace, cpu, size)

    def model_times(self, transform):
        if self.times is None:
            # Preserve the sampler's 0-D scalar times B=1 tensor promotion.
            values = torch.stack([sigma * self.ones for sigma in self.sigmas[:-1]])
            self.times = transform(values.flatten()).float().reshape(-1, 1)
        return self.times

    def lookup(self, key, stamp):
        entry = self.entries.get(key)
        if entry is not None and entry[0] == stamp:
            return entry[1]
        # Do not retain old modulation outputs after a weight/layout change.
        if entry is not None:
            self.close()
        return None

    def remember(self, key, stamp, values):
        size = sum(value.untyped_storage().nbytes() for value in values)
        if size <= 0 or self.used + size > self.max_bytes or key in self.entries:
            return False
        self.entries[key] = (stamp, values)
        self.used += size
        return True

    def compute(self, key, stamp, index, expected, device, fn):
        if not self.valid():
            return None
        value = self.lookup(key, stamp)
        if value is not None:
            return value
        if (self.disabled or index != 0 or self.used + expected > self.max_bytes
                or device.type == "cuda" and torch.cuda.mem_get_info(device)[0] < _HEADROOM + expected):
            return None
        try:
            value = self.restore_bulk(key, stamp, device) if self.bulk_key is not None else None
            if value is None:
                value = fn()
        except torch.OutOfMemoryError:
            self.close()
            value = None
        if value is None:
            if device.type == "cuda":
                from backend import memory_management
                memory_management.soft_empty_cache(force=True)
            return None
        return value if self.remember(key, stamp, value) else None


@contextmanager
def fixed_schedule(model, sigmas, ones, *, enabled=True):
    from backend.single_gpu_fastpaths import single_gpu_flag
    state = None
    if (enabled and single_gpu_flag("remaining_experiments")
            and type(sigmas) is torch.Tensor and sigmas.is_cuda and sigmas.ndim == 1
            and 3 <= sigmas.numel() <= 65 and ones.shape == (1,)
            and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()
            and tensor_stamp(sigmas) is not None):
        from modules.sd_samplers_kdiffusion import CFGDenoiserKDiffusion
        from modules.sd_samplers_cfg_denoiser import CFGDenoiser
        # The sampler wrapper itself is normally constructed with training=True;
        # only the actual inference model must be in eval mode.
        if (type(model) is CFGDenoiserKDiffusion and not model.classic_ddim_eps_estimation
                and model.mask is None
                and getattr(model.forward, "__func__", None) is CFGDenoiser.forward
                and not any(name in vars(model) for name in ("forward", "_forward", "_call_impl"))
                and not model._forward_hooks and not model._forward_pre_hooks
                and not torch.nn.modules.module._global_forward_hooks
                and not torch.nn.modules.module._global_forward_pre_hooks):
            state = FixedSchedule(sigmas, ones)
    completed = False
    try:
        yield state
        completed = True
    finally:
        if state is not None:
            try:
                if completed and state.bulk_key is not None:
                    state.publish_bulk()
            finally:
                state.close()


@contextmanager
def schedule_evaluation(state, index, sigma):
    token = _EVALUATION.set((state, index, sigma) if state is not None and state.valid() else None)
    try:
        yield
    finally:
        _EVALUATION.reset(token)


class ModelEvaluation:
    def __init__(self, state, index, model, times):
        self.state = state
        self.index = index
        self.model = model
        self.times = times
        self.inputs = None


@contextmanager
def native_schedule_model(model, sigma, x, *, admitted):
    current = _EVALUATION.get()
    active = None
    if current is not None and admitted and current[2] is sigma:
        from backend.nn.anima import Anima
        from backend.modules.k_model import KModel
        from backend.modules.k_prediction import PredictionFlux, PredictionDiscreteFlow
        from backend.sampling.invariant_cache import current_invariant_revision
        state, index, _ = current
        revision = current_invariant_revision()
        if (revision is not None and state.valid() and 0 <= index < state.sigmas.numel() - 1
                and type(model) is KModel and type(model.diffusion_model) is Anima
                and type(model.predictor) in (PredictionFlux, PredictionDiscreteFlow)
                and sigma.shape == (1,) and x.ndim == 5 and x.shape[0] == x.shape[2] == 1
                and x.is_cuda and x.device == sigma.device
                and not model.diffusion_model.training and not torch.is_autocast_enabled(x.device.type)
                and not torch.cuda.is_current_stream_capturing()
                and not any(name in vars(model.predictor) for name in ("timestep", "forward"))
                and not model._forward_hooks and not model._forward_pre_hooks):
            owner = (id(model), revision, id(model.predictor), type(model.predictor),
                     getattr(model.predictor, "multiplier", None), x.device,
                     tuple(x.shape), model.computation_dtype, sigma.dtype)
            if state.bind(owner, index):
                if index == 0:
                    state.enable_bulk(model)
                times = state.model_times(model.predictor.timestep)
                active = ModelEvaluation(state, index, model.diffusion_model, times)
    token = _MODEL.set(active)
    try:
        yield
    finally:
        _MODEL.reset(token)


def _dense_stamp(dependencies, custom=()):
    from backend.operations import ForgeOperations
    from backend.operations_mixed_precision import is_native_mixed_linear
    from backend.sampling.invariant_cache import cache_dependencies_safe
    if not cache_dependencies_safe(*dependencies):
        return None
    allowed = (torch.nn.Sequential, torch.nn.SiLU, torch.nn.Linear,
               torch.nn.RMSNorm, ForgeOperations.Linear, ForgeOperations.RMSNorm, *custom)
    stamp = []
    for root in dependencies:
        for child in root.modules():
            if (type(child) not in allowed and not is_native_mixed_linear(child)
                    or getattr(child, "weight_function", None) or getattr(child, "bias_function", None)
                    or getattr(child, "weight_scale", None) is not None
                    or getattr(child, "layout_type", None) is not None
                    or getattr(child, "forge_force_cast_weights", False)):
                return None
            stamp.append((id(child), id(type(child).forward),
                          getattr(child, "inplace", None), getattr(child, "eps", None),
                          getattr(child, "normalized_shape", None),
                          getattr(child, "add", None), getattr(child, "num_channels", None),
                          getattr(child, "parameters_manual_cast", None)))
            for parameter in child.parameters(recurse=False):
                if type(parameter) is not torch.nn.Parameter or parameter.dtype not in (
                        torch.float16, torch.bfloat16, torch.float32):
                    return None
                # Inference parameters are immutable under the native patcher
                # revision contract; identity/layout still changes on replacement.
                try:
                    version = parameter._version
                except RuntimeError:
                    version = None
                stamp.append((id(parameter), version, parameter.data_ptr(), parameter.device,
                              parameter.dtype, tuple(parameter.shape), tuple(parameter.stride())))
    return tuple(stamp)


def scheduled_embedding(model, timesteps, dtype):
    active = _MODEL.get()
    if (active is None or active.model is not model or not active.state.valid()
            or timesteps.shape != (1, 1) or timesteps.device != active.times.device):
        return None
    from backend.nn.anima import Timesteps, TimestepEmbedding
    stamp = _dense_stamp((model.t_embedder, model.t_embedding_norm),
                         custom = (Timesteps, TimestepEmbedding))
    if stamp is None:
        active.state.lookup(("embedding", dtype), None)
        return None

    def compute():
        emb, lora = model.t_embedder[1](model.t_embedder[0](active.times).to(dtype))
        return model.t_embedding_norm(emb), lora

    width = model.t_embedder[0].num_channels
    values = active.state.compute(("embedding", dtype), stamp, active.index,
                                  active.times.shape[0] * width * 4 * 4,
                                  timesteps.device, compute)
    if values is None:
        return None
    active.inputs = values
    return tuple(value[active.index:active.index + 1] for value in values)


def _branches(block):
    return (block.adaln_modulation_self_attn, block.adaln_modulation_cross_attn,
            block.adaln_modulation_mlp)


def scheduled_modulations(block, embedding):
    active = _MODEL.get()
    if active is None or active.inputs is None or not active.state.valid() or embedding.shape[:2] != (1, 1):
        return None
    from backend.nn.anima import Block
    if type(block) is not Block:
        return None
    branches = _branches(block)
    full_embedding = active.inputs[0]
    key = ("block", id(block), full_embedding.dtype)
    stamp = _dense_stamp(branches)
    if stamp is None:
        active.state.lookup(key, None)
        return None
    values = active.state.compute(key, stamp, active.index,
                                  full_embedding.shape[0] * block.x_dim * 9 * full_embedding.element_size(),
                                  full_embedding.device,
                                  lambda: tuple(branch(full_embedding) for branch in branches))
    if values is None:
        return None
    return tuple(value[active.index:active.index + 1] for value in values)


def cached_modulation_modules(block):
    active = _MODEL.get()
    if active is None or active.inputs is None or not active.state.valid():
        return ()
    from backend.nn.anima import Block
    if type(block) is not Block:
        return ()
    branches = _branches(block)
    stamp = _dense_stamp(branches)
    key = ("block", id(block), active.inputs[0].dtype)
    if active.state.lookup(key, stamp) is None:
        return ()
    return frozenset(child for branch in branches for child in branch.modules())
