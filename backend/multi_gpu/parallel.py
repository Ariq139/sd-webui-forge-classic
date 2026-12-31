"""Experimental primitives for independent predictions and split linear layers.

These primitives do not install model replicas or alter Forge sampling.
Callers must own independent models and their lifecycle.
"""

from concurrent.futures import ThreadPoolExecutor
from statistics import median

import torch
import torch.nn.functional as F


def _worker_scope(device):
    from backend.performance.performance_profile import component_scope
    return component_scope(device, "denoiser", "replica")


def _run_prediction(function, arguments):
    from backend.performance.performance_profile import component_scope
    # CUDA device-specific admission happens in KModel.apply_model; mark this
    # thread as a replica worker before any conditioning/forward work.
    with component_scope(None, "denoiser", "replica"), torch.inference_mode():
        return function(*arguments)


def _join_failed_workers(futures, devices, original):
    """Preserve a fatal device error from any worker and drain healthy OOMs."""
    from backend.memory.recovery.memory_errors import fatal_cuda_error
    fatal = original if fatal_cuda_error(original) else None
    for future in futures:
        try:
            future.result()
        except BaseException as error:
            if fatal is None and fatal_cuda_error(error):
                fatal = error
    if fatal is not None:
        from backend.memory.transfer.transfer_ownership import quarantine
        quarantine((tuple(futures), tuple(devices)), fatal, "Parallel prediction lost CUDA ownership")
    for device in devices:
        try:
            torch.cuda.synchronize(device)
        except BaseException as error:
            # Preserve owners until restart: a failed drain cannot authorize
            # either replica deallocation or a smaller-group retry.
            from backend.memory.transfer.transfer_ownership import quarantine
            quarantine((tuple(futures), tuple(devices)), error, "Parallel CUDA work could not be drained safely")


class ParallelPredictions:
    """Run two independent prediction callables concurrently."""

    def __init__(self, conditional, unconditional, devices=()):
        self.conditional = conditional
        self.unconditional = unconditional
        self.devices = tuple(devices)
        self._workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="forge-cfg")

    def predict(self, conditional_args, unconditional_args):
        futures = []
        try:
            futures.append(self._workers.submit(_run_prediction, self.conditional, conditional_args))
            futures.append(self._workers.submit(_run_prediction, self.unconditional, unconditional_args))
            return futures[0].result(), futures[1].result()
        except BaseException as error:
            _join_failed_workers(futures, self.devices, error)
            raise

    def close(self):
        self._workers.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class ParallelCFG:
    """Experimental sampler adapter for explicitly supplied model replicas."""

    def __init__(self, primary, secondary, devices):
        self.primary = primary
        self.secondary = secondary
        self.devices = tuple(torch.device(device) for device in devices)
        if len(self.devices) != 2 or any(device.type != "cuda" or device.index is None for device in self.devices) or self.devices[0] == self.devices[1]:
            raise ValueError("Two distinct indexed CUDA devices are required")
        if primary is secondary:
            raise ValueError("CFG branches require independent models")
        self._conditional_cache = {}
        self._unconditional_cache = {}
        self._conditional_sources = ()
        self._unconditional_sources = ()
        self._executor = ParallelPredictions(self._conditional, self._unconditional, self.devices)

    @staticmethod
    def eligible(cond, uncond, model_options, x):
        from backend.args import dynamic_args
        from backend.sampling.condition import Condition, ConditionCrossAttn

        if x.device.type != "cuda" or uncond is None or len(cond) != 1 or len(uncond) != 1:
            return False
        if (dynamic_args.ref_latents or dynamic_args.context_handler is not None or dynamic_args.is_referencing
                or dynamic_args.concat_latent is not None or any(value is not None for value in dynamic_args.lq_latent)
                or dynamic_args.kontext or dynamic_args.edit or dynamic_args.klein or dynamic_args.wan or dynamic_args.pid
                or (dynamic_args.qwen21 and dynamic_args.image_slots)
                or (dynamic_args.moss and dynamic_args.get("moss_ref_kv") is not None)):
            return False
        if any(key != "transformer_options" for key in model_options):
            return False
        transformer_options = model_options.get("transformer_options", {})
        if set(transformer_options) - {"sampling_sigmas"}:
            return False
        if "sampling_sigmas" in transformer_options and not isinstance(transformer_options["sampling_sigmas"], torch.Tensor):
            return False
        for item in (cond[0], uncond[0]):
            if set(item) - {"cross_attn", "pooled_output", "model_conds", "strength", "batch_indices"} or item.get("strength", 1) != 1:
                return False
            if "batch_indices" in item and list(item["batch_indices"]) != list(range(x.shape[0])):
                return False
            if any(type(value) not in (Condition, ConditionCrossAttn) or not isinstance(value.cond, torch.Tensor) for value in item["model_conds"].values()):
                return False
        return True

    def _conditional(self, cond, x, timestep, model_options):
        from backend.sampling.sampling_function import calc_cond_uncond_batch
        with torch.cuda.device(self.devices[0]), _worker_scope(self.devices[0]):
            cache = self._condition_cache(cond, "conditional")
            return calc_cond_uncond_batch(self.primary, cond, None, x, timestep, model_options, cache, materialize_uncond=False)[0]

    def _unconditional(self, uncond, x, timestep, model_options):
        from backend.sampling.sampling_function import calc_cond_uncond_batch
        with torch.cuda.device(self.devices[1]), _worker_scope(self.devices[1]):
            options = model_options.get("transformer_options", {})
            options = {key: value.to(self.devices[1]) for key, value in options.items()}
            cache = self._condition_cache(uncond, "unconditional")
            return calc_cond_uncond_batch(self.secondary, [], uncond, x.to(self.devices[1]), timestep.to(self.devices[1]), {"transformer_options": options}, cache)[1]

    def _condition_cache(self, conditions, branch):
        cache = getattr(self, f"_{branch}_cache")
        previous = getattr(self, f"_{branch}_sources")
        sources = []
        for item in conditions:
            for name, value in item["model_conds"].items():
                tensor = value.cond
                try:
                    version = tensor._version
                except RuntimeError:
                    # Inference tensors do not track in-place changes.
                    cache.clear()
                    setattr(self, f"_{branch}_sources", ())
                    return None
                sources.append((tensor, version, name, value.cache_key))
        if len(previous) != len(sources) or any(old is not new or old_version != new_version or old_name != new_name or old_key != new_key for (old, old_version, old_name, old_key), (new, new_version, new_name, new_key) in zip(previous, sources)):
            cache.clear()
            setattr(self, f"_{branch}_sources", tuple(sources))
        return cache

    def predict(self, cond, uncond, x, timestep, model_options):
        if x.device != self.devices[0]:
            raise ValueError("Latents must be on the primary replica device")
        # Full-batch indices are equivalent to no selection and avoiding the
        # selection context keeps both workers from mutating shared state.
        cond = [{key: value for key, value in item.items() if key != "batch_indices"} for item in cond]
        uncond = [{key: value for key, value in item.items() if key != "batch_indices"} for item in uncond]
        conditional, unconditional = self._executor.predict((cond, x, timestep, model_options), (uncond, x, timestep, model_options))
        return conditional, unconditional.to(self.devices[0])

    def close(self):
        self._executor.close()
        self._conditional_cache.clear()
        self._unconditional_cache.clear()
        self._conditional_sources = ()
        self._unconditional_sources = ()


class BatchSplitProfile:
    """Compare a balanced split with one neighboring split for this request."""

    def __init__(self, batch_size, samples=3):
        self.batch_size = batch_size
        self.balanced = (batch_size + 1) // 2
        self.samples = samples
        self.measurements = {}
        self.candidate = None
        self.selected = None

    def observe(self, split, left_ms, right_ms):
        self.measurements.setdefault(split, []).append((left_ms, right_ms))

    def choose(self, fits):
        if self.selected is not None:
            return self.selected
        baseline = self.measurements.get(self.balanced, [])
        if self.batch_size < 3:
            self.selected = self.balanced
            return self.selected
        if len(baseline) < self.samples:
            return self.balanced
        if self.candidate is None:
            left = median(row[0] for row in baseline[-self.samples:])
            right = median(row[1] for row in baseline[-self.samples:])
            if self.batch_size % 2:
                candidate = self.batch_size - self.balanced
            else:
                candidate = self.balanced - 1 if left > right else self.balanced + 1
            if candidate < 1 or candidate >= self.batch_size or not fits(candidate):
                self.selected = self.balanced
                return self.selected
            self.candidate = candidate
        trial = self.measurements.get(self.candidate, [])
        if len(trial) < self.samples:
            return self.candidate
        base_time = median(max(row) for row in baseline[-self.samples:])
        trial_time = median(max(row) for row in trial[-self.samples:])
        self.selected = self.candidate if trial_time < 0.97 * base_time else self.balanced
        return self.selected


class ParallelBatch:
    """Split a simple CFG 1 prediction across two independent replicas."""

    def __init__(self, primary, secondary, devices, adaptive=False, split_cache=None, reserve_for_count=None):
        self.primary = primary
        self.secondary = secondary
        self.devices = tuple(torch.device(device) for device in devices)
        if len(self.devices) != 2 or any(device.type != "cuda" or device.index is None for device in self.devices) or self.devices[0] == self.devices[1] or primary is secondary:
            raise ValueError("Two independent models on distinct CUDA devices are required")
        self._primary_cache = {}
        self._secondary_cache = {}
        self._primary_sources = ()
        self._secondary_sources = ()
        self._adaptive = adaptive
        self._split_cache = split_cache
        self._reserve_for_count = reserve_for_count
        self._workload_key = None
        self._profile = None
        self._profile_shape = None
        self._pending_timings = []
        self._executor = ParallelPredictions(self._primary, self._secondary, self.devices)

    @staticmethod
    def eligible(cond, uncond, model_options, x):
        if uncond is not None or x.shape[0] < 2 or not ParallelCFG.eligible(cond, cond, model_options, x):
            return False
        item = cond[0]
        for value in item["model_conds"].values():
            if value.cond.ndim == 0 or value.cond.shape[0] not in (1, x.shape[0]):
                return False
        for key in ("cross_attn", "pooled_output"):
            value = item.get(key)
            if value is not None and (not isinstance(value, torch.Tensor) or value.ndim == 0 or value.shape[0] not in (1, x.shape[0])):
                return False
        return True

    @staticmethod
    def _slice(cond, start, end):
        item = cond[0]
        sliced = {key: value for key, value in item.items() if key not in ("model_conds", "batch_indices")}
        for key in ("cross_attn", "pooled_output"):
            if sliced.get(key) is not None:
                sliced[key] = sliced[key] if sliced[key].shape[0] == 1 else sliced[key][start:end]
        sliced["model_conds"] = {key: type(value)(value.cond if value.cond.shape[0] == 1 else value.cond[start:end], cache_key=(value.cache_key, start, end) if value.cache_key is not None and value.cond.shape[0] != 1 else value.cache_key) for key, value in item["model_conds"].items()}
        return [sliced]

    def _run(self, model, device, cond, x, timestep, model_options, cache):
        from backend.sampling.sampling_function import calc_cond_uncond_batch
        with torch.cuda.device(device), _worker_scope(device):
            options = {key: value.to(device) for key, value in model_options.get("transformer_options", {}).items()}
            return calc_cond_uncond_batch(model, cond, None, x.to(device), timestep.to(device), {"transformer_options": options}, cache, materialize_uncond=False)[0]

    def _primary(self, cond, x, timestep, options, cache):
        return self._timed_run(self.primary, self.devices[0], cond, x, timestep, options, cache)

    def _secondary(self, cond, x, timestep, options, cache):
        return self._timed_run(self.secondary, self.devices[1], cond, x, timestep, options, cache)

    def _timed_run(self, model, device, cond, x, timestep, options, cache):
        if not self._adaptive or (self._profile is not None and self._profile.selected is not None):
            return self._run(model, device, cond, x, timestep, options, cache), None
        with torch.cuda.device(device):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            result = self._run(model, device, cond, x, timestep, options, cache)
            end.record()
            return result, (start, end)

    def _fits_split(self, split, x):
        from backend import memory_management
        try:
            for model, device, count in zip((self.primary, self.secondary), self.devices, (split, x.shape[0] - split)):
                shape = [count, *x.shape[1:]]
                required = (self._reserve_for_count(count, device == self.devices[0], x, device)
                            if self._reserve_for_count is not None else
                            model.memory_required(shape) + memory_management.minimum_inference_memory())
                if memory_management.get_free_memory(device) < required:
                    return False
            return True
        except Exception as error:
            from backend.memory.recovery.memory_errors import fatal_cuda_error
            if fatal_cuda_error(error):
                raise
            return False

    def _choose_split(self, x, cond=None):
        from backend.multi_gpu.batch_split_cache import workload_key
        key = workload_key(x, cond)
        shape = (tuple(x.shape), str(x.dtype), key)
        if shape != self._profile_shape:
            self._profile_shape = shape
            self._workload_key = key
            self._profile = BatchSplitProfile(x.shape[0])
            self._pending_timings.clear()
            if self._split_cache is not None and key is not None:
                cached = self._split_cache.lookup(key, lambda n: self._fits_split(n, x))
                if cached is not None:
                    self._profile.selected = cached
                    return cached
        remaining = []
        for split, left, right in self._pending_timings:
            if left[1].query() and right[1].query():
                self._profile.observe(split, left[0].elapsed_time(left[1]), right[0].elapsed_time(right[1]))
            else:
                remaining.append((split, left, right))
        self._pending_timings = remaining
        previous_candidate = self._profile.candidate
        previous_selection = self._profile.selected
        split = self._profile.choose(lambda candidate: self._fits_split(candidate, x))
        if split != self._profile.balanced and not self._fits_split(split, x):
            if self._split_cache is not None:
                self._split_cache.discard(key)
            self._profile = BatchSplitProfile(x.shape[0])
            self._profile.selected = self._profile.balanced
            self._pending_timings.clear()
            split = self._profile.balanced
        if self._split_cache is not None and previous_selection is None:
            self._split_cache.remember(key, self._profile)
        if self._profile.candidate != previous_candidate or self._profile.selected != previous_selection:
            from backend import memory_management
            memory_management.logger.info("Adaptive parallel batch %s split: %s + %s", "selected" if self._profile.selected is not None else "testing", split, x.shape[0] - split)
        return split

    def predict_cond(self, cond, uncond, x, timestep, model_options):
        if x.device != self.devices[0]:
            raise ValueError("Latents must be on the primary replica device")
        if timestep.ndim == 0 or timestep.shape[0] not in (1, x.shape[0]):
            raise ValueError("Unsupported timestep batch")
        split = self._choose_split(x, cond) if self._adaptive else (x.shape[0] + 1) // 2
        # Track the unsliced sources: newly created views have different object
        # identities each step, even when the underlying conditioning is stable.
        primary_cache = ParallelCFG._condition_cache(self, cond, "primary")
        secondary_cache = ParallelCFG._condition_cache(self, cond, "secondary")
        def run(current_split):
            left_t = timestep[:current_split] if timestep.shape[0] == x.shape[0] else timestep
            right_t = timestep[current_split:] if timestep.shape[0] == x.shape[0] else timestep
            return self._executor.predict((self._slice(cond, 0, current_split), x[:current_split], left_t, model_options, primary_cache), (self._slice(cond, current_split, x.shape[0]), x[current_split:], right_t, model_options, secondary_cache))

        retry = False
        try:
            (left, left_time), (right, right_time) = run(split)
        except Exception as error:
            from backend.memory.recovery.memory_errors import is_device_allocation_oom
            recoverable = is_device_allocation_oom(error, self.devices[0])
            if self._adaptive and self._split_cache is not None and recoverable:
                self._split_cache.discard(self._workload_key)
            if not self._adaptive or split == self._profile.balanced or not recoverable:
                raise
            retry = True
        if retry:
            import gc
            from backend import memory_management
            split = self._profile.balanced
            self._profile.selected = split
            self._pending_timings.clear()
            gc.collect()
            memory_management.soft_empty_cache(force=True)
            (left, left_time), (right, right_time) = run(split)
        if left_time is not None and right_time is not None and self._profile.selected is None:
            self._pending_timings.append((split, left_time, right_time))
        return torch.cat((left, right.to(self.devices[0])), dim=0)

    def predict(self, cond, uncond, x, timestep, model_options):
        result = self.predict_cond(cond, uncond, x, timestep, model_options)
        return result, torch.zeros_like(result)

    def close(self):
        self._executor.close()
        self._primary_cache.clear()
        self._secondary_cache.clear()
        self._primary_sources = ()
        self._secondary_sources = ()
        self._pending_timings.clear()


class SplitLinear(torch.nn.Module):
    """Reference tensor-parallel linear operation with explicit gathering.

    This prototype handles ordinary floating-point weights and inference only.
    It does not replace quantized, patched, or online-LoRA layers.
    """

    def __init__(self, weight, bias, devices, partition="column"):
        super().__init__()
        if partition not in ("column", "row"):
            raise ValueError("partition must be column or row")
        if weight.ndim != 2 or not weight.is_floating_point():
            raise ValueError("weight must be a floating-point matrix")
        self.devices = tuple(torch.device(device) for device in devices)
        if len(self.devices) < 2 or len(set(self.devices)) != len(self.devices):
            raise ValueError("at least two distinct devices are required")
        dimension = 0 if partition == "column" else 1
        if weight.shape[dimension] < len(self.devices):
            raise ValueError("partitioned dimension must contain an element per device")
        if bias is not None and (bias.ndim != 1 or bias.shape[0] != weight.shape[0]):
            raise ValueError("bias must match the output dimension")
        self.partition = partition
        parts = torch.tensor_split(weight.detach(), len(self.devices), dim=dimension)
        self.weights = torch.nn.ParameterList([
            torch.nn.Parameter(part.to(device).contiguous(), requires_grad=False)
            for part, device in zip(parts, self.devices)
        ])
        self.bias = torch.nn.Parameter(bias.detach().to(self.devices[0]), requires_grad=False) if bias is not None else None

    def forward(self, x):
        if torch.is_grad_enabled():
            raise RuntimeError("SplitLinear supports inference only")
        if self.partition == "column":
            outputs = [F.linear(x.to(device), weight) for device, weight in zip(self.devices, self.weights)]
            result = torch.cat([output.to(self.devices[0]) for output in outputs], dim=-1)
        else:
            inputs = torch.split(x, [weight.shape[1] for weight in self.weights], dim=-1)
            outputs = [F.linear(part.to(device), weight) for part, device, weight in zip(inputs, self.devices, self.weights)]
            result = outputs[0]
            for output in outputs[1:]:
                result = result + output.to(self.devices[0])
        return result if self.bias is None else result + self.bias
