"""N-way replica scheduling for simple CFG and CFG-1 batches."""

from concurrent.futures import ThreadPoolExecutor
from statistics import median

import torch

from backend.multi_gpu.parallel import ParallelCFG, ParallelBatch, _run_prediction


def balanced_counts(batch, devices):
    if not 1 <= devices <= batch:
        raise ValueError("Every worker needs at least one sample")
    quotient, remainder = divmod(batch, devices)
    return tuple(quotient + (i < remainder) for i in range(devices))


def cfg_counts(batch, devices):
    if not 2 <= devices <= 2 * batch:
        raise ValueError("CFG needs at least two workers and one sample per worker")
    conditional = (devices + 1) // 2
    return balanced_counts(batch, conditional), balanced_counts(batch, devices - conditional)


class MultiBatchSplitProfile:
    """Profile one neighboring allocation without introducing idle workers."""

    def __init__(self, batch, devices, samples=3):
        self.balanced = balanced_counts(batch, devices)
        self.samples = samples
        self.measurements = {}
        self.candidate = None
        self.selected = None

    def observe(self, split, *times):
        self.measurements.setdefault(split, []).append(times)

    def choose(self, fits):
        if self.selected is not None:
            return self.selected
        base = self.measurements.get(self.balanced, [])
        if max(self.balanced) == 1:
            self.selected = self.balanced
            return self.selected
        if len(base) < self.samples:
            return self.balanced
        if self.candidate is None:
            times = tuple(median(row[i] for row in base[-self.samples:])
                          for i in range(len(self.balanced)))
            donors = sorted(range(len(times)), key=lambda i: -times[i])
            receivers = sorted(range(len(times)), key=lambda i: times[i])
            for donor in donors:
                if self.balanced[donor] <= 1:
                    continue
                for receiver in receivers:
                    if donor == receiver or times[donor] <= times[receiver]:
                        continue
                    candidate = list(self.balanced)
                    candidate[donor] -= 1
                    candidate[receiver] += 1
                    candidate = tuple(candidate)
                    if fits(candidate):
                        self.candidate = candidate
                        break
                if self.candidate is not None:
                    break
            if self.candidate is None:
                self.selected = self.balanced
                return self.selected
        trial = self.measurements.get(self.candidate, [])
        if len(trial) < self.samples:
            return self.candidate
        base_time = median(max(row) for row in base[-self.samples:])
        trial_time = median(max(row) for row in trial[-self.samples:])
        self.selected = self.candidate if trial_time < 0.97 * base_time else self.balanced
        return self.selected


class _ReplicaWorkers:
    def __init__(self, models, devices):
        self.models = tuple(models)
        self.devices = tuple(torch.device(device) for device in devices)
        if (len(self.models) != len(self.devices) or len(self.devices) < 2
                or len(set(self.devices)) != len(self.devices)
                or len({id(m) for m in self.models}) != len(self.models)
                or any(d.type != "cuda" or d.index is None for d in self.devices)):
            raise ValueError("Independent models on distinct indexed CUDA devices are required")
        self.primary = self.models[0]
        self._executor = ThreadPoolExecutor(max_workers=len(self.devices), thread_name_prefix="forge-multi-gpu")
        self._ranges = {}
        for i in range(len(self.devices)):
            setattr(self, f"_worker{i}_cache", {})
            setattr(self, f"_worker{i}_sources", ())

    def _run_shard(self, worker, cond, x, timestep, model_options, cache, unconditional, timed):
        from backend.sampling.sampling_function import calc_cond_uncond_batch
        device = self.devices[worker]
        with torch.cuda.device(device):
            events = None
            if timed:
                events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                events[0].record()
            options = {"transformer_options": {k: v.to(device) for k, v in model_options.get("transformer_options", {}).items()}}
            x, timestep = x.to(device), timestep.to(device)
            if unconditional:
                result = calc_cond_uncond_batch(self.models[worker], [], cond, x, timestep, options, cache)[1]
            else:
                result = calc_cond_uncond_batch(self.models[worker], cond, None, x, timestep, options, cache, materialize_uncond=False)[0]
            if events is not None:
                events[1].record()
            return result, events

    def _dispatch(self, groups, x, timestep, options, timed=False):
        if x.device != self.devices[0]:
            raise ValueError("Latents must be on the primary replica device")
        if timestep.ndim == 0 or timestep.shape[0] not in (1, x.shape[0]):
            raise ValueError("Unsupported timestep batch")
        jobs, lengths = [], []
        for conditions, counts, unconditional in groups:
            if sum(counts) != x.shape[0] or min(counts) < 1:
                raise ValueError("Invalid replica allocation")
            start = 0
            lengths.append(len(counts))
            for count in counts:
                worker = len(jobs)
                end = start + count
                branch = f"worker{worker}"
                key = (start, end, unconditional)
                if self._ranges.get(worker) != key:
                    getattr(self, f"_{branch}_cache").clear()
                    setattr(self, f"_{branch}_sources", ())
                    self._ranges[worker] = key
                cache = ParallelCFG._condition_cache(self, conditions, branch)
                t = timestep[start:end] if timestep.shape[0] == x.shape[0] else timestep
                jobs.append((worker, ParallelBatch._slice(conditions, start, end), x[start:end], t, options, cache, unconditional, timed))
                start = end
        if len(jobs) != len(self.models):
            raise ValueError("Allocation must use every loaded replica")
        futures = []
        try:
            for job in jobs:
                futures.append(self._executor.submit(_run_prediction, self._run_shard, job))
            results = [future.result() for future in futures]
        except BaseException:
            # Join Python workers and drain their asynchronous CUDA work
            # before the caller releases replica weights or retries placement.
            for future in futures:
                try:
                    future.result()
                except BaseException:
                    pass
            for device in self.devices:
                try:
                    torch.cuda.synchronize(device)
                except Exception:
                    # Preserve the original exception; recovery handles it.
                    pass
            raise
        outputs, offset = [], 0
        for length in lengths:
            parts = [row[0].to(self.devices[0]) for row in results[offset:offset + length]]
            outputs.append(parts[0] if length == 1 else torch.cat(parts, dim=0))
            offset += length
        return outputs, tuple(row[1] for row in results)

    def close(self):
        self._executor.shutdown(wait=True)
        for i in range(len(self.devices)):
            getattr(self, f"_worker{i}_cache").clear()
            setattr(self, f"_worker{i}_sources", ())
        self._ranges.clear()


class MultiDeviceCFG(_ReplicaWorkers, ParallelCFG):
    """Distribute both CFG branches by contiguous image slices."""

    @staticmethod
    def eligible(cond, uncond, model_options, x):
        return (uncond is not None
                and ParallelBatch.eligible(cond, None, model_options, x)
                and ParallelBatch.eligible(uncond, None, model_options, x))

    def predict(self, cond, uncond, x, timestep, model_options):
        c, u = cfg_counts(x.shape[0], len(self.devices))
        outputs, _ = self._dispatch(((cond, c, False), (uncond, u, True)), x, timestep, model_options)
        return tuple(outputs)


class MultiDeviceBatch(_ReplicaWorkers, ParallelBatch):
    """CFG-1 image batches with N-device adaptive allocation."""

    def __init__(self, models, devices, adaptive=False, split_cache=None):
        super().__init__(models, devices)
        self._adaptive = adaptive
        self._split_cache = split_cache
        self._profile = None
        self._profile_shape = None
        self._workload_key = None
        self._pending_timings = []

    def _fits_split(self, split, x):
        from backend import memory_management
        try:
            return (len(split) == len(self.devices) and sum(split) == x.shape[0]
                    and min(split) > 0
                    and all(memory_management.get_free_memory(device) >=
                            model.memory_required([count, *x.shape[1:]]) + memory_management.minimum_inference_memory()
                            for model, device, count in zip(self.models, self.devices, split)))
        except Exception:
            return False

    def _choose_split(self, x, cond):
        from backend.multi_gpu.batch_split_cache import workload_key
        from backend import memory_management
        key = workload_key(x, cond)
        shape = (tuple(x.shape), str(x.dtype), key)
        if shape != self._profile_shape:
            self._profile_shape, self._workload_key = shape, key
            self._profile = MultiBatchSplitProfile(x.shape[0], len(self.devices))
            self._pending_timings.clear()
            if self._split_cache is not None and key is not None:
                cached = self._split_cache.lookup(key, lambda n: self._fits_split(n, x))
                if cached is not None:
                    self._profile.selected = cached
                    return cached
        remaining = []
        for split, events in self._pending_timings:
            if all(pair[1].query() for pair in events):
                self._profile.observe(split, *(pair[0].elapsed_time(pair[1]) for pair in events))
            else:
                remaining.append((split, events))
        self._pending_timings = remaining
        previous = self._profile.selected
        previous_candidate = self._profile.candidate
        split = self._profile.choose(lambda candidate: self._fits_split(candidate, x))
        if split != self._profile.balanced and not self._fits_split(split, x):
            if self._split_cache is not None:
                self._split_cache.discard(key)
            self._profile = MultiBatchSplitProfile(x.shape[0], len(self.devices))
            self._profile.selected = split = self._profile.balanced
            self._pending_timings.clear()
        if self._split_cache is not None and previous is None:
            self._split_cache.remember(key, self._profile)
        if previous != self._profile.selected or previous_candidate != self._profile.candidate:
            memory_management.logger.info("Adaptive multi-GPU batch allocation: %s", split)
        return split

    def predict_cond(self, cond, uncond, x, timestep, model_options):
        split = self._choose_split(x, cond) if self._adaptive else balanced_counts(x.shape[0], len(self.devices))
        def run(counts):
            timed = self._adaptive and self._profile.selected is None
            return self._dispatch(((cond, counts, False),), x, timestep, model_options, timed)
        retry = False
        try:
            outputs, events = run(split)
        except Exception as error:
            from backend import memory_management
            if self._adaptive and memory_management.is_oom(error):
                if self._split_cache is not None:
                    self._split_cache.discard(self._workload_key)
                retry = split != self._profile.balanced
            if not retry:
                raise
        if retry:
            import gc
            from backend import memory_management
            split = self._profile.balanced
            self._profile.selected = split
            self._pending_timings.clear()
            gc.collect()
            memory_management.soft_empty_cache(force=True)
            outputs, events = run(split)
        if self._adaptive and self._profile.selected is None and all(e is not None for e in events):
            self._pending_timings.append((split, events))
        return outputs[0]

    def close(self):
        super().close()
        self._pending_timings.clear()
