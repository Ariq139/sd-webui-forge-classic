"""Request-scoped timing and idle staging storage; no global GPU allocations."""
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
import math

from backend.staging_buffer_pool import StagingBufferPool
from backend.transfer_ownership import ensure_transfer_healthy, poison_transfer, placement_boundary
from backend.memory_errors import fatal_cuda_error

_SESSION = ContextVar("forge_prefetch_session", default=None)
_MAX_PENDING = 16
_MAX_IDLE = 64 * 1024**2
_MIB = 1024**2


class TransferHeadroom:
    """Back off speculative allocations after an OOM; never reduce the safety floor."""

    def __init__(self, floor=384 * _MIB, ceiling=2048 * _MIB):
        self.floor = max(0, floor)
        self.ceiling = max(self.floor, ceiling)
        self.margin = self.floor
        self.successes = 0

    def allowance(self, free, budget, charged):
        return max(0, min(budget - charged, free - self.margin))

    def failed(self):
        self.margin = min(self.ceiling, self.margin + 128 * _MIB)
        self.successes = 0

    def succeeded(self):
        self.successes += 1
        if self.successes >= 16:
            self.margin = max(self.floor, self.margin - 32 * _MIB)
            self.successes = 0


class TransferTiming:
    """Compare completed copy-stream intervals to compute-stream intervals."""

    def __init__(self):
        self.pending = deque()
        self.copy_ms = self.compute_ms = 0.0
        self.samples = 0
        self.wait_pending = deque()
        self.wait_ms = 0.0
        self.wait_samples = 0
        self.deep = True

    def submit(self, copy, compute):
        if len(self.pending) < _MAX_PENDING:
            self.pending.append((copy, compute))

    def submit_wait(self, start, end):
        if len(self.wait_pending) < _MAX_PENDING:
            self.wait_pending.append((start, end))

    def poll(self):
        remaining = deque()
        for copy, compute in self.pending:
            if not (copy[1].query() and compute[1].query()):
                remaining.append((copy, compute))
                continue
            a, b = copy[0].elapsed_time(copy[1]), compute[0].elapsed_time(compute[1])
            if not (math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0):
                continue
            alpha = 1.0 if not self.samples else 0.25
            self.copy_ms += alpha * (a - self.copy_ms)
            self.compute_ms += alpha * (b - self.compute_ms)
            self.samples += 1
        self.pending = remaining
        waiting = deque()
        for start, end in self.wait_pending:
            if not end.query():
                waiting.append((start, end))
                continue
            elapsed = start.elapsed_time(end)
            if math.isfinite(elapsed) and elapsed >= 0:
                alpha = 1.0 if not self.wait_samples else 0.25
                self.wait_ms += alpha * (elapsed - self.wait_ms)
                self.wait_samples += 1
        self.wait_pending = waiting
        if self.samples >= 3:
            from backend.memory.transfer.prefetch_lookahead_policy import prefer_deeper
            self.deep = prefer_deeper(self.copy_ms, self.compute_ms,
                                      self.wait_ms, self.wait_samples, self.deep)
        return self.deep


class PrefetchSession:
    def __init__(self):
        self.key = self.owner = None
        self.bulk_key = None
        self.profile_key = None
        self.pool = None
        self.timing = None
        self.headroom = None
        self.stage_key = self.stage_owner = None
        self.stage_pools = {}
        self.stage_headrooms = {}
        self.ordinary = None
        self.streamed_scratch = None
        self.streamed_prefix = None
        self.small_m_layout = self.small_m_candidates = None
        from backend.quantization.packing.packed_projection_reuse import PackedProjectionCache
        self.packed_projections = PackedProjectionCache()
        # Sticky only for this sampler invocation, not subsequent requests.
        self.batch_acceleration_failed = False
        self.failed_optional_features = set()
        self.demand_pin_attempts = set()
        self.native_pressure_observation = None
        self.native_pressure_attempts = 0
        self.native_pressure_failures = {}
        self.native_pressure_evicted = set()

    def close_ordinary(self):
        ordinary = self.ordinary
        if ordinary is not None:
            if ordinary.borrowed_bytes:
                raise RuntimeError("Cannot close transfer storage while it is borrowed")
            ordinary.close()
            self.ordinary = None

    def acquire(self, owner, device, signature, budget, persistent):
        self.close_ordinary()
        key = (id(owner), device, signature, budget, persistent)
        if self.key != key or self.owner is not owner:
            self.release_weight_idle()
            self.key, self.owner = key, owner
            self.timing = TransferTiming()
            self.pool = None
            self.headroom = TransferHeadroom()
            from modules.generation.batch.batch_resources import current_bulk
            bulk = current_bulk()
            self.bulk_key = None
            if bulk is not None:
                from backend.sampling.invariant_cache import current_invariant_revision
                revision = current_invariant_revision()
                self.bulk_key = (key, revision) if revision is not None else None
            if bulk is not None and self.bulk_key is not None:
                saved = bulk.timing.get(self.bulk_key)
                if saved is not None and saved[0]() is owner:
                    _, copy_ms, compute_ms, samples, deep, margin = saved
                    self.timing.copy_ms, self.timing.compute_ms = copy_ms, compute_ms
                    self.timing.samples, self.timing.deep = samples, deep
                    self.headroom.margin = min(self.headroom.ceiling, max(self.headroom.floor, margin))
            self.profile_key = None
            from backend.model_specific.krea.krea_txt2img import current_text_sampling
            state = current_text_sampling()
            if state is not None and state.model is owner and state.immutable():
                from backend.model_specific.krea.krea_transfer_policy import timing_key, restore_timing
                self.profile_key = timing_key(owner, state.revision, device, signature, budget, persistent)
                restore_timing(owner, self.profile_key, self.timing, self.headroom)
            if persistent:
                from backend.single_gpu_fastpaths import single_gpu_flag
                self.pool = StagingBufferPool(budget, content_slots=None if device.type == "cuda" and single_gpu_flag("experimental_memory_optimizations") else 1)
        return self.timing, self.pool

    def trim_idle(self, *, activation_margin=0):
        if self.packed_projections.bytes:
            from backend import memory_management
            from backend.memory.pressure.physical_vram import cuda_free_bytes
            if memory_management.host_pressure_level() or (self.key is not None
                    and cuda_free_bytes(self.key[1]) < 512 * _MIB):
                self.packed_projections.clear()
        if self.streamed_scratch is not None and getattr(self.streamed_scratch, "host_ring", None) is not None:
            from backend import memory_management
            if memory_management.host_pressure_level():
                # Streamed copies were drained by their owning call.
                self.streamed_scratch.host_ring = None
        if self.pool is not None:
            cap = min(_MAX_IDLE, self.pool.budget // 2)
            from backend.single_gpu_fastpaths import single_gpu_flag
            from backend.model_specific.krea.krea_txt2img import current_text_sampling
            if (self.timing is not None and self.timing.samples >= 3 and self.timing.wait_samples >= 3
                    and self.timing.deep and self.timing.wait_ms >= 0.25
                    and single_gpu_flag("experimental_memory_optimizations")):
                cap = self.pool.budget // 2
            if self.pool.bytes and self.key is not None and self.headroom is not None and single_gpu_flag("krea_fit_packing"):
                state = current_text_sampling()
                if state is not None and state.model is self.owner and state.immutable():
                    from backend.memory.pressure.physical_vram import cuda_free_bytes
                    from backend.memory.placement.model_fit import optional_budget
                    device = self.key[1]
                    cap = optional_budget(cap, 0, cuda_free_bytes(device), self.headroom.margin)
            if (self.pool.bytes and self.key is not None and self.key[1].type == "cuda"
                    and self.headroom is not None and single_gpu_flag("experimental_memory_optimizations")):
                from backend import memory_management
                from backend.memory.pressure.physical_vram import cuda_free_bytes
                # No new cache allocation: tighten idle capacity when host
                # or physical VRAM headroom falls, even outside Krea.
                cap = min(cap, memory_management.runtime_prefetch_budget(cap),
                          max(0, cuda_free_bytes(self.key[1]) - max(self.headroom.margin, activation_margin)))
            self.pool.trim(cap)
        if self.streamed_prefix is not None and self.key is not None:
            from backend.memory.pressure.physical_vram import cuda_free_bytes
            if cuda_free_bytes(self.key[1]) < 512 * _MIB:
                self.streamed_prefix = None

    def acquire_stage_pools(self, owner, signature, budgets):
        self.close_ordinary()
        key = (id(owner), signature, tuple(sorted((str(device), budget) for device, budget in budgets.items())))
        if self.stage_key != key or self.stage_owner is not owner:
            self.reset_stages()
            self.stage_key, self.stage_owner = key, owner
            self.stage_pools = {device: StagingBufferPool(budget, content_slots=None)
                                for device, budget in budgets.items()}
            self.stage_headrooms = {device: TransferHeadroom() for device in budgets}
        return self.stage_pools, self.stage_headrooms

    def trim_stage_idle(self):
        cap = _MAX_IDLE // max(1, len(self.stage_pools))
        for pool in self.stage_pools.values():
            pool.trim(min(cap, pool.budget // 2))

    def release_weight_idle(self):
        self.streamed_scratch = self.streamed_prefix = None
        self.small_m_layout = self.small_m_candidates = None
        self.packed_projections.reset()
        if self.pool is not None:
            self.pool.clear()

    def release_idle(self):
        self.release_weight_idle()
        if self.ordinary is not None:
            self.ordinary.release_idle()
        for pool in self.stage_pools.values():
            pool.clear()

    def reset_stages(self):
        for pool in self.stage_pools.values():
            pool.clear()
        self.stage_key = self.stage_owner = None
        self.stage_pools = {}
        self.stage_headrooms = {}

    def reset(self, *, remember=False):
        ensure_transfer_healthy(self)
        try:
            if remember and self.profile_key is not None and self.timing is not None:
                from backend.model_specific.krea.krea_transfer_policy import remember_timing
                self.timing.poll()
                remember_timing(self.owner, self.profile_key, self.timing, self.headroom)
            if remember and self.bulk_key is not None and self.timing is not None:
                from modules.generation.batch.batch_resources import current_bulk
                from weakref import ref
                bulk = current_bulk()
                if bulk is not None:
                    self.timing.poll()
                    if self.timing.samples >= 3:
                        bulk.timing[self.bulk_key] = (ref(self.owner), self.timing.copy_ms, self.timing.compute_ms,
                                                      self.timing.samples, self.timing.deep, self.headroom.margin)
                        bulk.timing.move_to_end(self.bulk_key)
                        while len(bulk.timing) > 8:
                            bulk.timing.popitem(last=False)
        except BaseException as error:
            if fatal_cuda_error(error):
                poison_transfer(self, error, "Prefetch timing retirement")
            raise
        finally:
            ensure_transfer_healthy(self)
            self.release_weight_idle()
            self.key = self.owner = self.pool = self.timing = self.headroom = None
            self.bulk_key = self.profile_key = None
            self.native_pressure_observation = None
            self.reset_stages()
            self.close_ordinary()


@contextmanager
def sampling_prefetch_scope():
    session = PrefetchSession()
    token = _SESSION.set(session)
    try:
        yield session
    except BaseException as error:
        if fatal_cuda_error(error):
            poison_transfer(session, error, "Sampling transfer retirement")
        else:
            session.reset()
        raise
    else:
        session.reset(remember=True)
    finally:
        _SESSION.reset(token)


def current_prefetch_session():
    return _SESSION.get()


@placement_boundary(on_active=lambda: None, drain=False)
def release_idle_prefetch():
    session = _SESSION.get()
    if session is not None:
        session.release_idle()
    from backend.model_specific.krea.krea_txt2img import clear_activation_scratch
    clear_activation_scratch()


@placement_boundary()
def reset_sampling_prefetch():
    session = _SESSION.get()
    if session is not None:
        session.reset()


def remaining_workspace_budget(capacity, *charges):
    return max(0, int(capacity) - sum(max(0, int(value)) for value in charges))


def transfer_storage_bytes(session, active_bytes, active_pool, *, consumer=None):
    """Count unique request transfer pools and live/retired bytes.

    A consumer enforces its own active and idle charges locally. Exclude
    precisely that owner, not every pool of the same kind. The other owners
    still compete for the shared workspace, even after a phase switch.
    """
    if consumer not in (None, "prefetch", "ordinary"):
        raise ValueError("Unknown transfer budget consumer")
    pools = []
    ordinary = getattr(session, "ordinary", None)
    if session is not None:
        if session.pool is not None:
            pools.append(session.pool)
        pools.extend(session.stage_pools.values())
    if ordinary is not None:
        pools.append(ordinary.pool)
    if active_pool is not None:
        pools.append(active_pool)
    excluded = (active_pool if consumer == "prefetch" else
                ordinary.pool if consumer == "ordinary" and ordinary is not None else None)
    unique = {id(pool): pool for pool in pools if pool is not excluded}
    streamed = getattr(session, "streamed_scratch", None)
    prefix = getattr(session, "streamed_prefix", None)
    layout = getattr(session, "small_m_layout", None)
    return ((0 if consumer == "prefetch" else active_bytes)
            + (ordinary.charged if ordinary is not None and consumer != "ordinary" else 0)
            + sum(pool.bytes for pool in unique.values())
            + (streamed.bytes if streamed is not None else 0)
            + (prefix.bytes if prefix is not None else 0)
            + (layout[-1] if layout is not None else 0)
            + getattr(getattr(session, "packed_projections", None), "bytes", 0))


def retained_transfer_bytes():
    """Charge all request-owned transfer storage, without double-counting pools."""
    from backend.memory.transfer.weight_prefetch import current_prefetch_charge
    active_bytes, active_pool = current_prefetch_charge()
    return transfer_storage_bytes(current_prefetch_session(), active_bytes, active_pool)


def request_workspace_cap():
    from backend import memory_management
    from backend.args import args
    from backend.performance.performance_profile import feature_value
    capacity = max(32 * _MIB, feature_value(args, "weight_prefetch_mib", 0) * _MIB)
    return memory_management.runtime_prefetch_budget(capacity)


def transfer_budget_with_activations(budget, *, consumer=None):
    from backend import memory_management
    from backend.single_gpu_fastpaths import single_gpu_flag
    allowed = memory_management.runtime_prefetch_budget(budget)
    session = current_prefetch_session()
    streamed = session.streamed_scratch if session is not None else None
    prefix = getattr(session, "streamed_prefix", None)
    streamed_bytes = ((streamed.bytes if streamed is not None else 0)
                      + (prefix.bytes if prefix is not None else 0)
                      + (session.small_m_layout[-1] if session is not None and session.small_m_layout is not None else 0)
            + getattr(getattr(session, "packed_projections", None), "bytes", 0))
    # Preserve the default path. In the experimental native policy, a
    # transfer owner also charges every other retained transfer pool.
    other_bytes = streamed_bytes
    shared = consumer is not None and single_gpu_flag("experimental_memory_optimizations")
    if shared:
        from backend.memory.transfer.weight_prefetch import current_prefetch_charge
        active_bytes, active_pool = current_prefetch_charge()
        other_bytes = transfer_storage_bytes(session, active_bytes, active_pool, consumer=consumer)
    # A pool-local limit is not the whole request's capacity. Preserve the
    # legacy streamed charge there, and apply competing pools to the shared
    # capacity below (in particular the ordinary pool's 32 MiB limit).
    allowed = remaining_workspace_budget(allowed, streamed_bytes)
    from backend.execution.workspace.batch_runtime import batch_guard_active, batch_workspace_ready
    if batch_guard_active():
        if not batch_workspace_ready():
            return 0
        from backend.quantization.layouts.activation_quantization import retained_activation_bytes
        from backend.sampling.invariant_cache import retained_invariant_bytes
        return min(allowed, remaining_workspace_budget(request_workspace_cap(),
                                                       retained_activation_bytes(), retained_invariant_bytes(),
                                                       other_bytes))
    if not (shared or single_gpu_flag("remaining_experiments") or single_gpu_flag("shared_activation_quantization")):
        return allowed
    from backend.quantization.layouts.activation_quantization import retained_activation_bytes
    from backend.sampling.invariant_cache import retained_invariant_bytes
    return min(allowed, remaining_workspace_budget(request_workspace_cap(), retained_activation_bytes(),
                                                   retained_invariant_bytes(),
                                                   other_bytes))
