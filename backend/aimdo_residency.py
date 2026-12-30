"""Model-owned AIMDO VBAR weight residency and demand materialization.

The manager keeps the canonical CPU source tensors in the patcher and maps
eligible weights into a model-owned VBAR region. A valid mapped page is reused
without copying again; evicted or changed pages are repopulated before use.
Ordinary transfer remains available for safe admission declines, not uncertain native ownership.
"""
import logging
import threading
import time
import weakref
from dataclasses import dataclass

import torch

from backend import aimdo_policy as policy
from backend.aimdo_allocator import AimdoWeightRegion, PartSpec, plan_region, VBAR_PAGE_SIZE
from backend.aimdo_safety import (AimdoOwnershipError, complete_pending, finish_failed_copy,
                                  kept_owner, missing_page_bytes, workspace_admits,
                                  same_layout, page_capacity)

logger = logging.getLogger("aimdo")
MIB = 1024**2


def _version(tensor):
    try:
        value = tensor._version
    except RuntimeError:
        return None
    return value if type(value) is int else None


def _nbytes(tensor):
    return int(tensor.numel()) * int(tensor.element_size())


class DenseSnapshot:
    __slots__ = ("source", "version", "dtype", "shape", "nbytes", "layout_key", "pointer", "stride")

    def __init__(self, source):
        self.source = source
        self.version = _version(source)
        self.dtype = source.dtype
        self.shape = tuple(source.shape)
        self.nbytes = _nbytes(source)
        self.pointer = source.data_ptr()
        self.stride = tuple(source.stride())
        self.layout_key = (self.dtype, self.shape, self.nbytes, self.stride)

    @classmethod
    def capture(cls, source):
        if policy._dense_decline(source, "tensor") is not None:
            return None
        try:
            return cls(source)
        except (RuntimeError, TypeError, AttributeError):
            return None

    def matches(self, source):
        return (source is self.source and _version(source) == self.version
                and source.dtype == self.dtype and tuple(source.shape) == self.shape
                and source.device.type == "cpu" and source.is_contiguous()
                and source.data_ptr() == self.pointer and tuple(source.stride()) == self.stride)


class PackedSnapshot:
    __slots__ = ("storage", "layout_key")

    def __init__(self, storage):
        self.storage = storage
        self.layout_key = (
            type(storage).__name__,
            getattr(storage, "layout", "TensorWiseINT8Layout"),
            tuple((part.dtype, tuple(part.shape), _nbytes(part)) for part in storage.parts),
            getattr(storage, "metadata", None),
            getattr(storage, "params_type", None), getattr(storage, "field_names", None),
        )

    @classmethod
    def capture(cls, source):
        if policy.quantized_decline(source) is not None:
            return None
        try:
            from backend.quantized_storage import packed_storage
            storage = packed_storage(source)
        except Exception:
            return None
        return None if storage is None else cls(storage)

    def matches(self, source):
        try:
            return bool(self.storage.matches(source))
        except Exception:
            return False


@dataclass(frozen=True)
class PartInfo:
    name: str
    dtype: object
    shape: tuple
    nbytes: int

    def spec(self):
        return PartSpec(self.name, self.nbytes)


@dataclass(frozen=True)
class EntryPlan:
    module: object
    name: object
    kind: str
    weight_snapshot: object
    bias_snapshot: object
    parts: tuple

    @property
    def has_bias(self):
        return self.bias_snapshot is not None


def _capture_entry_plan(module, name):
    source = getattr(module, "weight", None)
    bias = getattr(module, "bias", None)
    if type(source).__name__ == "QuantizedTensor":
        weight = PackedSnapshot.capture(source)
        if weight is None:
            return None
        kind = "packed"
        parts = [PartInfo(f"packed{i}", part.dtype, tuple(part.shape), _nbytes(part))
                 for i, part in enumerate(weight.storage.parts)]
    else:
        weight = DenseSnapshot.capture(source)
        if weight is None:
            return None
        kind = "dense"
        parts = [PartInfo("weight", weight.dtype, weight.shape, weight.nbytes)]
    bias_snapshot = None
    if bias is not None:
        bias_snapshot = DenseSnapshot.capture(bias)
        if bias_snapshot is None:
            return None
        parts.append(PartInfo("bias", bias_snapshot.dtype, bias_snapshot.shape, bias_snapshot.nbytes))
    if not parts:
        return None
    return EntryPlan(module, name, kind, weight, bias_snapshot, tuple(parts))


def _view_raw(raw, info):
    viewed = raw.view(info.dtype)
    if info.shape == ():
        if viewed.numel() != 1:
            raise RuntimeError("scalar VBAR tensor size mismatch")
        return viewed[0]
    return viewed.view(info.shape)


class AimdoLease:
    __slots__ = ("entry", "owner", "weight", "bias", "device", "stream", "released")

    def __init__(self, entry, owner, weight, bias, device, stream=None):
        self.entry = entry
        self.owner = owner
        self.weight = weight
        self.bias = bias
        self.device = device
        self.stream = stream
        self.released = False


class AimdoEntry:
    """One module slot inside a model-owned VBAR region."""

    def __init__(self, owner, module, name, kind, weight_snapshot, bias_snapshot, parts, slot):
        self.owner_ref = weakref.ref(owner)
        self.module_ref = weakref.ref(module)
        self.name = name
        self.kind = kind
        self.weight_snapshot = weight_snapshot
        self.bias_snapshot = bias_snapshot
        self.parts = parts
        self.slot = slot
        self.signature = None
        self.ready_event = None
        self.pin_count = 0
        self.lease_count = 0
        self.revision = 0
        self.copy_count = 0
        self.reuse_count = 0
        self.disabled = False
        self.closed = False

    @property
    def owner(self):
        return None if self.closed else self.owner_ref()

    @property
    def has_bias(self):
        return self.bias_snapshot is not None

    def _disable(self, reason):
        if not self.disabled:
            logger.debug("AIMDO disabled mapping for %s: %s", self.name, reason)
        self.disabled = True
        self.signature = None

    def needs_refresh(self):
        module = self.module_ref()
        if module is None:
            return True
        weight = getattr(module, "weight", None)
        bias = getattr(module, "bias", None)
        return (weight is None or self.weight_snapshot is None
                or not self.weight_snapshot.matches(weight)
                or (bias is None) != (self.bias_snapshot is None)
                or bias is not None and not self.bias_snapshot.matches(bias))

    def refresh(self):
        """Validate source identities/versions and refresh changed CPU values.

        A changed tensor with the same layout is copied into its existing VBAR
        slot on the next use. A layout change retires this slot permanently to
        avoid ever reinterpreting a mapped address with a different shape/dtype.
        """
        if self.closed or self.disabled:
            return False
        module = self.module_ref()
        if module is None:
            self._disable("module owner is gone")
            return False
        source = getattr(module, "weight", None)
        bias = getattr(module, "bias", None)
        if source is None:
            self._disable("weight source is missing")
            return False
        if type(source).__name__ == "QuantizedTensor":
            if self.kind != "packed":
                self._disable("weight changed from dense to quantized")
                return False
            snapshot = self.weight_snapshot
            if snapshot is None or not snapshot.matches(source):
                replacement = PackedSnapshot.capture(source)
                if replacement is None or snapshot is None or replacement.layout_key != snapshot.layout_key:
                    self._disable("quantized storage layout changed")
                    return False
                self.weight_snapshot = replacement
                self.signature = None
                self.revision += 1
        else:
            if self.kind != "dense":
                self._disable("weight changed from quantized to dense")
                return False
            snapshot = self.weight_snapshot
            if snapshot is None or not snapshot.matches(source):
                replacement = DenseSnapshot.capture(source)
                if replacement is None or snapshot is None or replacement.layout_key != snapshot.layout_key:
                    self._disable("dense weight layout changed")
                    return False
                self.weight_snapshot = replacement
                self.signature = None
                self.revision += 1
        if self.has_bias:
            if bias is None:
                self._disable("bias was removed")
                return False
            snapshot = self.bias_snapshot
            if not snapshot.matches(bias):
                replacement = DenseSnapshot.capture(bias)
                if replacement is None or replacement.layout_key != snapshot.layout_key:
                    self._disable("bias layout changed")
                    return False
                self.bias_snapshot = replacement
                self.signature = None
                self.revision += 1
        elif bias is not None:
            self._disable("bias was added")
            return False
        return True

    def source_parts(self):
        if self.kind == "packed":
            parts = list(self.weight_snapshot.storage.parts)
        else:
            parts = [self.weight_snapshot.source]
        if self.has_bias:
            parts.append(self.bias_snapshot.source)
        return tuple(parts)

    def _build_weight_bias(self, mapped_parts):
        if self.kind == "packed":
            count = len(self.weight_snapshot.storage.parts)
            weight = self.weight_snapshot.storage.rebuild(tuple(mapped_parts[:count]))
        else:
            count = 1
            weight = mapped_parts[0]
        bias = mapped_parts[count] if self.has_bias else None
        return weight, bias

    def materialize(self, device, stream=None):
        owner = self.owner
        if owner is None or owner.closed or self.disabled:
            return None
        region = owner.region
        # The acquisition resolves the stream before entering the native API.
        try:
            # Reopen the native watermark after explicit reclamation only
            # after the shared workspace check has admitted this fault.
            if region.needs_prioritize:
                region.prioritize()
            signature = region.fault(self.slot)
        except MemoryError:
            return None
        except Exception as error:
            owner.fail(error, "VBAR fault failed")
        if signature is None:
            return None
        self.pin_count += 1
        old_signature = self.signature
        try:
            mapped = [_view_raw(region.raw_tensor(self.slot, part.name), part)
                      for part in self.parts]
            need_copy = old_signature is None or not region.signature_equal(signature, old_signature)
            if need_copy:
                sources = self.source_parts()
                if len(sources) != len(mapped):
                    raise RuntimeError("AIMDO source and mapped part counts differ")
                for dst, src in zip(mapped, sources):
                    dst.copy_(src, non_blocking=True)
                if stream is not None:
                    try:
                        event = torch.cuda.Event()
                        event.record(stream)
                        self.ready_event = event
                    except Exception:
                        try:
                            stream.synchronize()
                        except BaseException as error:
                            owner.fail(error, "Could not synchronize VBAR copy")
                        self.ready_event = None
                self.signature = signature
                self.copy_count += 1
            else:
                if self.ready_event is not None and stream is not None:
                    stream.wait_event(self.ready_event)
                self.reuse_count += 1
            return self._build_weight_bias(mapped)
        except AimdoOwnershipError:
            # Completion is uncertain; keep the native pin and source owner.
            raise
        except BaseException:
            self.signature = None
            self.ready_event = None
            # Partial submissions may still be writing to these pages. Never
            # unpin until the exact copy/consumer stream has finished.
            try:
                finish_failed_copy(stream, region.unpin, self.slot)
            except BaseException as cleanup_error:
                owner.fail(cleanup_error, "Failed materialization could not retire its pin")
            self.pin_count -= 1
            raise

    def clear_sources(self):
        self.signature = None
        self.ready_event = None
        self.weight_snapshot = None
        self.bias_snapshot = None


class AimdoRegionOwner:
    """Ties one VBAR region to its ModelPatcher and tracks stream-safe pins."""

    def __init__(self, manager, patcher, device, region):
        self.manager_ref = weakref.ref(manager)
        self.patcher_ref = weakref.ref(patcher)
        self.device = torch.device(device)
        self.region = region
        self.entries = ()
        self.lock = threading.RLock()
        self.closed = False
        self.active_leases = 0
        self.pending = []
        self.last_used = time.monotonic_ns()
        self.use_counter = 0
        self.close_errors = 0
        self.failed = False
        self.revision = getattr(patcher, "patches_uuid", None)
        self.scope = tuple(getattr(patcher.model, "_forge_placement_scope", ()))
        self.budget = None

    def fail(self, error, message):
        from backend.transfer_ownership import poison_transfer
        self.failed = True
        poison_transfer(self, error, message)
        manager = self.manager_ref()
        failure = AimdoOwnershipError(message + ": " + str(error))
        if manager is not None:
            manager._failure = str(failure)
        raise failure from error

    def quiesce(self):
        if self.failed:
            raise AimdoOwnershipError("AIMDO owner is poisoned; restart the process")
        if self.active_leases:
            raise AimdoOwnershipError("Cannot mutate or close a VBAR with live leases")
        try:
            complete_pending(self.pending, self.region.unpin, synchronize=True)
        except BaseException as error:
            self.fail(error, "Could not drain VBAR consumers")
        if any(entry.pin_count for entry in self.entries):
            self.fail(RuntimeError("unretired native pin"), "VBAR pin accounting mismatch")

    def touch(self):
        self.last_used = time.monotonic_ns()
        self.use_counter += 1

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.quiesce()
            try:
                self.region.close()
            except BaseException as error:
                self.fail(error, "Could not close VBAR region")
            for entry in self.entries:
                module = entry.module_ref()
                if module is not None and getattr(module, "_aimdo_entry", None) is entry:
                    delattr(module, "_aimdo_entry")
                entry.closed = True
                entry.clear_sources()
            self.closed = True


class AimdoResidencyManager:
    """Owns all VBAR regions registered by opt-in patchers."""

    def __init__(self, vbar_factory, tensor_factory, signature_compare=None, *, device_type="cuda"):
        self._vbar_factory = vbar_factory
        self._tensor_factory = tensor_factory
        self._signature_compare = signature_compare
        self._device_type = device_type
        self._owners = []
        self._lock = threading.RLock()
        self._reclaim_calls = 0
        self._reclaimed_bytes = 0
        self._owner_counter = 0
        self._failure = None
        self._failed_reservations = []

    def _fail_reservation(self, vbar, error):
        if vbar is not None:
            self._failed_reservations.append(vbar)
        from backend.transfer_ownership import poison_transfer
        self._failure = poison_transfer((self, vbar), error, "VBAR reservation/cleanup failed")
        raise AimdoOwnershipError(self._failure) from error

    def ensure_healthy(self):
        if self._failure is not None:
            raise AimdoOwnershipError("AIMDO requires process restart: " + self._failure)
        from backend.transfer_ownership import ensure_transfer_healthy
        ensure_transfer_healthy()

    def _prune(self):
        self._owners = [owner for owner in self._owners if not owner.closed]

    def _live_owners(self):
        with self._lock:
            self._prune()
            return list(self._owners)

    def before_placement(self, patcher, *, invalidate=False):
        self.ensure_healthy()
        owner = getattr(patcher, "_aimdo_owner", None)
        if owner is None:
            return
        with owner.lock:
            owner.quiesce()
            owner.budget = None
            if (invalidate or owner.patcher_ref() is not patcher
                    or owner.revision != getattr(patcher, "patches_uuid", None)
                    or owner.scope != tuple(getattr(patcher.model, "_forge_placement_scope", ()))):
                self.close_patcher(patcher)

    @staticmethod
    def _memory(device):
        from backend.physical_vram import clamp_physical_free
        try:
            free, _ = torch.cuda.mem_get_info(device)
            stats = torch.cuda.memory_stats(device)
            reusable = max(0, stats["reserved_bytes.all.current"] - stats["active_bytes.all.current"])
            return clamp_physical_free(free, device), reusable, stats["allocated_bytes.all.current"]
        except (AssertionError, KeyError, AttributeError):
            return None

    def _missing_pages(self, owner, entry):
        try:
            return missing_page_bytes(entry.slot.offset, entry.slot.size,
                                      owner.region.get_residency(), VBAR_PAGE_SIZE)
        except Exception as error:
            owner.fail(error, "VBAR residency query failed")

    def prefer_mapping(self, module, device=None, dtype=None, *, resident_only=False):
        self.ensure_healthy()
        entry = getattr(module, "_aimdo_entry", None)
        owner = entry.owner if entry is not None else None
        if owner is None or owner.closed or entry.closed or entry.disabled:
            return False
        target = owner.device if device is None else torch.device(device)
        if (target.type != owner.device.type
                or target.index is not None and target.index != owner.device.index):
            return False
        with owner.lock:
            if (owner.closed or entry.closed or entry.disabled or owner.budget is None
                    or policy.execution_decline(module, target, dtype) is not None
                    or entry.needs_refresh()):
                return False
            missing = self._missing_pages(owner, entry)
            if resident_only:
                return missing == 0 and entry.signature is not None
            return self._admit(owner, entry, missing=missing)

    def _admit(self, owner, entry, *, missing=None):
        if owner.budget is None:
            return False
        reserve, scratch, baseline = owner.budget
        if missing is None:
            missing = self._missing_pages(owner, entry)
        if missing == 0:
            return True
        try:
            sample = self._memory(owner.device)
        except RuntimeError as error:
            owner.fail(error, "CUDA workspace query failed")
        return (sample is not None and workspace_admits(
            missing, *sample, baseline, reserve, scratch))

    def prepare_patcher(self, patcher, device, modules):
        device = torch.device(device)
        if device.type != self._device_type:
            return 0
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.before_placement(patcher)
        old = getattr(patcher, "_aimdo_owner", None)
        raw = []
        names = {}
        for item in modules:
            if isinstance(item, tuple) and len(item) == 2:
                name, module = item
            else:
                name, module = None, item
            names[id(module)] = name
            raw.append(module)
        plans = []
        for module in policy.order_modules(raw):
            if policy.decline_reason(module) is not None:
                continue
            try:
                plan = _capture_entry_plan(module, names.get(id(module)))
            except (RuntimeError, TypeError, ValueError, AttributeError) as error:
                logger.debug("AIMDO skipped module %s during capture: %s",
                             names.get(id(module)), error)
                continue
            if plan is None:
                continue
            plans.append(plan)
        if not plans:
            self.close_patcher(patcher)
            return 0
        if old is not None and old.device == device:
            prefix = page_capacity(plans, old.region.max_size,
                                   lambda plan: plan_region(((0, tuple(p.spec() for p in plan.parts)),)).total_size)
            if same_layout(old.entries, prefix):
                return len(old.entries)
        self.close_patcher(patcher)
        slot_specs = [(index, tuple(part.spec() for part in plan.parts))
                      for index, plan in enumerate(plans)]
        device_index = device.index
        if device_index is None:
            try:
                device_index = torch.cuda.current_device() if device.type == "cuda" else 0
            except Exception:
                device_index = 0
        owner_device = torch.device(device.type, int(device_index)) if device.type == "cuda" else device
        vbar = None
        try:
            layout = plan_region(slot_specs)
            vbar = self._vbar_factory(layout.total_size, int(device_index))
            # Some native builds cap virtual ranges at device capacity. Never
            # construct a slot past the actual range, even if alloc accepts it.
            capacity = int(vbar.get_nr_pages()) * VBAR_PAGE_SIZE
            plans = page_capacity(plans, capacity,
                                  lambda plan: plan_region(((0, tuple(p.spec() for p in plan.parts)),)).total_size)
            if not plans:
                if vbar.close() is False:
                    raise RuntimeError("Empty VBAR close failed")
                return 0
            layout = plan_region(slot_specs[:len(plans)])
            region = AimdoWeightRegion(vbar, layout, self._tensor_factory,
                                       self._signature_compare, device=owner_device)
        except MemoryError:
            if vbar is not None:
                try:
                    if vbar.close() is False:
                        raise RuntimeError("VBAR reservation close failed")
                except BaseException as error:
                    self._fail_reservation(vbar, error)
            logger.info("AIMDO VBAR reservation declined; keeping ordinary transfer")
            return 0
        except BaseException as error:
            self._fail_reservation(vbar, error)
        owner = AimdoRegionOwner(self, patcher, owner_device, region)
        # Strong registration precedes publication. Losing the last patcher
        # reference cannot run a native destructor with pending consumers.
        with self._lock:
            self._owner_counter += 1
            self._owners.append(owner)
        try:
            entries = []
            owner.entries = entries
            for index, plan in enumerate(plans):
                entry = AimdoEntry(owner, plan.module, plan.name, plan.kind,
                                   plan.weight_snapshot, plan.bias_snapshot,
                                   plan.parts, layout.slots[index])
                module = plan.module
                previous = getattr(module, "_aimdo_entry", None)
                if previous is not None:
                    # A module could only reach here without a patcher owner in
                    # unusual extension reuse. Never overwrite a live mapping.
                    previous_owner = previous.owner
                    if previous_owner is not None and previous_owner is not owner and not previous_owner.closed:
                        raise RuntimeError("module already owns an active AIMDO mapping")
                entries.append(entry)
                module._aimdo_entry = entry
            owner.entries = tuple(entries)
            setattr(patcher, "_aimdo_owner", owner)
            logger.info("AIMDO VBAR: %.1f MiB virtual address space, %d offloaded module(s) on %s",
                        layout.total_size / MIB, len(entries), device)
            return len(entries)
        except BaseException:
            owner.close()
            with self._lock:
                self._prune()
            raise

    def close_patcher(self, patcher):
        owner = getattr(patcher, "_aimdo_owner", None)
        if owner is not None:
            owner.close()
            setattr(patcher, "_aimdo_owner", None)
        with self._lock:
            self._prune()

    def activate_patcher(self, patcher, device=None, *, reserve=None):
        self.ensure_healthy()
        owner = getattr(patcher, "_aimdo_owner", None)
        if owner is None or owner.closed:
            return False
        if device is not None:
            try:
                device = torch.device(device)
            except (RuntimeError, TypeError):
                return False
            if device.type != owner.device.type or (device.index is not None and owner.device.index is not None
                                                      and device.index != owner.device.index):
                return False
        with owner.lock:
            if owner.closed:
                return False
            owner.quiesce()
            owner.touch()
            if reserve is not None:
                try:
                    sample = self._memory(owner.device)
                except RuntimeError as error:
                    owner.fail(error, "CUDA activation budget query failed")
                scratch = max(0, getattr(patcher.model, "model_offload_buffer_memory", 0))
                reserve = max(0, reserve)
                # Warm mappings also compete with a new, possibly larger
                # adaptive reserve. Release completed pages before the next
                # forward, not just when its next page fault happens.
                if sample is not None:
                    deficit = max(0, reserve + scratch - sample[0] - sample[1])
                    if deficit:
                        try:
                            self._reclaimed_bytes += owner.region.free_memory(deficit)
                            sample = self._memory(owner.device)
                        except Exception as error:
                            owner.fail(error, "Could not establish warm workspace headroom")
                owner.budget = (reserve, scratch, sample[2]) if sample is not None else None
            try:
                owner.region.prioritize()
            except Exception as error:
                owner.fail(error, "VBAR activation failed")
            return True

    def _flush_owner(self, owner, *, synchronize=False):
        with owner.lock:
            if owner.closed:
                return 0
            if owner.failed:
                self.ensure_healthy()
            try:
                return complete_pending(owner.pending, owner.region.unpin, synchronize=synchronize)
            except BaseException as error:
                owner.fail(error, "Deferred VBAR unpin failed")

    def flush(self, device=None, *, synchronize=False):
        self.ensure_healthy()
        completed = 0
        target = None if device is None else torch.device(device)
        for owner in self._live_owners():
            if target is not None and (target.type != owner.device.type
                                       or target.index is not None and target.index != owner.device.index):
                continue
            completed += self._flush_owner(owner, synchronize=synchronize)
            if owner.patcher_ref() is None and not owner.active_leases:
                owner.close()
        return completed

    @staticmethod
    def _kept_owner_ids(keep=()):
        result = set()
        for item in keep or ():
            if isinstance(item, AimdoRegionOwner):
                result.add(id(item))
            else:
                owner = kept_owner(item)
                if owner is not None:
                    result.add(id(owner))
        return result

    def acquire(self, module, device, dtype=None, bias_dtype=None):
        self.ensure_healthy()
        entry = getattr(module, "_aimdo_entry", None)
        if entry is None or entry.closed or entry.disabled:
            return None
        owner = entry.owner
        if owner is None or owner.closed:
            return None
        device = torch.device(device)
        if (device.type != self._device_type or owner.device.type != self._device_type
                or device.index is not None and device.index != owner.device.index
                or policy.execution_decline(module, device, dtype, bias_dtype) is not None):
            return None
        for attempt in range(2):
            with owner.lock:
                if owner.closed or entry.closed or entry.disabled:
                    return None
                self._flush_owner(owner)
                # A changed source may overwrite the same address. Drain its
                # prior consumers first, and decline if a lease is still live.
                if entry.needs_refresh():
                    if owner.active_leases:
                        return None
                    owner.quiesce()
                # Never overwrite an invalidated slot with prior consumers
                # still using it (including a failed reuse/wait on a stream).
                if entry.signature is None and entry.pin_count:
                    return None
                if not entry.refresh() or not self._admit(owner, entry):
                    return None
                owner.touch()
                try:
                    consumer_stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
                except Exception as error:
                    owner.fail(error, "Could not establish VBAR consumer stream")
                try:
                    result = entry.materialize(device, consumer_stream)
                except torch.cuda.OutOfMemoryError as error:
                    from backend.memory_errors import is_cuda_allocation_oom
                    if not is_cuda_allocation_oom(error):
                        raise
                    result = None
                    failed_copy = True
                else:
                    failed_copy = False
                if result is not None:
                    weight, bias = result
                    # Pin and lease publication are atomic under the owner lock.
                    try:
                        lease = AimdoLease(entry, owner, weight, bias, owner.device, consumer_stream)
                    except BaseException:
                        try:
                            finish_failed_copy(consumer_stream, owner.region.unpin, entry.slot)
                        except BaseException as error:
                            owner.fail(error, "Could not retire an unpublished VBAR lease")
                        entry.pin_count -= 1
                        raise
                    entry.lease_count += 1
                    owner.active_leases += 1
                    return lease
            if not failed_copy or attempt:
                return None
            self.reclaim(owner.device, entry.slot.size, keep=(owner,))
        return None

    def release(self, lease, stream=None):
        if lease is None or lease.released:
            return
        entry, owner = lease.entry, lease.owner
        with owner.lock:
            if lease.released:
                return
            if owner.closed or entry.closed or owner.failed:
                self.ensure_healthy()
                raise AimdoOwnershipError("Lease owner is no longer valid")
            try:
                if owner.device.type == "cuda":
                    if stream is None:
                        stream = torch.cuda.current_stream(owner.device)
                    if lease.stream is not None and stream != lease.stream:
                        # Unusual stream handoff: both copy and consuming
                        # streams must finish before the pin may be retired.
                        lease.stream.synchronize()
                    try:
                        event = torch.cuda.Event()
                        event.record(stream)
                    except Exception:
                        stream.synchronize()
                        owner.region.unpin(entry.slot)
                        entry.pin_count -= 1
                    else:
                        owner.pending.append((entry, event))
                else:
                    owner.region.unpin(entry.slot)
                    entry.pin_count -= 1
            except BaseException as error:
                owner.fail(error, "Could not establish lease completion")
            lease.released = True
            entry.lease_count -= 1
            owner.active_leases -= 1

    def reclaim(self, device, requested, keep=(), exclude=None):
        try:
            device = torch.device(device)
        except (RuntimeError, TypeError):
            return 0
        if device.type != self._device_type:
            return 0
        keep_ids = self._kept_owner_ids(keep)
        if exclude is not None:
            if isinstance(exclude, AimdoRegionOwner):
                keep_ids.add(id(exclude))
            else:
                owner = getattr(exclude, "_aimdo_owner", None)
                if owner is not None:
                    keep_ids.add(id(owner))
        self._reclaim_calls += 1
        self.flush(device)
        owners = [owner for owner in self._live_owners()
                  if owner.device.type == device.type
                  and (device.index is None or owner.device.index == device.index)
                  and id(owner) not in keep_ids
                  and not owner.closed]
        # Pending events represent just-finished compute. Under real pressure,
        # synchronize only candidate idle regions, then unpin them so their
        # pages can be returned to the ordinary allocator.
        for owner in owners:
            if owner.active_leases == 0 and owner.pending:
                self._flush_owner(owner, synchronize=True)
        try:
            needed = int(requested) if requested != float("inf") else (1 << 62)
        except (TypeError, ValueError, OverflowError):
            needed = 1 << 62
        if needed <= 0:
            return 0
        total = 0
        for owner in sorted(owners, key=lambda item: (item.last_used, item.use_counter)):
            if needed - total <= 0:
                break
            with owner.lock:
                if owner.closed or owner.active_leases or owner.pending or any(e.pin_count for e in owner.entries):
                    continue
                try:
                    loaded = owner.region.loaded_size()
                    if loaded <= 0:
                        continue
                    freed = owner.region.free_memory(min(needed - total, loaded))
                except Exception as error:
                    owner.fail(error, "VBAR reclaim failed")
                if freed > 0:
                    total += freed
        self._reclaimed_bytes += total
        if total:
            logger.info("AIMDO reclaimed %.1f MiB of idle VBAR residency under memory pressure", total / MIB)
        return total

    def reclaimable_bytes(self, device=None, keep=()):
        target = None if device is None else torch.device(device)
        keep_ids = self._kept_owner_ids(keep)
        total = 0
        self.flush(device)
        for owner in self._live_owners():
            if target is not None and (target.type != owner.device.type
                                       or target.index is not None and target.index != owner.device.index):
                continue
            with owner.lock:
                if (owner.closed or id(owner) in keep_ids or owner.active_leases
                        or owner.pending or any(e.pin_count for e in owner.entries)):
                    continue
                try:
                    # Count only actually mapped, unpinned pages. Virtual
                    # capacity and protected native pins are not reclaimable.
                    total += sum((flag & 3) == 1 for flag in owner.region.get_residency()) * VBAR_PAGE_SIZE
                except Exception as error:
                    owner.fail(error, "VBAR reclaimable memory query failed")
        return total

    def resident_bytes(self, device=None):
        target = None if device is None else torch.device(device)
        total = 0
        for owner in self._live_owners():
            if target is not None and (target.type != owner.device.type
                                       or target.index is not None and target.index != owner.device.index):
                continue
            with owner.lock:
                if not owner.closed:
                    try:
                        total += owner.region.loaded_size()
                    except Exception:
                        pass
        return total

    def virtual_bytes(self, device=None):
        target = None if device is None else torch.device(device)
        total = 0
        for owner in self._live_owners():
            if target is not None and (target.type != owner.device.type
                                       or target.index is not None and target.index != owner.device.index):
                continue
            total += owner.region.max_size
        return total

    def telemetry(self, device=None):
        target = None if device is None else torch.device(device)
        owners = []
        for owner in self._live_owners():
            if target is not None and (target.type != owner.device.type
                                       or target.index is not None and target.index != owner.device.index):
                continue
            owners.append(owner)
        entries = [entry for owner in owners for entry in owner.entries]
        return {
            "regions": len(owners),
            "slots": len(entries),
            "virtual_bytes": sum(owner.region.max_size for owner in owners),
            "resident_bytes": sum(owner.region.loaded_size() for owner in owners),
            "active_leases": sum(owner.active_leases for owner in owners),
            "pending_unpins": sum(len(owner.pending) for owner in owners),
            "pinned_entries": sum(1 for entry in entries if entry.pin_count > 0),
            "copy_materializations": sum(entry.copy_count for entry in entries),
            "mapping_reuses": sum(entry.reuse_count for entry in entries),
            "disabled_entries": sum(1 for entry in entries if entry.disabled),
            "fault_calls": sum(owner.region._fault_calls for owner in owners),
            "prioritize_calls": sum(owner.region._prioritize_calls for owner in owners),
            "reclaim_calls": self._reclaim_calls,
            "reclaimed_bytes": self._reclaimed_bytes,
            "owner_counter": self._owner_counter,
            "ownership_failure": self._failure,
        }

    def close_all(self):
        self.ensure_healthy()
        for owner in self._live_owners():
            owner.close()
        with self._lock:
            self._prune()
