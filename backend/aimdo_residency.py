"""Model-owned AIMDO VBAR weight residency and demand materialization.

The manager keeps the canonical CPU source tensors in the patcher and maps
eligible weights into a model-owned VBAR region. A valid mapped page is reused
without copying again; evicted or changed pages are repopulated before use.
Fallback to Neo's ordinary transfer path is always available.
"""
import logging
import threading
import time
import weakref
from dataclasses import dataclass

import torch

from backend import aimdo_policy as policy
from backend.aimdo_allocator import AimdoWeightRegion, PartSpec, plan_region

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
    __slots__ = ("source", "version", "dtype", "shape", "nbytes", "layout_key")

    def __init__(self, source):
        self.source = source
        self.version = _version(source)
        self.dtype = source.dtype
        self.shape = tuple(source.shape)
        self.nbytes = _nbytes(source)
        self.layout_key = (self.dtype, self.shape, self.nbytes)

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
                and source.device.type == "cpu" and source.is_contiguous())


class PackedSnapshot:
    __slots__ = ("storage", "layout_key")

    def __init__(self, storage):
        self.storage = storage
        self.layout_key = (
            type(storage).__name__,
            getattr(storage, "layout", "TensorWiseINT8Layout"),
            tuple((part.dtype, tuple(part.shape), _nbytes(part)) for part in storage.parts),
            getattr(storage, "metadata", None),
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
    __slots__ = ("entry", "owner", "weight", "bias", "device", "released")

    def __init__(self, entry, owner, weight, bias, device):
        self.entry = entry
        self.owner = owner
        self.weight = weight
        self.bias = bias
        self.device = device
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

    def _fault(self, region):
        signature = region.fault(self.slot)
        if signature is not None:
            return signature
        # An explicit reclaim from this region invalidates the page mapping and
        # needs one prioritize before pages can be faulted back. Ordinary VBAR
        # watermark failures (another model took priority) are left to the
        # native fallback, matching AIMDO's anti-thrash watermark behavior; the
        # model's next load/activation calls prioritize().
        if region.needs_prioritize:
            region.prioritize()
            return region.fault(self.slot)
        return None

    def materialize(self, device):
        owner = self.owner
        if owner is None or owner.closed or self.disabled:
            return None
        region = owner.region
        try:
            signature = self._fault(region)
        except MemoryError:
            return None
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
                if device.type == "cuda":
                    try:
                        event = torch.cuda.Event()
                        event.record(torch.cuda.current_stream(device))
                        self.ready_event = event
                    except Exception:
                        # Keep correctness if event creation/recording fails:
                        # wait for the queued copies before publishing reuse.
                        torch.cuda.current_stream(device).synchronize()
                        self.ready_event = None
                self.signature = signature
                self.copy_count += 1
            else:
                if self.ready_event is not None and device.type == "cuda":
                    torch.cuda.current_stream(device).wait_event(self.ready_event)
                self.reuse_count += 1
            return self._build_weight_bias(mapped)
        except BaseException:
            self.signature = None
            self.ready_event = None
            try:
                region.unpin(self.slot)
            except Exception:
                pass
            finally:
                self.pin_count = max(0, self.pin_count - 1)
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

    def touch(self):
        self.last_used = time.monotonic_ns()
        self.use_counter += 1

    def close(self):
        with self.lock:
            if self.closed:
                return
            errors = []
            for entry, event in list(self.pending):
                try:
                    event.synchronize()
                except Exception as error:
                    errors.append(error)
                try:
                    self.region.unpin(entry.slot)
                except Exception as error:
                    errors.append(error)
                entry.pin_count = max(0, entry.pin_count - 1)
            self.pending.clear()
            if self.active_leases and self.device.type == "cuda":
                try:
                    torch.cuda.synchronize(self.device)
                except Exception as error:
                    errors.append(error)
            for entry in self.entries:
                module = entry.module_ref()
                if module is not None and getattr(module, "_aimdo_entry", None) is entry:
                    try:
                        delattr(module, "_aimdo_entry")
                    except AttributeError:
                        pass
                entry.closed = True
                entry.pin_count = 0
                entry.lease_count = 0
                entry.clear_sources()
            self.closed = True
            self.active_leases = 0
            try:
                self.region.close()
            except Exception as error:
                errors.append(error)
            self.close_errors = len(errors)
            if errors:
                logger.warning("AIMDO VBAR close encountered %d cleanup error(s): %s",
                               len(errors), errors[0])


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

    def _prune(self):
        self._owners = [ref for ref in self._owners if (owner := ref()) is not None and not owner.closed]

    def _live_owners(self):
        result = []
        with self._lock:
            self._prune()
            for ref in self._owners:
                owner = ref()
                if owner is not None and not owner.closed:
                    result.append(owner)
        return result

    def prepare_patcher(self, patcher, device, modules):
        device = torch.device(device)
        if device.type != self._device_type:
            return 0
        self.close_patcher(patcher)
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
            return 0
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
            region = AimdoWeightRegion(vbar, layout, self._tensor_factory,
                                       self._signature_compare, device=owner_device)
        except MemoryError:
            if vbar is not None:
                try:
                    vbar.close()
                except Exception:
                    pass
            logger.info("AIMDO VBAR reservation declined for %.1f MiB",
                        sum(part.nbytes for plan in plans for part in plan.parts) / MIB)
            return 0
        except Exception as error:
            if vbar is not None:
                try:
                    vbar.close()
                except Exception:
                    pass
            logger.warning("AIMDO VBAR creation failed; keeping native fallback: %s", error)
            return 0
        owner = AimdoRegionOwner(self, patcher, owner_device, region)
        try:
            entries = []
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
                module._aimdo_entry = entry
                entries.append(entry)
            owner.entries = tuple(entries)
            setattr(patcher, "_aimdo_owner", owner)
            with self._lock:
                self._owner_counter += 1
                self._owners.append(weakref.ref(owner))
            logger.info("AIMDO VBAR: %.1f MiB virtual address space, %d offloaded module(s) on %s",
                        layout.total_size / MIB, len(entries), device)
            return len(entries)
        except Exception as error:
            logger.warning("AIMDO region publication failed; keeping native fallback: %s", error)
            owner.close()
            return 0

    def close_patcher(self, patcher):
        owner = getattr(patcher, "_aimdo_owner", None)
        if owner is not None:
            try:
                setattr(patcher, "_aimdo_owner", None)
            except Exception:
                pass
            owner.close()
        with self._lock:
            self._prune()

    def activate_patcher(self, patcher, device=None):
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
            owner.touch()
            try:
                owner.region.prioritize()
            except Exception as error:
                logger.warning("AIMDO prioritize failed: %s", error)
                return False
            return True

    def _flush_owner(self, owner, *, synchronize=False):
        with owner.lock:
            if owner.closed or not owner.pending:
                return 0
            remaining = []
            completed = 0
            for entry, event in owner.pending:
                done = synchronize
                if not done:
                    try:
                        done = bool(event.query())
                    except Exception:
                        raise
                if not done:
                    remaining.append((entry, event))
                    continue
                if synchronize:
                    event.synchronize()
                owner.region.unpin(entry.slot)
                entry.pin_count = max(0, entry.pin_count - 1)
                completed += 1
            owner.pending = remaining
            return completed

    def flush(self, device=None, *, synchronize=False):
        completed = 0
        target = None if device is None else torch.device(device)
        for owner in self._live_owners():
            if target is not None and (target.type != owner.device.type
                                       or target.index is not None and target.index != owner.device.index):
                continue
            try:
                completed += self._flush_owner(owner, synchronize=synchronize)
            except Exception as error:
                logger.warning("AIMDO deferred unpin failed on %s: %s", owner.device, error)
                raise
        return completed

    @staticmethod
    def _kept_owner_ids(keep=()):
        result = set()
        for item in keep or ():
            if isinstance(item, AimdoRegionOwner):
                result.add(id(item))
            else:
                owner = getattr(item, "_aimdo_owner", None)
                if owner is not None:
                    result.add(id(owner))
        return result

    def acquire(self, module, device, dtype=None, bias_dtype=None):
        entry = getattr(module, "_aimdo_entry", None)
        if entry is None or entry.closed or entry.disabled:
            return None
        owner = entry.owner
        if owner is None or owner.closed:
            return None
        try:
            device = torch.device(device)
        except (RuntimeError, TypeError):
            return None
        if owner.device.type != self._device_type or device.type != self._device_type:
            return None
        if device.index is not None and owner.device.index is not None and device.index != owner.device.index:
            return None
        if policy.execution_decline(module, device, dtype, bias_dtype) is not None:
            return None
        result = None
        for attempt in range(2):
            with owner.lock:
                if owner.closed or entry.closed or entry.disabled:
                    return None
                try:
                    self._flush_owner(owner)
                except Exception as error:
                    logger.warning("AIMDO deferred unpin failed while acquiring %s: %s",
                                   entry.name, error)
                    raise
                if not entry.refresh():
                    return None
                owner.touch()
                try:
                    result = entry.materialize(device)
                except torch.cuda.OutOfMemoryError:
                    result = "oom"
                except MemoryError:
                    result = None
            if result != "oom":
                break
            if attempt == 0:
                try:
                    self.reclaim(owner.device, entry.slot.size, keep=(owner,), exclude=owner)
                except Exception as error:
                    logger.warning("AIMDO pressure reclaim before materialization retry failed: %s", error)
                continue
            result = None
        if result is None or result == "oom":
            return None
        weight, bias = result
        lease = AimdoLease(entry, owner, weight, bias, owner.device)
        with owner.lock:
            if owner.closed or entry.closed:
                try:
                    owner.region.unpin(entry.slot)
                except Exception:
                    pass
                entry.pin_count = max(0, entry.pin_count - 1)
                lease.released = True
                return None
            entry.lease_count += 1
            owner.active_leases += 1
        return lease

    def release(self, lease, stream=None):
        if lease is None or lease.released:
            return
        lease.released = True
        entry, owner = lease.entry, lease.owner
        with owner.lock:
            if owner.closed or entry.closed:
                entry.lease_count = max(0, entry.lease_count - 1)
                entry.pin_count = max(0, entry.pin_count - 1)
                return
            entry.lease_count = max(0, entry.lease_count - 1)
            owner.active_leases = max(0, owner.active_leases - 1)
            if stream is None or owner.device.type != "cuda":
                owner.region.unpin(entry.slot)
                entry.pin_count = max(0, entry.pin_count - 1)
                return
            try:
                event = torch.cuda.Event()
                event.record(stream)
            except Exception:
                # Do not unpin a page whose consuming kernel may still be
                # running. If the stream cannot be synchronized, the CUDA
                # context failure must surface rather than be hidden.
                stream.synchronize()
                owner.region.unpin(entry.slot)
                entry.pin_count = max(0, entry.pin_count - 1)
                return
            owner.pending.append((entry, event))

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
        try:
            self.flush(device)
        except Exception:
            pass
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
                try:
                    self._flush_owner(owner, synchronize=True)
                except Exception as error:
                    logger.warning("AIMDO pending unpin synchronization failed during reclaim: %s", error)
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
                if owner.closed or owner.active_leases or owner.pending:
                    continue
                try:
                    loaded = owner.region.loaded_size()
                    if loaded <= 0:
                        continue
                    freed = owner.region.free_memory(min(needed - total, loaded))
                except Exception as error:
                    logger.warning("AIMDO VBAR reclaim failed on %s: %s", owner.device, error)
                    continue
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
        try:
            self.flush(device)
        except Exception:
            return 0
        for owner in self._live_owners():
            if target is not None and (target.type != owner.device.type
                                       or target.index is not None and target.index != owner.device.index):
                continue
            if id(owner) in keep_ids or owner.active_leases or owner.pending:
                continue
            with owner.lock:
                if not owner.closed:
                    try:
                        total += owner.region.loaded_size()
                    except Exception:
                        pass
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
        }

    def close_all(self):
        for owner in self._live_owners():
            try:
                owner.close()
            except Exception as error:
                logger.warning("AIMDO region close failed: %s", error)
        with self._lock:
            self._owners.clear()
