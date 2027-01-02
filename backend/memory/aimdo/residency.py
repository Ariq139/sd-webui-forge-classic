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

import torch

from backend import aimdo_policy as policy
from backend.memory.aimdo.allocator import (
    VBAR_PAGE_SIZE,
    AimdoWeightRegion,
    plan_region,
)
from backend.memory.aimdo.safety import (
    AimdoOwnershipError,
    complete_pending,
    finish_failed_copy,
    kept_owner,
    missing_page_bytes,
    page_capacity,
    same_layout,
    workspace_admits,
)

logger = logging.getLogger("aimdo")
MIB = 1024**2
from backend.memory.aimdo.entries import AimdoEntry, AimdoLease
from backend.memory.aimdo.sources import (
    _capture_entry_plan,
)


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
        from backend.memory.transfer.transfer_ownership import poison_transfer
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
        from backend.memory.transfer.transfer_ownership import poison_transfer
        self._failure = poison_transfer((self, vbar), error, "VBAR reservation/cleanup failed")
        raise AimdoOwnershipError(self._failure) from error

    def ensure_healthy(self):
        if self._failure is not None:
            raise AimdoOwnershipError("AIMDO requires process restart: " + self._failure)
        from backend.memory.transfer.transfer_ownership import ensure_transfer_healthy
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
        from backend.memory.pressure.physical_vram import sample_cuda_memory
        try:
            live = sample_cuda_memory(device)
            return live.physical_free, live.reusable, live.allocated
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
                    or policy.execution_decline(module, target, dtype, bias_dtype=dtype) is not None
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
                from backend.memory_errors import fatal_cuda_error
                if fatal_cuda_error(error):
                    raise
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
                    from backend.memory.recovery.memory_errors import (
                        is_cuda_allocation_oom,
                    )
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
