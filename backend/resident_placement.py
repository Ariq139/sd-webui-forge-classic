"""Native, bounded initial H2D submission and CPU-original restoration.

Audited native denoisers may start a shadow-backed transfer under the
existing experimental profile. Custom movers, patches, views and unknown
versions keep the ordinary placement path.
"""
from collections import Counter
from contextlib import contextmanager

import psutil
import torch

from backend.resident_shadows import existing_pool, pool_for, shadow_capacity, trim_shadow_pools, weight_stamp

MIB = 1024**2


def _contract(patcher):
    from backend.modules.k_model import KModel
    from backend.nn.krea import SingleStreamDiT
    from backend.single_gpu_fastpaths import single_gpu_flag
    from backend.sampling.invariant_cache import cache_dependencies_safe
    from backend.stage_architectures import stage_roots, speculative_prefetch_safe
    from backend.patcher.base import ModelPatcher
    from backend.patcher.unet import UnetPatcher
    from backend.args import dynamic_args
    from modules.lora_schedule import blocks_parallel
    if blocks_parallel():
        return False
    model = getattr(patcher.model, "diffusion_model", None)
    generalized = (type(model) is not SingleStreamDiT
                   and single_gpu_flag("krea_comfy_memory")
                   and type(patcher) in (ModelPatcher, UnetPatcher)
                   and bool(stage_roots(model))
                   and not getattr(patcher, "controlnet_linked_list", None)
                   and getattr(patcher, "extra_concat_condition", None) is None
                   and not dynamic_args.ref_latents and not dynamic_args.is_referencing
                   and dynamic_args.context_handler is None
                   and patcher.load_device.type == "cuda"
                   and speculative_prefetch_safe(model, patcher.load_device))
    return (single_gpu_flag("krea_resident_transfers")
            and type(patcher.model) is KModel and (type(model) is SingleStreamDiT or generalized)
            and patcher.offload_device.type == "cpu" and patcher.load_device.type == "cuda"
            and not patcher.patches and not patcher.backup and not patcher.weight_wrapper_patches
            and not patcher.object_patches and not patcher.object_patches_backup
            and not patcher.force_cast_weights and not patcher.weight_inplace_update
            and not getattr(patcher, "extra_model_patchers_during_sampling", None)
            and not getattr(patcher.model.diffusion_model, "_anima_shard_devices", None)
            and set(patcher.model_options) <= {"transformer_options"}
            and set(patcher.model_options.get("transformer_options", {})) <= {"sampling_sigmas"}
            and not patcher.model._forward_hooks and not patcher.model._forward_pre_hooks
            and not any(getattr(torch.nn.modules.module, name, {})
                        for name in ("_global_parameter_registration_hooks",
                                     "_global_buffer_registration_hooks", "_global_module_registration_hooks"))
            and cache_dependencies_safe(patcher.model.diffusion_model))


def native_transfer_request(patcher):
    from backend.single_gpu_fastpaths import single_gpu_flag
    if not single_gpu_flag("krea_resident_transfers"):
        return False
    from backend.krea_txt2img import current_text_sampling
    state = current_text_sampling()
    return state is not None and state.patcher is patcher and state.immutable() and _contract(patcher)


def _generalized():
    from backend.single_gpu_fastpaths import single_gpu_flag
    return single_gpu_flag("krea_comfy_memory")


def _generalized_request(patcher):
    if not _generalized():
        return False
    from backend.nn.krea import SingleStreamDiT
    # Do not bypass Krea's request-specific callback/reference/batch checks.
    return type(getattr(patcher.model, "diffusion_model", None)) is not SingleStreamDiT and _contract(patcher)


def _leaf(module):
    from backend.native_resident_storage import native_linear_leaf
    return native_linear_leaf(module, generalized=_generalized())


def _storage_counts(root):
    from backend.quant_ops import QuantizedTensor
    counts, identities = Counter(), Counter()
    from dataclasses import fields
    for _, weight in (*root.named_parameters(remove_duplicate=False), *root.named_buffers(remove_duplicate=False)):
        identities[id(weight)] += 1
        if type(weight) is QuantizedTensor:
            try:
                parts = (weight._qdata, *(getattr(weight._params, f.name) for f in fields(weight._params)))
            except (AttributeError, TypeError):
                return None
        elif type(weight) in (torch.Tensor, torch.nn.Parameter):
            parts = (weight,)
        else:
            return None
        for part in parts:
            if isinstance(part, torch.Tensor):
                if type(part) not in (torch.Tensor, torch.nn.Parameter):
                    return None
                if part.device.type == "cpu":
                    counts[part.untyped_storage().data_ptr()] += 1
    return counts, identities


class PlacementTransfer:
    def __init__(self, patcher, device, enabled, capacity=0):
        self.patcher, self.device = patcher, device
        self.enabled = enabled
        self.pool = existing_pool(patcher.model)
        self.limit = 0
        self.pending = []
        self.pending_bytes = 0
        self.queued_bytes = 0
        self.counts = None
        self.checked_counts = False
        if enabled:
            self.pool, self.limit = pool_for(patcher.model, capacity, patcher.patches_uuid)

    def drain(self):
        if self.pending:
            from backend.transfer_ownership import synchronize_owned
            synchronize_owned(torch.cuda.current_stream(self.device), self, "Resident placement drain")
            self.pending.clear()
            self.pending_bytes = 0

    def move(self, name, module):
        pool = self.pool
        if not self.enabled or not _leaf(module):
            if pool is not None:
                pool.drop(name)
            module.to(self.device)
            return
        weight = module.weight
        if weight.device == self.device:
            if pool is not None and not pool.matches(name, weight):
                pool.drop(name)
            # Exact native leaf, already at its requested device. Avoid
            # reconstructing its packed wrapper just to repeat a no-op move.
            return
        if pool is not None:
            pool.drop(name)
        from backend.native_resident_storage import resident_storage, DenseStorage
        storage = resident_storage(weight, generalized=_generalized())
        stamp = weight_stamp(weight)
        if storage is None or None in storage.versions or stamp is None:
            module.to(self.device)
            return
        size = sum(t.untyped_storage().nbytes() for t in storage.parts)
        if not self.checked_counts:
            self.counts = _storage_counts(self.patcher.model)
            self.checked_counts = True
        if self.counts is None:
            module.to(self.device)
            return
        counts, identities = self.counts
        if (identities[id(weight)] != 1
                or any(counts[t.untyped_storage().data_ptr()] != 1 for t in storage.parts)):
            module.to(self.device)
            return
        # Submit ordinary copies on the caller's stream. Keep every source
        # alive until a bounded byte/count batch completes, even on error.
        if self.pending and (self.pending_bytes + size > 256 * MIB or len(self.pending) >= 16):
            self.drain()
        self.pending.append(weight)
        self.pending_bytes += size
        with torch.inference_mode(False), torch.no_grad():
            if type(storage) is DenseStorage:
                # Module._apply may rebind a dense Parameter's .data in place.
                # An independent native parameter owner preserves the source
                # storage and its version without cloning a CPU matrix.
                module.weight = torch.nn.Parameter(weight.to(self.device, non_blocking=True),
                                                   requires_grad = False)
            else:
                module.to(self.device, non_blocking=True)
        self.queued_bytes += size
        from backend import memory_management as mm
        if (pool is not None and pool.bytes + size <= self.limit
                and not mm.host_pressure_level() and stamp == weight_stamp(weight)):
            pool.put(name, weight, module.weight, size, self.limit)


def live_shadow_capacity():
    from backend import memory_management as mm
    from backend.memory_pressure import windows_commit_headroom
    try:
        memory = psutil.virtual_memory()
        return shadow_capacity(memory.total, memory.available, windows_commit_headroom(),
                               mm.host_pressure_level(force=True))
    except (OSError, RuntimeError, ValueError):
        # A failed optional host probe must not abort ordinary placement.
        return 0


@contextmanager
def placement_transfer(patcher, device, *, full_load, force_patch_weights):
    from backend import memory_management as mm
    enabled = (not full_load and not force_patch_weights and getattr(device, "type", None) == "cuda"
               and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
               and not torch.cuda.is_current_stream_capturing()
               and (native_transfer_request(patcher) or _generalized_request(patcher)))
    capacity = live_shadow_capacity() if enabled else 0
    transfer = PlacementTransfer(patcher, device, enabled, capacity)
    try:
        yield transfer
    finally:
        transfer.drain()
        if enabled:
            # Revalidate after H2D source owners drain, including errors.
            trim_shadow_pools(live_shadow_capacity())
    if transfer.queued_bytes:
        mm.logger.info("Native placement: queued %.0f MiB H2D; retained CPU originals %.0f / %.0f MiB",
                       transfer.queued_bytes / MIB, transfer.pool.bytes / MIB, transfer.limit / MIB)


def restore_cpu_shadow(patcher, name, module, device):
    pool = existing_pool(patcher.model)
    if pool is None or name not in pool.entries:
        return False
    if device != patcher.offload_device or not _leaf(module):
        pool.drop(name)
        return False
    source = pool.take(name, module.weight)
    if source is None:
        return False
    module.weight = source
    return True


def shadow_restore_allowed(patcher, device, *, force_patch_weights=False):
    pool = existing_pool(patcher.model)
    if pool is None or not pool.entries:
        return False
    # Only restore across an unchanged native placement. Otherwise discard
    # optional owners and let normal device movement preserve current weights.
    allowed = (not force_patch_weights and device == patcher.offload_device and _contract(patcher)
               and pool.revision == patcher.patches_uuid
               and patcher.model.current_weight_patches_uuid == patcher.patches_uuid
               and not torch.cuda.is_current_stream_capturing())
    if not allowed:
        pool.clear()
    else:
        # All source owners must remain valid until native consumers finish.
        # One boundary wait replaces the individual D2H copy waits.
        torch.cuda.current_stream(patcher.load_device).synchronize()
    return allowed


def restore_all_shadows(patcher, device):
    pool = existing_pool(patcher.model)
    if pool is None:
        return
    restored = 0
    if shadow_restore_allowed(patcher, device):
        for name in tuple(pool.entries):
            try:
                module = patcher.model.get_submodule(name)
            except AttributeError:
                pool.drop(name)
                continue
            size = pool.entries[name][-1]
            if restore_cpu_shadow(patcher, name, module, device):
                restored += size
    pool.clear()
    if restored:
        from backend import memory_management as mm
        mm.logger.info("CPU originals restored: %.0f MiB of D2H weight copies avoided", restored / MIB)
