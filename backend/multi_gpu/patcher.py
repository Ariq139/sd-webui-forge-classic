"""Opt-in resident sharding for supported denoisers."""

import torch
import uuid

from backend import memory_management as mm
from backend.args import args
from backend.multi_gpu.planner import Budget, InsufficientDeviceMemory, contiguous_split, contiguous_split_with_offload
from backend.multi_gpu.residency import Residency
from backend.multi_gpu.devices import selected_cuda_devices
from backend.multi_gpu.layout import make_shard_layout, stage_owner
from backend.multi_gpu.nd_planner import plan_contiguous, expand_windows
from backend.multi_gpu.placement_policy import estimate_compute_rates, expand_staging_window, peer_access
from backend.patcher.base import key_param_name_to_key, low_vram_patch_estimate_vram, wipe_lowvram_weight
from backend.patcher.unet import UnetPatcher


class ShardedModelPatcher(UnetPatcher):
    def add_weight_wrapper(self, name, function):
        super().add_weight_wrapper(name, function)
        self.patches_uuid = uuid.uuid4()

    def __init__(self, *args_, **kwargs):
        super().__init__(*args_, **kwargs)
        self.shard_devices = selected_cuda_devices(self.load_device, args.multi_gpu_devices)
        from backend.multi_gpu.precision import compatible_devices
        compatible = compatible_devices(self.shard_devices, self.model.computation_dtype)
        if args.multi_gpu_auto:
            admitted = getattr(self.model.diffusion_model, "_forge_replica_candidate_indices", None)
            self.shard_devices = tuple(d for d in compatible
                                       if admitted is None or d.index in admitted)
            if self.shard_devices and self.shard_devices[0] != self.load_device:
                self.shard_devices = ()
        elif compatible != self.shard_devices:
            raise ValueError("A selected GPU does not support the model's compute precision")
        if len(self.shard_devices) < 2:
            raise ValueError("Select at least two distinct CUDA devices supporting the model precision")
        self.secondary_device = self.shard_devices[1]  # compatibility
        if self.offload_device.type != "cpu":
            raise ValueError("Multi-GPU requires CPU model offloading")
        if not hasattr(self.model, "_multi_gpu_shard"):
            self.model.to(self.offload_device)
            self.current_device = self.offload_device
            self.model._multi_gpu_shard = None
        self._planned_split = None
        self._planned_offloaded = frozenset()
        self._planned_staging = (0,) * len(self.shard_devices)
        self._offload_retry_margin = 0

    def enable_cpu_offload_retry(self):
        """Replan a failed placement with extra GPU headroom."""
        if not self._supports_cpu_offload() or self.model._multi_gpu_shard:
            return False
        self._planned_split = None
        self._planned_offloaded = frozenset()
        self._planned_staging = (0,) * len(self.shard_devices)
        self._offload_retry_margin = 512 * 1024 ** 2
        return True
    def _supports_cpu_offload(self):
        # Only enable staging for architectures whose sharded forward calls
        # each stage as a module. A replacement callback may bypass those calls.
        supported = {
            ("backend.nn.anima", "Anima"),
            ("backend.nn.krea", "SingleStreamDiT"),
            ("backend.nn.flux", "IntegratedFluxTransformer2DModel"),
            ("backend.nn.chroma", "IntegratedChromaTransformer2DModel"),
            ("backend.nn.unet", "IntegratedUNet2DConditionModel"),
            ("backend.nn.moss_image", "MOSSImage"),
            ("backend.nn.qwen", "QwenImageTransformer2DModel"),
            ("backend.nn.qwen21", "QwenImage21Transformer2DModel"),
            ("backend.nn.wan", "WanModel"),
            ("backend.nn.lumina", "NextDiT"),
            ("backend.nn.pixeldit.pid", "PidNet"),
        }
        model_type = type(self.model.diffusion_model)
        options = self.model_options.get("transformer_options", {})
        return ((model_type.__module__, model_type.__name__) in supported
                and not any(options.get(key) for key in ("patches_replace", "patches", "block_modifiers")))
    def _check_offload_aliases(self, stages, split, offloaded):
        # Moving a shared tensor with one stage would also move it for another
        # owner. Refuse such placements instead of silently changing its device.
        seen = {}
        tensors = list(self.model.named_parameters(remove_duplicate=False))
        tensors.extend(self.model.named_buffers(remove_duplicate=False))
        for name, tensor in tensors:
            location = self._device_for_name(name, split, stages)
            for index in offloaded:
                prefix = "diffusion_model." + stages[index][0]
                if name == prefix or name.startswith(prefix + "."):
                    location = self.offload_device
                    break
            previous = seen.setdefault(id(tensor), location)
            if previous != location:
                raise InsufficientDeviceMemory("Shared model tensors cannot be placed across offloaded stages")

    def _remove_offload_hooks(self):
        for handle in getattr(self.model, "_multi_gpu_offload_hooks", ()):
            handle.remove()
        self.model._multi_gpu_offload_hooks = []
        dit = self.model.diffusion_model
        if hasattr(dit, "_forge_stage_specs"):
            del dit._forge_stage_specs

    def _readonly_staging_enabled(self):
        from backend.execution.stages.stage_architectures import ordered_stages
        return (getattr(args, "experimental_performance", False)
                and not getattr(args, "disable_auto_performance", False)
                and not getattr(args, "deterministic", False)
                and not self.patches and not self.backup and not self.object_patches
                and not self.weight_wrapper_patches and not self.force_cast_weights
                and not getattr(self, "extra_model_patchers_during_sampling", None)
                and bool(ordered_stages(self.model.diffusion_model)))

    def _install_offload_hooks(self, stages, split, offloaded):
        self._remove_offload_hooks()
        handles = self.model._multi_gpu_offload_hooks
        from backend.multi_gpu.stage_pipeline import StageSpec, is_temporary_stage
        specs = {}
        readonly = bool(offloaded) and self._readonly_staging_enabled()
        if readonly:
            from backend.execution.stages.stage_architectures import ordered_stages
            readonly = tuple(stages) == ordered_stages(self.model.diffusion_model)
        for index in offloaded:
            block = stages[index][1]
            device = self.shard_devices[stage_owner(split, index)]

            def load_block(module, inputs, target=device):
                if is_temporary_stage(module):
                    return
                try:
                    with torch.cuda.device(target):
                        module.to(target)
                except BaseException:
                    try:
                        module.to(torch.device("cpu"))
                    except Exception:
                        mm.logger.exception("Failed to restore an offloaded block after a load error")
                    raise

            def unload_block(module, inputs, output, target=device):
                if is_temporary_stage(module):
                    return
                with torch.cuda.device(target):
                    module.to(torch.device("cpu"))

            pre = block.register_forward_pre_hook(load_block)
            handles.append(pre)
            post = block.register_forward_hook(unload_block, always_call=True)
            handles.append(post)
            if readonly:
                specs[index] = StageSpec(device, self._planned_staging[stage_owner(split, index)], pre.id, post.id)
        if specs:
            self.model.diffusion_model._forge_stage_specs = specs
            mm.logger.info("Experimental read-only %s staging available for %d CPU-offloaded stages",
                           type(self.model.diffusion_model).__name__, len(specs))

    def _stages(self):
        dit = self.model.diffusion_model
        from backend.execution.stages.stage_architectures import ordered_stages
        stages = ordered_stages(dit)
        if stages:
            return list(stages)
        if hasattr(dit, "double_blocks") and hasattr(dit, "single_blocks"):
            return [(f"double_blocks.{i}", block) for i, block in enumerate(dit.double_blocks)] + [(f"single_blocks.{i}", block) for i, block in enumerate(dit.single_blocks)]
        if hasattr(dit, "input_blocks") and hasattr(dit, "output_blocks"):
            return [(f"input_blocks.{i}", block) for i, block in enumerate(dit.input_blocks)] + [("middle_block", dit.middle_block)] + [(f"output_blocks.{i}", block) for i, block in enumerate(dit.output_blocks)]
        for name in ("transformer_blocks", "layers", "pixel_blocks"):
            if hasattr(dit, name):
                return [(f"{name}.{i}", block) for i, block in enumerate(getattr(dit, name))]
        return [(f"blocks.{i}", block) for i, block in enumerate(dit.blocks)]

    def _device_for_name(self, name, split, stages):
        prefix = "diffusion_model."
        if name.startswith(prefix):
            relative = name[len(prefix):]
            for index, (path, _) in enumerate(stages):
                if relative == path or relative.startswith(path + "."):
                    return self.shard_devices[stage_owner(split, index)]
        return self.load_device

    def resident_devices(self):
        return set(self.shard_devices) if self.model._multi_gpu_shard else {self.load_device}

    def _runtime_scratch(self):
        wrapper_reserve = max((low_vram_patch_estimate_vram(self.model, key) for key in self.weight_wrapper_patches), default=0)
        cast_reserve = max(
            (param.numel() * self.model.computation_dtype.itemsize * 2
             for module in self.model.modules()
             if self.force_cast_weights or getattr(module, "parameters_manual_cast", False) or getattr(module, "_full_precision_mm", False)
             for param in module.parameters(recurse=False)),
            default = 0,
        )
        return max(wrapper_reserve, cast_reserve)

    def prepare_sharded_load(self, keep_loaded, force_patch_weights=False, reserve=0):
        if self.object_patches:
            raise RuntimeError("Multi-GPU does not support object patches")
        if self.model._multi_gpu_shard:
            reason = None
            if force_patch_weights:
                reason = "forced weight patching"
            elif self.model.current_weight_patches_uuid != self.patches_uuid:
                reason = "weight patch revision changed"
            elif getattr(self.model, "_multi_gpu_force_cast_weights", None) != self.force_cast_weights:
                reason = "weight casting changed"
            elif getattr(self.model, "_multi_gpu_offload_hooks", ()) and not self._supports_cpu_offload():
                reason = "CPU offloading is incompatible with the current transformer patches"
            residency = getattr(self.model, "_multi_gpu_residency", None)
            if reason is None:
                try:
                    if residency is None:
                        raise ValueError("Missing multi-GPU residency record")
                    residency.validate(self.model)
                except ValueError as error:
                    reason = f"invalid residency: {error}"
            if reason is None:
                scratch = self._runtime_scratch()
                staging = getattr(self.model, "_multi_gpu_offload_staging", (0,) * len(self.shard_devices))
                for device, stage_bytes in zip(self.shard_devices, staging):
                    free = mm.get_free_memory(device)
                    required = reserve + scratch + stage_bytes + self._offload_retry_margin
                    if free < required:
                        # Reclaim other models before discarding a valid
                        # sharded placement. The active model stays protected.
                        mm.free_memory(required, device, keep_loaded=keep_loaded)
                        free = mm.get_free_memory(device)
                    if free < required:
                        reason = f"insufficient headroom on {device}: {free} bytes free, {required} required"
                        break
            if reason is not None:
                mm.logger.debug("Rebuilding sharded model: %s", reason)
                self.detach()
            else:
                mm.logger.debug("Reusing sharded model with verified residency on %s", self.shard_devices)
        if not self.model._multi_gpu_shard:
            # Only reclaim idle models when a selected GPU lacks the minimum
            # inference/patch headroom. If the weights still cannot be placed,
            # the memory manager performs its ordinary all-device placement retry.
            patch_reserve = max((low_vram_patch_estimate_vram(self.model, key)
                                 for key in self.patches), default=0)
            required = reserve + max(self._runtime_scratch(), patch_reserve) + self._offload_retry_margin
            for device in self.shard_devices:
                if mm.get_free_memory(device) < required:
                    mm.free_memory(required, device, keep_loaded=keep_loaded)

    def device_memory_requirements(self, reserve, allow_offload=False):
        runtime_reserve = self._runtime_scratch()
        if self.model._multi_gpu_shard:
            staging = getattr(self.model, "_multi_gpu_offload_staging", (0,) * len(self.shard_devices))
            return {device: runtime_reserve + staged + self._offload_retry_margin
                    for device, staged in zip(self.shard_devices, staging)}
        dit = self.model.diffusion_model
        sizes = [mm.module_size(block) for _, block in self._stages()]
        fixed = mm.module_size(self.model) - sum(sizes)
        patch_reserve = max((low_vram_patch_estimate_vram(self.model, key) for key in self.patches), default=0)
        scratch = max(runtime_reserve, patch_reserve)
        budgets = tuple(Budget(mm.get_free_memory(device), int(reserve) + scratch + self._offload_retry_margin)
                        for device in self.shard_devices)
        compute_rates = None
        if getattr(args, "experimental_performance", False) and not getattr(args, "disable_auto_performance", False):
            compute_rates = estimate_compute_rates(torch.cuda, *self.shard_devices)
        if not getattr(self, "_peer_access_reported", False):
            for first, second in zip(self.shard_devices, self.shard_devices[1:]):
                access = peer_access(torch.cuda, first, second)
                mm.logger.info("Multi-GPU peer access %s -> %s / reverse: %s", first, second, access)
            self._peer_access_reported = True
        try:
            if self._offload_retry_margin:
                raise InsufficientDeviceMemory("Retrying with CPU-offloaded stages")
            if len(budgets) == 2:
                split = (contiguous_split(sizes, *budgets, first_fixed=fixed, policy=args.multi_gpu_split, compute_rates=compute_rates),)
                offloaded, staging = frozenset(), (0, 0)
            else:
                split, offloaded, staging = plan_contiguous(sizes, budgets, first_fixed=fixed, policy=args.multi_gpu_split, compute_rates=compute_rates)
        except InsufficientDeviceMemory:
            if not (allow_offload or self._offload_retry_margin) or not self._supports_cpu_offload():
                raise
            if len(budgets) == 2:
                boundary, offloaded, staging = contiguous_split_with_offload(sizes, *budgets, first_fixed=fixed, policy=args.multi_gpu_split, compute_rates=compute_rates)
                split = (boundary,)
            else:
                split, offloaded, staging = plan_contiguous(sizes, budgets, first_fixed=fixed, policy=args.multi_gpu_split, compute_rates=compute_rates, allow_offload=True)
            if self._offload_retry_margin and not offloaded:
                raise InsufficientDeviceMemory("CPU offloading could not increase the available GPU headroom")
            if offloaded:
                self._check_offload_aliases(self._stages(), split, offloaded)
                if self._readonly_staging_enabled():
                    available = tuple(b.available - (fixed if i == 0 else 0) for i, b in enumerate(budgets))
                    expanded = (expand_staging_window(sizes, split[0], offloaded, available, staging)
                                if len(budgets) == 2 else expand_windows(sizes, split, offloaded, available, staging))
                    if expanded != staging:
                        mm.logger.info("Experimental staging window %s -> %s bytes (no additional CPU offload)", staging, expanded)
                    staging = expanded
            # Merged patches can leave an original CPU backup alongside the
            # offloaded patched weights. Reserve space for that second copy.
            if offloaded and self.patches:
                host_required = sum(sizes[index] for index in offloaded) + 512 * 1024 ** 2
                if mm.get_free_memory(torch.device("cpu")) < host_required:
                    raise InsufficientDeviceMemory("Not enough system memory for offloaded patched blocks")
        if len(self.shard_devices) > 2:
            self._check_offload_aliases(self._stages(), split, offloaded)
        self._planned_split = split
        self._planned_offloaded = offloaded
        self._planned_staging = staging
        return {device: (fixed if gpu == 0 else 0)
                + sum(size for i, size in enumerate(sizes) if i not in offloaded and stage_owner(split, i) == gpu)
                + scratch + staging[gpu] + self._offload_retry_margin
                for gpu, device in enumerate(self.shard_devices)}

    def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        active = self.model._multi_gpu_shard
        if self.object_patches:
            raise RuntimeError("Multi-GPU does not support object patches")
        if active and self.model.current_weight_patches_uuid == self.patches_uuid and getattr(self.model, "_multi_gpu_force_cast_weights", None) == self.force_cast_weights and not force_patch_weights:
            return 0
        if active:
            self.detach()
        if self._planned_split is None:
            self.device_memory_requirements(mm.minimum_inference_memory())
        split = self._planned_split
        dit = self.model.diffusion_model
        stages = self._stages()
        offloaded = self._planned_offloaded

        def is_offloaded(name):
            prefix = "diffusion_model."
            if not name.startswith(prefix):
                return False
            relative = name[len(prefix):]
            return any(relative == stages[i][0] or relative.startswith(stages[i][0] + ".") for i in offloaded)

        try:
            self.patch_model(load_weights=False)
            installed_wrappers = set()
            load_list = self._load_list()
            # The base loader lists leaf modules. Some denoisers also keep
            # parameters directly on a parent (for example positional embeddings).
            parents = []
            for name, module in self.model.named_modules():
                if any(module.children()):
                    params = dict(module.named_parameters(recurse=False))
                    parents.append((name, module))
                    if params:
                        load_list.append((0, 0, name, module, params))
            for _, _, name, module, params in load_list:
                device = self._device_for_name(name, split, stages)
                if hasattr(module, "parameters_manual_cast"):
                    wipe_lowvram_weight(module)
                    if self.force_cast_weights:
                        module.prev_parameters_manual_cast = module.parameters_manual_cast
                        module.parameters_manual_cast = True
                module.forge_force_cast_weights = self.force_cast_weights
                for param in params:
                    key = key_param_name_to_key(name, param)
                    self.unpin_weight(key)
                    with torch.cuda.device(device):
                        self.patch_weight_to_device(key, device_to=device)
                    if key in self.weight_wrapper_patches:
                        function_name = f"{param}_function"
                        if not hasattr(module, function_name) or not hasattr(module, "parameters_manual_cast"):
                            raise RuntimeError(f"Online weight wrapper is unsupported for {key}")
                        if not hasattr(module, "prev_parameters_manual_cast"):
                            module.prev_parameters_manual_cast = module.parameters_manual_cast
                        module.parameters_manual_cast = True
                        setattr(module, function_name, list(self.weight_wrapper_patches[key]))
                        installed_wrappers.add(key)
                module.forge_patched_weights = True
                if is_offloaded(name):
                    module._apply(lambda tensor: tensor.to(self.offload_device), recurse=False)
            for name, module in parents:
                device = self.offload_device if is_offloaded(name) else self._device_for_name(name, split, stages)
                module._apply(lambda tensor: tensor.to(device), recurse=False)
            missing = self.weight_wrapper_patches.keys() - installed_wrappers
            if missing:
                raise RuntimeError(f"Online weight wrappers have no supported target: {sorted(missing)}")
            for name, child in self.model.named_children():
                if name != "diffusion_model":
                    child.to(self.load_device)
            stage_roots = {name.split(".", 1)[0] for name, _ in stages}
            for name, child in dit.named_children():
                if name not in stage_roots:
                    child.to(self.load_device)
            for index, (_, block) in enumerate(stages):
                block.to(self.offload_device if index in offloaded else (self.shard_devices[stage_owner(split, index)]))
            for device in self.shard_devices:
                torch.cuda.synchronize(device)
            expected = {}
            for name, _ in list(self.model.named_parameters(remove_duplicate=False)) + list(self.model.named_buffers(remove_duplicate=False)):
                expected[name] = self.offload_device if is_offloaded(name) else self._device_for_name(name, split, stages)
            residency = Residency(expected)
            residency.validate(self.model)
            self._install_offload_hooks(stages, split, offloaded)
            dit._multi_gpu_shard_devices = make_shard_layout(self.shard_devices, split)
            self.model._multi_gpu_shard = make_shard_layout(self.shard_devices, split)
            self.model._multi_gpu_residency = residency
            self.model._multi_gpu_offload_staging = self._planned_staging
            self.model._multi_gpu_force_cast_weights = self.force_cast_weights
            offload_size = sum(mm.module_size(stages[index][1]) for index in offloaded)
            self.model.model_loaded_weight_memory = max(0, self.model_size() - offload_size)
            self.model.model_lowvram = bool(offloaded)
            self.model.current_weight_patches_uuid = self.patches_uuid
            self.current_device = self.load_device
            for device, start, end in zip(self.shard_devices, (0, *split), (*split, len(stages))):
                mm.logger.info("%s multi-GPU: stages %d-%d on %s", type(dit).__name__, start, end - 1, device)
            if offloaded:
                mm.logger.info("CPU offloading enabled for %d multi-GPU stages (%.2f GiB)", len(offloaded), offload_size / 1024 ** 3)
            return self.model.model_loaded_weight_memory
        except BaseException:
            self._remove_offload_hooks()
            try:
                self.unpatch_model(self.offload_device)
            except Exception:
                # Some tensors may still live on a participating device. Keep a
                # conservative residency record so the manager can retry.
                mm.logger.exception("Failed to roll back a partial multi-GPU load")
                self.model._multi_gpu_shard = make_shard_layout(self.shard_devices, split)
                self.model.model_loaded_weight_memory = self.model_size()
            self.model._multi_gpu_residency = None
            self.model._multi_gpu_force_cast_weights = None
            if hasattr(dit, "_multi_gpu_shard_devices"):
                del dit._multi_gpu_shard_devices
            raise

    def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
        loaded = self.loaded_size()
        self.detach()
        return loaded

    def unpatch_model(self, device_to=None, unpatch_weights=True):
        if unpatch_weights and device_to is not None:
            self._remove_offload_hooks()
            for module in self.model.modules():
                wipe_lowvram_weight(module)
            if hasattr(self.model.diffusion_model, "_multi_gpu_shard_devices"):
                del self.model.diffusion_model._multi_gpu_shard_devices
            self.model._multi_gpu_shard = None
            self.model._multi_gpu_residency = None
            self.model._multi_gpu_force_cast_weights = None
            self.model._multi_gpu_offload_staging = (0,) * len(self.shard_devices)
        return super().unpatch_model(device_to, unpatch_weights)

    def detach(self, unpatch_all=True):
        if not unpatch_all:
            return super().detach(unpatch_all=False)
        previous_shard = self.model._multi_gpu_shard
        dit = self.model.diffusion_model
        if hasattr(dit, "_multi_gpu_shard_devices"):
            del dit._multi_gpu_shard_devices
        self.model._multi_gpu_shard = None
        self._planned_split = None
        self._planned_offloaded = frozenset()
        self._planned_staging = (0,) * len(self.shard_devices)
        self._offload_retry_margin = 0
        try:
            self.model_patches_to(self.offload_device)
        except BaseException:
            try:
                # A broken extension must not prevent model weights from
                # being moved off the GPUs during recovery.
                self.unpatch_model(self.offload_device)
            except Exception:
                mm.logger.exception("Failed to unload multi-GPU weights after callback cleanup failed")
            if previous_shard:
                self.model._multi_gpu_shard = previous_shard
                self.model._multi_gpu_residency = None
            raise
        try:
            self.unpatch_model(self.offload_device)
            return self.model
        except BaseException:
            if previous_shard:
                self.model._multi_gpu_shard = previous_shard
                self.model._multi_gpu_residency = None
            raise
