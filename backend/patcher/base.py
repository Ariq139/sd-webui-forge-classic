# https://github.com/Comfy-Org/ComfyUI/blob/v0.33.1/comfy/model_patcher.py

"""
This file is part of ComfyUI.
Copyright (C) 2024 Comfy

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import collections
import inspect
import logging
import uuid
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from backend.operations import ForgeWeights

import torch

from backend import memory_management, utils
from backend.float import stochastic_rounding
from backend.logging import setup_logger
from backend.performance.preparation_timing import phase, timed
from backend.memory.placement.placement_scope import applied_scope, excluded, move_active_subtrees, placement_size
from backend.patcher.lora import merge_lora_to_weight, string_to_seed
from backend.quant_ops import QuantizedTensor
from backend.memory.transfer.transfer_ownership import ensure_transfer_healthy

logger = logging.getLogger("model_patcher")
setup_logger(logger)


def set_model_options_patch_replace(model_options, patch, name, block_name, number, transformer_index=None):
    to = model_options["transformer_options"].copy()

    if "patches_replace" not in to:
        to["patches_replace"] = {}
    else:
        to["patches_replace"] = to["patches_replace"].copy()

    if name not in to["patches_replace"]:
        to["patches_replace"][name] = {}
    else:
        to["patches_replace"][name] = to["patches_replace"][name].copy()

    if transformer_index is not None:
        block = (block_name, number, transformer_index)
    else:
        block = (block_name, number)

    to["patches_replace"][name][block] = patch
    model_options["transformer_options"] = to
    return model_options


def set_model_options_post_cfg_function(model_options, post_cfg_function, disable_cfg1_optimization=False):
    model_options["sampler_post_cfg_function"] = model_options.get("sampler_post_cfg_function", []) + [post_cfg_function]
    if disable_cfg1_optimization:
        model_options["disable_cfg1_optimization"] = True
    return model_options


def set_model_options_pre_cfg_function(model_options, pre_cfg_function, disable_cfg1_optimization=False):
    model_options["sampler_pre_cfg_function"] = model_options.get("sampler_pre_cfg_function", []) + [pre_cfg_function]
    if disable_cfg1_optimization:
        model_options["disable_cfg1_optimization"] = True
    return model_options


def wipe_lowvram_weight(m: "ForgeWeights"):
    if hasattr(m, "prev_parameters_manual_cast"):
        m.parameters_manual_cast = m.prev_parameters_manual_cast
        del m.prev_parameters_manual_cast

    if hasattr(m, "weight_function"):
        m.weight_function = []

    if hasattr(m, "bias_function"):
        m.bias_function = []


WeightBackup = collections.namedtuple("WeightBackup", ["weight", "inplace_update"])


class LowVramPatch:
    def __init__(self, key, patches):
        self.key = key
        self.patches = patches

    def __call__(self, weight):
        return merge_lora_to_weight(self.patches[self.key], weight, self.key, computation_dtype=weight.dtype)


class OnlineLoRAPatch:
    def __init__(self, name: str, key: str, patch: list):
        self.name = name
        self.key = key
        self.patch = [patch]

    def __call__(self, weight):
        return merge_lora_to_weight(self.patch, weight, self.key, computation_dtype=weight.dtype)


LOWVRAM_PATCH_ESTIMATE_MATH_FACTOR = 2


def low_vram_patch_estimate_vram(model, key):
    weight, _, _ = get_key_weight(model, key)
    if weight is None:
        return 0
    model_dtype = getattr(model, "manual_cast_dtype", torch.float32)
    if model_dtype is None:
        model_dtype = weight.dtype

    return weight.numel() * model_dtype.itemsize * LOWVRAM_PATCH_ESTIMATE_MATH_FACTOR


def get_key_weight(model: torch.nn.Linear, key: str) -> tuple[torch.nn.Parameter, Callable, Callable]:
    set_func = None
    convert_func = None
    op_keys = key.rsplit(".", 1)
    if len(op_keys) < 2:
        weight = utils.get_attr(model, key)
    else:
        op = utils.get_attr(model, op_keys[0])
        try:
            set_func = getattr(op, "set_{}".format(op_keys[1]))
        except AttributeError:
            pass

        try:
            convert_func = getattr(op, "convert_{}".format(op_keys[1]))
        except AttributeError:
            pass

        weight = getattr(op, op_keys[1])
        if convert_func is not None:
            weight = utils.get_attr(model, key)

    return weight, set_func, convert_func


def key_param_name_to_key(key: str, param: str) -> str:
    if len(key) == 0:
        return param
    return "{}.{}".format(key, param)


# region ModelPatcher


class ModelPatcher:
    def __init__(self, model: torch.nn.Module, load_device: torch.device, offload_device: torch.device, size: int = 0, *, current_device: torch.device = None, weight_inplace_update: bool = False):
        self.size = size
        self.model = model
        self.current_device = current_device or offload_device

        self.patches = {}
        self.backup = {}

        self.object_patches = {}
        self.object_patches_backup = {}

        self.weight_wrapper_patches = {}

        self.model_options = {"transformer_options": {}}
        self.load_device = load_device
        self.offload_device = offload_device
        self.weight_inplace_update = weight_inplace_update
        self.force_cast_weights = False
        self.patches_uuid = uuid.uuid4()
        self.parent = None
        self.pinned = set()
        self.pinned_quantized_sources = {}
        from backend.memory.transfer.projection_pinning import ProjectionPins
        self.projection_pins = ProjectionPins()

        if not hasattr(self.model, "model_loaded_weight_memory"):
            self.model.model_loaded_weight_memory = 0
        if not hasattr(self.model, "lowvram_patch_counter"):
            self.model.lowvram_patch_counter = 0
        if not hasattr(self.model, "model_lowvram"):
            self.model.model_lowvram = False
        if not hasattr(self.model, "current_weight_patches_uuid"):
            self.model.current_weight_patches_uuid = None
        if not hasattr(self.model, "model_offload_buffer_memory"):
            self.model.model_offload_buffer_memory = 0

    def has_online_lora(self) -> bool:
        return len(self.weight_wrapper_patches) > 0

    def model_size(self) -> int:
        if self.size == 0:
            self.size = memory_management.module_size(self.model)
        return self.size

    def loaded_size(self):
        return self.model.model_loaded_weight_memory

    def lowvram_patch_counter(self):
        return self.model.lowvram_patch_counter

    def clone(self):
        n = self.__class__(self.model, self.load_device, self.offload_device, self.model_size(), current_device=self.current_device, weight_inplace_update=self.weight_inplace_update)

        n.patches = {}
        for k in self.patches:
            n.patches[k] = self.patches[k][:]
        n.patches_uuid = self.patches_uuid

        n.object_patches = self.object_patches.copy()
        n.weight_wrapper_patches = self.weight_wrapper_patches.copy()
        n.model_options = utils.deepcopy_(self.model_options)
        n.parent = self

        n.force_cast_weights = self.force_cast_weights

        n.backup = self.backup
        n.object_patches_backup = self.object_patches_backup
        n.pinned = self.pinned
        n.pinned_quantized_sources = self.pinned_quantized_sources
        n.projection_pins = self.projection_pins

        return n

    def is_clone(self, other: "ModelPatcher") -> bool:
        return self.model is getattr(other, "model", None)

    def memory_required(self, input_shape):
        return self.model.memory_required(input_shape=input_shape)

    def disable_model_cfg1_optimization(self):
        self.model_options["disable_cfg1_optimization"] = True

    def set_model_sampler_cfg_function(self, sampler_cfg_function, disable_cfg1_optimization=False):
        if len(inspect.signature(sampler_cfg_function).parameters) == 3:
            self.model_options["sampler_cfg_function"] = lambda args: sampler_cfg_function(args["cond"], args["uncond"], args["cond_scale"])
        else:
            self.model_options["sampler_cfg_function"] = sampler_cfg_function
        if disable_cfg1_optimization:
            self.disable_model_cfg1_optimization()

    def set_model_sampler_post_cfg_function(self, post_cfg_function, disable_cfg1_optimization=False):
        self.model_options = set_model_options_post_cfg_function(self.model_options, post_cfg_function, disable_cfg1_optimization)

    def set_model_sampler_pre_cfg_function(self, pre_cfg_function, disable_cfg1_optimization=False):
        self.model_options = set_model_options_pre_cfg_function(self.model_options, pre_cfg_function, disable_cfg1_optimization)

    def set_model_sampler_calc_cond_batch_function(self, sampler_calc_cond_batch_function):
        self.model_options["sampler_calc_cond_batch_function"] = sampler_calc_cond_batch_function

    def set_model_unet_function_wrapper(self, unet_wrapper_function):
        self.model_options["model_function_wrapper"] = unet_wrapper_function

    def set_model_denoise_mask_function(self, denoise_mask_function):
        self.model_options["denoise_mask_function"] = denoise_mask_function

    def set_model_patch(self, patch, name):
        to = self.model_options["transformer_options"]
        if "patches" not in to:
            to["patches"] = {}
        to["patches"][name] = to["patches"].get(name, []) + [patch]

    def set_model_patch_replace(self, patch, name, block_name, number, transformer_index=None):
        self.model_options = set_model_options_patch_replace(self.model_options, patch, name, block_name, number, transformer_index=transformer_index)

    def set_model_attn1_patch(self, patch):
        self.set_model_patch(patch, "attn1_patch")

    def set_model_attn2_patch(self, patch):
        self.set_model_patch(patch, "attn2_patch")

    def set_model_attn1_replace(self, patch, block_name, number, transformer_index=None):
        self.set_model_patch_replace(patch, "attn1", block_name, number, transformer_index)

    def set_model_attn2_replace(self, patch, block_name, number, transformer_index=None):
        self.set_model_patch_replace(patch, "attn2", block_name, number, transformer_index)

    def set_model_attn1_output_patch(self, patch):
        self.set_model_patch(patch, "attn1_output_patch")

    def set_model_attn2_output_patch(self, patch):
        self.set_model_patch(patch, "attn2_output_patch")

    def set_model_input_block_patch(self, patch):
        self.set_model_patch(patch, "input_block_patch")

    def set_model_input_block_patch_after_skip(self, patch):
        self.set_model_patch(patch, "input_block_patch_after_skip")

    def set_model_output_block_patch(self, patch):
        self.set_model_patch(patch, "output_block_patch")

    def set_model_emb_patch(self, patch):
        self.set_model_patch(patch, "emb_patch")

    def set_model_forward_timestep_embed_patch(self, patch):
        self.set_model_patch(patch, "forward_timestep_embed_patch")

    def set_model_double_block_patch(self, patch):
        self.set_model_patch(patch, "double_block")

    def set_model_post_input_patch(self, patch):
        self.set_model_patch(patch, "post_input")

    def set_model_noise_refiner_patch(self, patch):
        self.set_model_patch(patch, "noise_refiner")

    def set_model_middle_block_after_patch(self, patch):
        self.set_model_patch(patch, "middle_block_after_patch")

    def add_object_patch(self, name, obj):
        self.object_patches[name] = obj

    def add_weight_wrapper(self, name, function):
        self.weight_wrapper_patches[name] = self.weight_wrapper_patches.get(name, []) + [function]

    def get_model_object(self, name: str) -> torch.nn.Module:
        """Retrieves a nested attribute from an object using dot notation (e.g. `model.layer.weight`)"""
        if name in self.object_patches:
            return self.object_patches[name]
        else:
            if name in self.object_patches_backup:
                return self.object_patches_backup[name]
            else:
                return utils.get_attr(self.model, name)

    def model_patches_to(self, device):
        moved = {}

        def move(value):
            if not hasattr(value, "to"):
                return value
            identity = id(value)
            if identity not in moved:
                result = value.to(device)
                moved[identity] = value if result is None else result
                moved[id(moved[identity])] = moved[identity]
            return moved[identity]

        to = self.model_options["transformer_options"]
        if "patches" in to:
            patches = to["patches"]
            for name in patches:
                patch_list = patches[name]
                for i in range(len(patch_list)):
                    patch_list[i] = move(patch_list[i])
        if "patches_replace" in to:
            patches = to["patches_replace"]
            for name in patches:
                patch_list = patches[name]
                for k in patch_list:
                    patch_list[k] = move(patch_list[k])
        if "model_function_wrapper" in self.model_options:
            self.model_options["model_function_wrapper"] = move(self.model_options["model_function_wrapper"])
        # These hooks historically did not receive dtype conversions. They
        # still need device moves so unloading releases their GPU state.
        def move_modifier(value):
            return moved.get(id(value), value) if isinstance(device, torch.dtype) else move(value)

        for name in ("block_modifiers", "block_inner_modifiers"):
            if name in to:
                modifiers = to[name]
                if isinstance(modifiers, tuple):
                    to[name] = tuple(move_modifier(modifier) for modifier in modifiers)
                else:
                    for i, modifier in enumerate(modifiers):
                        modifiers[i] = move_modifier(modifier)
        if "group_norm_wrapper" in to:
            to["group_norm_wrapper"] = move_modifier(to["group_norm_wrapper"])

    def model_patches_models(self):
        to = self.model_options["transformer_options"]
        models = []
        if "patches" in to:
            patches = to["patches"]
            for name in patches:
                patch_list = patches[name]
                for i in range(len(patch_list)):
                    if hasattr(patch_list[i], "models"):
                        models += patch_list[i].models()
        if "patches_replace" in to:
            patches = to["patches_replace"]
            for name in patches:
                patch_list = patches[name]
                for k in patch_list:
                    if hasattr(patch_list[k], "models"):
                        models += patch_list[k].models()
        if "model_function_wrapper" in self.model_options:
            wrap_func = self.model_options["model_function_wrapper"]
            if hasattr(wrap_func, "models"):
                models += wrap_func.models()

        return models

    def model_patches_call_function(self, function_name="cleanup", arguments={}):
        to = self.model_options["transformer_options"]
        if "patches" in to:
            patches = to["patches"]
            for name in patches:
                patch_list = patches[name]
                for i in range(len(patch_list)):
                    if hasattr(patch_list[i], function_name):
                        getattr(patch_list[i], function_name)(**arguments)
        if "patches_replace" in to:
            patches = to["patches_replace"]
            for name in patches:
                patch_list = patches[name]
                for k in patch_list:
                    if hasattr(patch_list[k], function_name):
                        getattr(patch_list[k], function_name)(**arguments)
        if "model_function_wrapper" in self.model_options:
            wrap_func = self.model_options["model_function_wrapper"]
            if hasattr(wrap_func, function_name):
                getattr(wrap_func, function_name)(**arguments)

    def model_dtype(self):
        if hasattr(self.model, "get_dtype"):
            return self.model.get_dtype()

    def add_patches(self, patches: list[dict], strength_patch: float = 1.0, strength_model: float = 1.0, *, filename: str = None, online_mode: bool = None):
        p = set()
        model_sd = self.model.state_dict()
        for k in patches:
            offset = None
            function = None
            if isinstance(k, str):
                key = k
            else:
                offset = k[1]
                key = k[0]
                if len(k) > 2:
                    function = k[2]

            if key in model_sd:
                p.add(k)

                if online_mode:
                    self.add_weight_wrapper(key, OnlineLoRAPatch(filename, k, [strength_patch, patches[k], strength_model, offset, function]))
                else:
                    current_patches = self.patches.pop(key, [])
                    current_patches.append((strength_patch, patches[k], strength_model, offset, function))
                    self.patches[key] = current_patches

        self.patches_uuid = uuid.uuid4()
        return list(p)

    def get_key_patches(self, filter_prefix=None):
        model_sd = self.model_state_dict()
        p = {}
        for k in model_sd:
            if filter_prefix is not None:
                if not k.startswith(filter_prefix):
                    continue
            bk = self.backup.get(k, None)
            weight, _, convert_func = get_key_weight(self.model, k)
            if bk is not None:
                weight = bk.weight
            if convert_func is None:
                convert_func = lambda a, **kwargs: a

            if k in self.patches:
                p[k] = [(weight, convert_func)] + self.patches[k]
            else:
                p[k] = [(weight, convert_func)]
        return p

    def patch_weight_to_device(self, key, device_to=None, inplace_update=False, return_weight=False, force_cast=False):
        weight, set_func, convert_func = get_key_weight(self.model, key)
        if key not in self.patches and not force_cast:
            return weight

        from modules.generation.batch.batch_resources import evict_bulk_graph
        if not return_weight:
            evict_bulk_graph(self.model)
        inplace_update = self.weight_inplace_update or inplace_update

        if key not in self.backup and not return_weight:
            backup = weight.to(device=self.offload_device, copy=inplace_update)
            if set_func is None and convert_func is None:
                from backend.adapters.merging.tiled_weight_merge import maybe_back_backup
                backup = maybe_back_backup(weight, backup, independent=inplace_update or weight.device != backup.device)
            self.backup[key] = WeightBackup(backup, inplace_update)
            del backup

        temp_dtype = memory_management.lora_compute_dtype(device_to) if key in self.patches else None
        if key in self.patches and set_func is None and convert_func is None:
            from backend.adapters.merging.tiled_weight_merge import try_tiled_merge
            tiled = try_tiled_merge(weight, self.patches[key], device_to, temp_dtype)
            if tiled is not None:
                if return_weight:
                    return tiled
                if inplace_update:
                    utils.copy_to_param(self.model, key, tiled)
                else:
                    utils.set_attr(self.model, key, tiled)
                return None
        if (key in self.patches and set_func is not None and convert_func is not None
                and not inplace_update and key.endswith(".weight")):
            from backend.quantization.packing.packed_weight_merge import try_packed_merge
            merged = try_packed_merge(weight, self.patches[key], device_to, temp_dtype,
                                      set_func, convert_func)
            if merged is not None:
                # Preserve the original whole-matrix seeded requantization,
                # dtype and publication contract. No per-tile RNG reset.
                return set_func(merged, inplace_update=False, seed=string_to_seed(key),
                                return_weight = return_weight)
        if device_to is not None:
            temp_weight = memory_management.cast_to_device(weight, device_to, temp_dtype, copy=True)
        else:
            temp_weight = weight.to(temp_dtype, copy=True)
        if convert_func is not None:
            temp_weight = convert_func(temp_weight, inplace=True)

        out_weight = merge_lora_to_weight(self.patches[key], temp_weight, key) if key in self.patches else temp_weight
        if set_func is None:
            if key in self.patches:
                out_weight = stochastic_rounding(out_weight, weight.dtype, seed=string_to_seed(key))
            if return_weight:
                return out_weight
            elif inplace_update:
                utils.copy_to_param(self.model, key, out_weight)
            else:
                utils.set_attr(self.model, key, out_weight)
        else:
            return set_func(out_weight, inplace_update=inplace_update, seed=string_to_seed(key), return_weight=return_weight)

    def pin_weight_to_device(self, key):
        if key in self.pinned:
            return
        weight, _, _ = get_key_weight(self.model, key)
        from backend.single_gpu_fastpaths import single_gpu_flag
        if single_gpu_flag("pin_quantized_weights"):
            from backend.quantization.layouts.quantized_storage import packed_storage
            storage = packed_storage(weight)
            if storage is not None:
                # Retain only registrations we actually own, including partial success.
                for source_part in storage.parts:
                    # Registration owns the exact allocation even if the wrapper
                    # later rebinds a scale or packed data tensor.
                    part = source_part.detach()
                    if memory_management.pin_raw_memory(part):
                        self.pinned.add(key)
                        self.pinned_quantized_sources.setdefault(key, []).append(part)
                return
        raw = memory_management.packed_gguf_pin_storage(weight)
        if memory_management.pin_memory(weight):
            self.pinned.add(key)
            # Retain the actual allocation for ordinary weights as well.
            # A parameter rebind must not lose the registration owner.
            self.pinned_quantized_sources[key] = [raw if raw is not None else weight.detach()]

    def pin_projection_group(self, keys, raw):
        # A whole-allocation registration is shared by every projection member.
        return self.projection_pins.register(keys, raw.detach(), self.pinned, memory_management.pin_raw_memory)

    def unpin_weight(self, key):
        ensure_transfer_healthy()
        from backend.memory.transfer.pin_ranges import HostUnregisterError
        if key in self.pinned:
            if self.projection_pins.release(key, self.pinned, memory_management.unpin_memory):
                return
            raw = self.pinned_quantized_sources.get(key)
            if raw is not None:
                # Retain the original registration owner even if the module's
                # weight was replaced or repacked. Do not free it on failure.
                while raw:
                    if not memory_management.unpin_memory(raw[-1]):
                        raise HostUnregisterError(f"Unable to unregister packed weight storage: {key}")
                    raw.pop()
                del self.pinned_quantized_sources[key]
            else:
                weight, _, _ = get_key_weight(self.model, key)
                if not memory_management.unpin_memory(weight):
                    raise HostUnregisterError(f"Unable to unregister weight storage: {key}")
            self.pinned.remove(key)

    def unpin_all_weights(self, *, best_effort=False):
        if getattr(self, "pinned", None):
            memory_management.drain_pin_transfers(getattr(self, "load_device", None))
        if best_effort:
            from backend.memory.transfer.pin_ranges import reclaim_registered_keys
            return reclaim_registered_keys(self.pinned, self.unpin_weight, self.projection_pins.groups)
        for key in list(self.pinned):
            self.unpin_weight(key)

    @timed("placement/build module list")
    def _load_list(self):
        from backend.memory.placement.cold_placement import placement_parameters
        loading = []
        scope = applied_scope(self.model)
        for n, m in self.model.named_modules():
            if excluded(scope, n):
                continue
            params, default = placement_parameters(m)
            if not default and (hasattr(m, "parameters_manual_cast") or len(params) > 0):
                module_mem = memory_management.module_size(m)
                module_offload_mem = module_mem
                if hasattr(m, "parameters_manual_cast"):

                    def check_module_offload_mem(key):
                        if key in self.patches:
                            return low_vram_patch_estimate_vram(self.model, key)
                        model_dtype = getattr(self.model, "manual_cast_dtype", None)
                        weight, _, _ = get_key_weight(self.model, key)
                        if model_dtype is None or weight is None:
                            return 0
                        if weight.dtype != model_dtype or isinstance(weight, QuantizedTensor):
                            return weight.numel() * model_dtype.itemsize
                        return 0

                    module_offload_mem += check_module_offload_mem("{}.weight".format(n))
                    module_offload_mem += check_module_offload_mem("{}.bias".format(n))
                loading.append((module_offload_mem, module_mem, n, m, params))
        return loading

    @timed("placement/patch and transfer")
    def load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
        ensure_transfer_healthy()
        from modules.generation.batch.batch_resources import evict_bulk_graph
        evict_bulk_graph(self.model)
        from backend.memory.residency.resident_denoiser_graph import discard_resident_graph
        discard_resident_graph(self.model)
        from backend import aimdo_runtime
        aimdo_runtime.before_placement(self, invalidate=force_patch_weights or full_load)
        # A failed load may have changed callbacks/manual-cast flags before
        # model_lowvram or the resident byte count has been published.
        self.model._forge_placement_incomplete = True
        mem_counter = 0
        patch_counter = 0
        lowvram_counter = 0
        lowvram_mem_counter = 0
        loading = self._load_list()

        load_completely = []
        offloaded = []
        offload_buffer = 0
        loading.sort(reverse=True)
        runtime_resident = None
        placement_owner = None
        placement_prefixes = ()
        placement_root_prefix = "diffusion_model."
        placement_samples = []
        # Fresh, single-device loads only. Standard additive native patches
        # may use revision-specific evidence, with unchanged scratch reserves.
        from backend.single_gpu_fastpaths import single_gpu_flag
        if ((single_gpu_flag("residency_plan") or single_gpu_flag("adaptive_weight_residency"))
                and not full_load and not force_patch_weights
                and getattr(device_to, "type", None) == "cuda"
                and not self.force_cast_weights and not self.object_patches
                and (not self.patches and not self.weight_wrapper_patches
                     or getattr(self, "_forge_lora_residency_revision", None) == self.patches_uuid)
                and not self.backup
                and not getattr(self, "extra_model_patchers_during_sampling", None)):
            from backend.args import args
            from backend.modules.k_model import KModel
            from backend.memory.residency.residency_policy import load_plan, fresh_load_order, hot_krea_load_order
            from backend.sampling.invariant_cache import cache_dependencies_safe
            if (type(self.model) is KModel
                    and not getattr(self.model.diffusion_model, "_multi_gpu_shard_devices", None)
                    and cache_dependencies_safe(self.model.diffusion_model)):
                evidence = (load_plan(args.residency_plan, self.model.diffusion_model)
                            if args.residency_plan and not self.patches and not self.weight_wrapper_patches else None)
                ordered = loading
                if evidence:
                    ordered = fresh_load_order(loading, evidence)
                elif single_gpu_flag("adaptive_weight_residency"):
                    from backend.nn.krea import SingleStreamDiT
                    if type(self.model.diffusion_model) is SingleStreamDiT:
                        ordered = hot_krea_load_order(loading)
                    if single_gpu_flag("memory_safeguards") or getattr(args, "experimental_performance", False):
                        from backend.execution.stages.stage_architectures import residency_prefixes
                        from backend.memory.residency.runtime_residency import adaptive_resident_set, runtime_evidence, placement_evidence
                        prefixes = residency_prefixes(self.model.diffusion_model)
                        if prefixes:
                            measured = runtime_evidence(self.model.diffusion_model, device_to, self.patches_uuid)
                            placement = None
                            if single_gpu_flag("remaining_experiments"):
                                placement_owner = self.model.diffusion_model
                                placement_prefixes = prefixes
                                placement = placement_evidence(placement_owner, device_to, self.patches_uuid)
                            runtime_resident = adaptive_resident_set(ordered, measured, lowvram_model_memory,
                                                                     memory_management.NUM_STREAMS, prefixes, placement=placement,
                                                                     group_swaps=single_gpu_flag("experimental_memory_optimizations"))
                            if runtime_resident is not None:
                                logger.info("Applying runtime-measured %s residency within the original memory budget",
                                            type(self.model.diffusion_model).__name__)
                if not evidence:
                    from backend.model_specific.krea.krea_txt2img import current_text_sampling
                    state = current_text_sampling()
                    if state is not None and state.patcher is self and state.immutable():
                        from backend.model_specific.krea.krea_transfer_policy import fusion_is_cold, phase_resident_set
                        phase_plan = phase_resident_set(ordered, lowvram_model_memory, memory_management.NUM_STREAMS,
                                                        cold = fusion_is_cold(state.model, state.revision),
                                                        selected = runtime_resident)
                        if phase_plan is not None:
                            runtime_resident = phase_plan
                            logger.info("Krea cache feedback: prefer hot block weights on fresh placement")
                        if single_gpu_flag("krea_fit_packing"):
                            from backend.memory.placement.fit_plan_cache import cached_fit_rows
                            fitted = cached_fit_rows(ordered, lowvram_model_memory, memory_management.NUM_STREAMS,
                                                     selected=runtime_resident,
                                                     stage_prefixes=("diffusion_model.blocks.",))
                            if fitted is not None:
                                runtime_resident = fitted
                                logger.info("Krea model fitting: improved fresh placement within existing reserve")
                if (not evidence and runtime_resident is None and single_gpu_flag("stage_fit_packing")
                        and not self.patches and not self.weight_wrapper_patches):
                    from backend.args import dynamic_args
                    from backend.execution.stages.stage_architectures import ordered_stages
                    if not dynamic_args.ref_latents and dynamic_args.context_handler is None:
                        prefixes = tuple("diffusion_model." + name + "." for name, _ in
                                         ordered_stages(self.model.diffusion_model, include_fixed=True))
                        if prefixes:
                            from backend.memory.placement.fit_plan_cache import cached_fit_rows
                            fitted = cached_fit_rows(ordered, lowvram_model_memory, memory_management.NUM_STREAMS,
                                                     stage_prefixes=prefixes)
                            if fitted is not None:
                                runtime_resident = fitted
                                logger.info("Native stage fitting: improved %s placement within existing reserve",
                                            type(self.model.diffusion_model).__name__)
                if [item[2] for item in ordered] != [item[2] for item in loading]:
                    logger.info("Applying %s residency priority within equal-size groups", "measured" if evidence else "Krea frequency")
                    loading = ordered
        # VAE evidence belongs only to the currently proved encoder or decoder.
        # Use the same fresh-placement budget replay, never a new reserve.
        if (not full_load and not force_patch_weights and getattr(device_to, "type", None) == "cuda"
                and single_gpu_flag("experimental_memory_optimizations")):
            from backend.vae.placement.vae_phase_placement import vae_placement_plan
            phase_plan = vae_placement_plan(self)
            if phase_plan is not None:
                from backend.memory.residency.runtime_residency import adaptive_resident_set, runtime_evidence, placement_evidence
                placement_owner, placement_root_prefix = phase_plan
                placement_prefixes = ("",)
                runtime_resident = adaptive_resident_set(
                    loading, runtime_evidence(placement_owner, device_to, self.patches_uuid),
                    lowvram_model_memory, memory_management.NUM_STREAMS, placement_prefixes,
                    placement=placement_evidence(placement_owner, device_to, self.patches_uuid),
                    group_swaps=True, root_prefix=placement_root_prefix)
                if runtime_resident is not None:
                    logger.info("Applying measured VAE %s residency within the original reserve", placement_root_prefix)
        for i, x in enumerate(loading):
            module_offload_mem, module_mem, n, m, params = x

            lowvram_weight = False

            potential_offload = max(offload_buffer, module_offload_mem + sum([x1[1] for x1 in loading[i + 1 : i + 1 + memory_management.NUM_STREAMS]]))
            lowvram_fits = mem_counter + module_mem + potential_offload < lowvram_model_memory
            if runtime_resident is not None:
                # The planner replays these same checks and may decline weights
                # that would otherwise fit. Keep the actual fit check as a guard.
                lowvram_fits = lowvram_fits and n in runtime_resident

            weight_key = "{}.weight".format(n)
            bias_key = "{}.bias".format(n)

            # A partially loaded model can be revisited with a tighter loading
            # budget. Its already-resident weights are still patched; installing
            # a low-VRAM patch on top of them would apply the LoRA twice.
            # Actual eviction is handled by partially_unload, which restores
            # the original weights before installing low-VRAM callbacks.
            if not full_load and not lowvram_fits and getattr(m, "forge_patched_weights", False):
                mem_counter += module_mem
                if hasattr(m, "weight_function"):
                    m.weight_function = [f for f in m.weight_function if not isinstance(f, LowVramPatch)]
                if hasattr(m, "bias_function"):
                    m.bias_function = [f for f in m.bias_function if not isinstance(f, LowVramPatch)]
                continue

            if not full_load and hasattr(m, "parameters_manual_cast"):
                if not lowvram_fits:
                    offload_buffer = potential_offload
                    lowvram_weight = True
                    lowvram_counter += 1
                    lowvram_mem_counter += module_mem
                    if hasattr(m, "prev_parameters_manual_cast"):
                        continue

            cast_weight = self.force_cast_weights
            m.forge_force_cast_weights = self.force_cast_weights
            if lowvram_weight:
                if hasattr(m, "parameters_manual_cast"):
                    m.weight_function = []
                    m.bias_function = []

                if weight_key in self.patches:
                    if force_patch_weights:
                        self.patch_weight_to_device(weight_key)
                    else:
                        m.weight_function = [LowVramPatch(weight_key, self.patches)]
                        patch_counter += 1
                if bias_key in self.patches:
                    if force_patch_weights:
                        self.patch_weight_to_device(bias_key)
                    else:
                        m.bias_function = [LowVramPatch(bias_key, self.patches)]
                        patch_counter += 1

                cast_weight = True
                offloaded.append((module_mem, n, m, params))
            else:
                if hasattr(m, "parameters_manual_cast"):
                    wipe_lowvram_weight(m)

                if full_load or lowvram_fits:
                    mem_counter += module_mem
                    load_completely.append((module_mem, n, m, params))
                else:
                    offload_buffer = potential_offload

            if cast_weight and hasattr(m, "parameters_manual_cast"):
                m.prev_parameters_manual_cast = m.parameters_manual_cast
                m.parameters_manual_cast = True

            if weight_key in self.weight_wrapper_patches:
                m.weight_function.extend(self.weight_wrapper_patches[weight_key])

            if bias_key in self.weight_wrapper_patches:
                m.bias_function.extend(self.weight_wrapper_patches[bias_key])

        offload_to_cpu = memory_management.is_device_cpu(self.offload_device) and device_to is not None and not memory_management.is_device_cpu(device_to)
        # The upstream backup registry would disable Neo's audited resident
        # shadow/AIMDO contracts. Use mmap backups only on ordinary placement.
        keep_weights = (lowvram_counter > 0 and not utils.DISABLE_MMAP and offload_to_cpu
                        and not single_gpu_flag("resident_weight_transfers")
                        and not single_gpu_flag("experimental_memory_optimizations")
                        and not aimdo_runtime.enabled(device_to))
        weight_uses = None

        load_completely.sort(reverse=True)
        if any(not getattr(row[2], "forge_patched_weights", False) for row in load_completely):
            # Newly resident weights must not compete with our old VBAR
            # mapping. Quiescence was established before any mutations.
            aimdo_runtime.close_patcher(self)
        if self.pinned and any(
                key_param_name_to_key(n, param) in self.pinned
                for _, n, m, params in load_completely
                if not getattr(m, "forge_patched_weights", False)
                for param in params):
            memory_management.drain_pin_transfers(device_to)
        for x in load_completely:
            n = x[1]
            m = x[2]
            params = x[3]
            if hasattr(m, "forge_patched_weights"):
                if m.forge_patched_weights == True:
                    continue

            for param, weight in params.items():
                key = key_param_name_to_key(n, param)
                self.unpin_weight(key)
                self.patch_weight_to_device(key, device_to=device_to)
                if (keep_weights and hasattr(m, "parameters_manual_cast") and key not in self.backup
                        and weight.device.type == "cpu" and not self.weight_inplace_update):
                    data = weight._qdata if isinstance(weight, QuantizedTensor) else weight
                    if not getattr(data.untyped_storage(), "_forge_mmap", False):
                        continue

                    from backend.memory.transfer.storage_identity import root_storage_inventory, storage_keys
                    if weight_uses is None:
                        weight_uses = root_storage_inventory(self.model) or ({}, {})
                    counts, identities = weight_uses
                    keys = storage_keys(weight)
                    if keys and identities.get(id(weight), 0) == 1 and all(counts.get(k, 0) == 1 for k in keys):
                        self.backup[key] = WeightBackup(weight.detach(), False)

            logger.debug("lowvram: loaded module regularly {} {}".format(n, m))
            m.forge_patched_weights = True

        from backend.memory.placement.resident_placement import placement_transfer
        with phase("placement/resident weight transfer"), placement_transfer(
                self, device_to, full_load = full_load, force_patch_weights=force_patch_weights) as transfer:
            for x in load_completely:
                _, name, module, params = x
                relative = name.removeprefix(placement_root_prefix)
                measure = (placement_owner is not None and len(placement_samples) < 128
                           and name.startswith(placement_root_prefix) and relative.startswith(placement_prefixes)
                           and hasattr(module, "parameters_manual_cast") and bool(params)
                           and all(type(p) is torch.nn.Parameter and p.device.type == "cpu"
                                   and p.dtype in (torch.float16, torch.bfloat16, torch.float32)
                                   and p.is_contiguous() for p in params.values()))
                if measure:
                    stream = torch.cuda.current_stream(device_to)
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record(stream)
                    transfer.move(name, module)
                    end.record(stream)
                    placement_samples.append((relative, start, end))
                else:
                    transfer.move(name, module)

            # Offloaded CPU preparation can overlap queued, disjoint H2D
            # transfers. The enclosing owner scope drains before publication.
            from backend.quantization.packing.gate_up_packing import pack_offloaded_gate_up
            from backend.memory.placement.placement_preparation import pin_jobs
            with phase("placement/coalesce and pin offloaded weights"):
                pack_offloaded_gate_up(self, offloaded)
                from backend.vae.placement.vae_phase_placement import vae_placement_plan
                if (getattr(device_to, "type", None) == "cuda"
                        and (aimdo_runtime.enabled(device_to) or vae_placement_plan(self) is not None)):
                    # Prepare the canonical CPU owner before registering it.
                    # Do not replace an address that is already pinned.
                    from backend.memory.residency.native_source_preparation import prepare_versioned_sources
                    prepare_versioned_sources(self, offloaded)
                from backend.memory.transfer.deferred_pins import defer_pin_job
                for n, param in pin_jobs(offloaded, selective=transfer.enabled):
                    if transfer.enabled and defer_pin_job(self, n, param):
                        continue
                    self.pin_weight_to_device(key_param_name_to_key(n, param))

        usable_stat = "{:.2f} MB usable, ".format(lowvram_model_memory / (1024 * 1024)) if lowvram_model_memory < 1e32 else ""
        if lowvram_counter > 0:
            logger.info("loaded partially; {}{:.2f} MB loaded, {:.2f} MB offloaded, {:.2f} MB buffer reserved, lowvram patches: {}".format(usable_stat, mem_counter / (1024 * 1024), lowvram_mem_counter / (1024 * 1024), offload_buffer / (1024 * 1024), patch_counter))
            self.model.model_lowvram = True
        else:
            logger.info("loaded completely; {}{:.2f} MB loaded, full load: {}".format(usable_stat, mem_counter / (1024 * 1024), full_load))
            self.model.model_lowvram = False
            if full_load:
                scope = applied_scope(self.model)
                if scope:
                    move_active_subtrees(self.model, device_to, scope)
                    mem_counter = placement_size(self)
                else:
                    self.model.to(device_to)
                    mem_counter = self.model_size()

        if device_to is not None and getattr(device_to, "type", None) == "cuda":
            from backend import aimdo_runtime
            if aimdo_runtime.enabled(device_to):
                candidates = []
                # The scoped, measured placement order is authoritative.
                # named_modules() would discard residency priority evidence.
                for _, _, name, module, _ in loading:
                    weight = getattr(module, "weight", None)
                    if (weight is not None and getattr(weight, "device", None) is not None
                            and weight.device.type == "cpu"
                            and hasattr(module, "weight_function")
                            and hasattr(module, "bias_function")):
                        candidates.append((name, module))
                aimdo_runtime.prepare_patcher(self, device_to, candidates)

        # Patching copies and kernels run on the caller's current stream. Finish
        # them once before publishing residency, including transfers above.
        # Forward-time offload streams retain their own waits in operations.py.
        if memory_management.is_device_cuda(device_to):
            torch.cuda.current_stream(device_to).synchronize()
        elif memory_management.is_device_xpu(device_to):
            torch.xpu.current_stream(device_to).synchronize()

        if placement_owner is not None and placement_samples:
            from backend.memory.residency.runtime_residency import record_placement_samples
            record_placement_samples(placement_owner, device_to, self.patches_uuid, placement_samples)
        self.current_device = device_to
        self.model.lowvram_patch_counter += patch_counter
        self.model.model_loaded_weight_memory = mem_counter
        self.model.model_offload_buffer_memory = offload_buffer
        self.model.current_weight_patches_uuid = self.patches_uuid
        self.model._forge_placement_incomplete = False

    def patch_model(self, device_to=None, lowvram_model_memory=0, load_weights=True, force_patch_weights=False):
        for k in self.object_patches:
            old = utils.set_attr_raw(self.model, k, self.object_patches[k])
            if k not in self.object_patches_backup:
                self.object_patches_backup[k] = old

        if lowvram_model_memory == 0:
            full_load = True
        else:
            full_load = False

        if load_weights:
            self.load(device_to, lowvram_model_memory=lowvram_model_memory, force_patch_weights=force_patch_weights, full_load=full_load)
        return self.model

    def unpatch_model(self, device_to=None, unpatch_weights=True):
        ensure_transfer_healthy()
        from modules.generation.batch.batch_resources import evict_bulk_graph
        evict_bulk_graph(self.model)
        from backend.memory.residency.resident_denoiser_graph import discard_resident_graph
        discard_resident_graph(self.model)
        from backend import aimdo_runtime
        aimdo_runtime.before_placement(self, invalidate=unpatch_weights)
        if unpatch_weights:
            from backend.memory.placement.resident_placement import restore_all_shadows
            restore_all_shadows(self, device_to)
            self.unpin_all_weights()
            if self.model.model_lowvram or getattr(self.model, "_forge_placement_incomplete", False):
                for m in self.model.modules():
                    wipe_lowvram_weight(m)

                self.model.model_lowvram = False
                self.model.lowvram_patch_counter = 0

            keys = list(self.backup.keys())

            for k in keys:
                bk = self.backup[k]
                if bk.inplace_update:
                    utils.copy_to_param(self.model, k, bk.weight)
                else:
                    utils.set_attr(self.model, k, bk.weight)

            self.model.current_weight_patches_uuid = None
            self.backup.clear()

            if device_to is not None:
                self.model.to(device_to)
                self.current_device = device_to
            self.model.model_loaded_weight_memory = 0
            self.model.model_offload_buffer_memory = 0

            for m in self.model.modules():
                if hasattr(m, "forge_patched_weights"):
                    del m.forge_patched_weights

        keys = list(self.object_patches_backup.keys())
        for k in keys:
            utils.set_attr_raw(self.model, k, self.object_patches_backup[k])

        self.object_patches_backup.clear()
        if unpatch_weights:
            self.model._forge_placement_incomplete = False

    def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False, *, shadow_names=None):
        ensure_transfer_healthy()
        from modules.generation.batch.batch_resources import evict_bulk_graph
        evict_bulk_graph(self.model)
        from backend.memory.residency.resident_denoiser_graph import discard_resident_graph
        discard_resident_graph(self.model)
        from backend import aimdo_runtime
        aimdo_runtime.close_patcher(self)
        memory_freed = 0
        shadow_freed = 0
        patch_counter = 0
        unload_list = self._load_list()
        unload_list.sort()
        from backend.memory.placement.resident_placement import shadow_restore_allowed, restore_cpu_shadow
        restore_shadows = shadow_restore_allowed(self, device_to, force_patch_weights=force_patch_weights)
        if shadow_names is not None:
            # Cooperative eviction must never fall back to a new D2H copy.
            if not restore_shadows:
                return 0
            from backend.memory.residency.resident_shadows import existing_pool
            from backend.memory.placement.resident_placement import _leaf
            pool = existing_pool(self.model)
            unload_list = [item for item in unload_list if item[2] in shadow_names
                           and set(item[4]) == {"weight"} and _leaf(item[3])
                           and item[3].weight.device == self.load_device
                           and pool.matches(item[2], item[3].weight)
                           and item[1] == pool.entries[item[2]][-1]]

        offload_buffer = self.model.model_offload_buffer_memory
        if len(unload_list) > 0:
            NS = memory_management.NUM_STREAMS
            offload_weight_factor = [min(offload_buffer / (NS + 1), unload_list[0][1])] * NS

        for unload in unload_list:
            if memory_to_free + offload_buffer - self.model.model_offload_buffer_memory < memory_freed:
                break
            module_offload_mem, module_mem, n, m, params = unload

            potential_offload = module_offload_mem + sum(offload_weight_factor)

            lowvram_possible = hasattr(m, "parameters_manual_cast")
            if hasattr(m, "forge_patched_weights") and m.forge_patched_weights == True:
                move_weight = True
                for param in params:
                    key = key_param_name_to_key(n, param)
                    bk = self.backup.get(key, None)
                    if bk is not None:
                        if not lowvram_possible:
                            move_weight = False
                            break

                        if bk.inplace_update:
                            utils.copy_to_param(self.model, key, bk.weight)
                        else:
                            utils.set_attr(self.model, key, bk.weight)
                        self.backup.pop(key)

                weight_key = "{}.weight".format(n)
                bias_key = "{}.bias".format(n)
                if move_weight:
                    cast_weight = self.force_cast_weights
                    if restore_shadows and restore_cpu_shadow(self, n, m, device_to):
                        shadow_freed += module_mem
                    elif shadow_names is not None:
                        continue
                    else:
                        m.to(device_to)
                    if lowvram_possible:
                        if weight_key in self.patches:
                            if force_patch_weights:
                                self.patch_weight_to_device(weight_key)
                            else:
                                m.weight_function.append(LowVramPatch(weight_key, self.patches))
                                patch_counter += 1
                        if bias_key in self.patches:
                            if force_patch_weights:
                                self.patch_weight_to_device(bias_key)
                            else:
                                m.bias_function.append(LowVramPatch(bias_key, self.patches))
                                patch_counter += 1
                        cast_weight = True

                    if cast_weight and hasattr(m, "parameters_manual_cast"):
                        m.prev_parameters_manual_cast = m.parameters_manual_cast
                        m.parameters_manual_cast = True
                    m.forge_patched_weights = False
                    memory_freed += module_mem
                    offload_buffer = max(offload_buffer, potential_offload)
                    offload_weight_factor.append(module_mem)
                    offload_weight_factor.pop(0)
                    logger.debug("freed {}".format(n))

                    for param in params:
                        self.pin_weight_to_device(key_param_name_to_key(n, param))

        if shadow_names is not None and not memory_freed:
            return 0
        self.model.model_lowvram = True
        self.model.lowvram_patch_counter += patch_counter
        self.model.model_loaded_weight_memory -= memory_freed
        self.model.model_offload_buffer_memory = offload_buffer
        logger.info("Unloaded partially: {:.2f} MB freed, {:.2f} MB remains loaded, {:.2f} MB buffer reserved, lowvram patches: {}".format(memory_freed / (1024 * 1024), self.model.model_loaded_weight_memory / (1024 * 1024), offload_buffer / (1024 * 1024), self.model.lowvram_patch_counter))
        if shadow_freed:
            logger.info("CPU originals restored during partial eviction: %.0f MiB of resident weights", shadow_freed / 1024**2)
        return memory_freed

    def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        unpatch_weights = (getattr(self.model, "_forge_placement_incomplete", False)
                           or self.model.current_weight_patches_uuid is not None
                           and (self.model.current_weight_patches_uuid != self.patches_uuid or force_patch_weights))

        used = self.model.model_loaded_weight_memory
        self.unpatch_model(self.offload_device, unpatch_weights=unpatch_weights)
        if unpatch_weights:
            extra_memory += used - self.model.model_loaded_weight_memory

        self.patch_model(load_weights=False)
        if extra_memory < 0 and not unpatch_weights:
            self.partially_unload(self.offload_device, -extra_memory, force_patch_weights=force_patch_weights)
            return 0
        full_load = False
        if self.model.model_lowvram == False and self.model.model_loaded_weight_memory > 0:
            return 0
        if self.model.model_loaded_weight_memory + extra_memory > placement_size(self):
            full_load = True
        current_used = self.model.model_loaded_weight_memory

        try:
            self.load(device_to, lowvram_model_memory=current_used + extra_memory, force_patch_weights=force_patch_weights, full_load=full_load)
        except Exception as e:
            from backend.memory.recovery.memory_errors import fatal_cuda_error, is_cuda_allocation_oom
            if fatal_cuda_error(e):
                raise
            if getattr(device_to, "type", None) == "cuda" and is_cuda_allocation_oom(e):
                # Drop temporary tensors in unwound frames before trying to
                # restore CPU placement. Keep the original traceback locations.
                from traceback import clear_frames
                clear_frames(e.__traceback__)
            self.detach()
            raise

        return self.model.model_loaded_weight_memory - current_used

    def detach(self, unpatch_all=True):
        ensure_transfer_healthy()
        from modules.generation.batch.batch_resources import evict_bulk_graph
        evict_bulk_graph(self.model)
        from backend import aimdo_runtime
        aimdo_runtime.close_patcher(self)
        self.model_patches_to(self.offload_device)
        if unpatch_all:
            self.unpatch_model(self.offload_device, unpatch_weights=unpatch_all)
        return self.model

    def cleanup(self):
        self.model_patches_call_function(function_name="cleanup")
        if hasattr(self.model, "current_patcher"):
            self.model.current_patcher = None

    def __del__(self):
        from backend import aimdo_runtime
        from backend.memory.placement.loaded_owner import shares_parent_pins
        aimdo_runtime.close_patcher(self)
        # Clones share the exact registration sets with their live parent.
        # Explicit placement/unload still drains and releases them; merely
        # destroying an obsolete clone must not unregister the family's pins.
        if not shares_parent_pins(self):
            self.unpin_all_weights()
        self.detach(unpatch_all=False)
