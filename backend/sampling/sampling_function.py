# Referenced some codes from ComfyUI, with some parts rewritten
# to support different special control methods in Forge
# Copyright Forge 2024

import collections
import contextlib
import math
import weakref
from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backend.patcher.unet import UnetPatcher
    from modules.sd_samplers_cfg_denoiser import CFGDenoiser, CFGDenoiserParams

import torch

from backend import memory_management, utils
from backend.args import args, dynamic_args
from backend.multi_gpu.devices import selected_cuda_devices
from backend.performance.component_runtime import sampling_prepare_scope, sampling_step_scope
from backend.performance.performance_profile import component_scope, feature_value, patcher_execution_mode
from backend.memory.recovery.memory_errors import fatal_cuda_error, is_device_allocation_oom
from backend.sampling.condition import (
    Condition,
    ConditionCrossAttn,
    compile_conditions,
    compile_weighted_conditions,
    repeat_to_batch_size,
)
from backend.sampling.krea_cache import (
    clear_current_krea_cache,
    krea_text_fusion_condition,
    krea_text_fusion_revision,
)
from backend.performance import record_region
from backend.sampling.invariant_cache import (
    cache_dependencies_safe, clear_invariants, invariant_condition,
    invariant_revision, invariant_scope_active,
)
from modules import shared


_parallel_cfg_cache = None


def _replicas(value):
    if value is None:
        return ()
    return value if isinstance(value, tuple) else (value,)


def _replica_value(replicas):
    replicas = tuple(replicas)
    return replicas[0] if len(replicas) == 1 else replicas or None


def _replica_revision_matches(value, unet):
    group = _replicas(value)
    return bool(group) and all(replica.patches_uuid == unet.patches_uuid for replica in group)


def _replica_devices(value):
    return tuple(replica.load_device for replica in _replicas(value))


def _unload_replica_group(value, rollback=False):
    failed = []
    for replica in _replicas(value):
        tracked = False
        try:
            for loaded in list(memory_management.current_loaded_models):
                if loaded.model is replica:
                    tracked = True
                    if not loaded.model_unload():
                        raise RuntimeError("Replica was not fully unloaded")
                    memory_management.current_loaded_models.remove(loaded)
            if not tracked and rollback:
                replica.detach()
        except Exception as error:
            if fatal_cuda_error(error):
                raise
            failed.append(replica)
            memory_management.logger.exception("Failed to release a parallel replica on %s", replica.load_device)
    return _replica_value(failed)


def _discard_parallel_cfg_cache():
    global _parallel_cfg_cache
    cached = _parallel_cfg_cache
    if cached is None:
        return True
    failed = _unload_replica_group(cached[1], rollback=True)
    _parallel_cfg_cache = (cached[0], failed) if failed is not None else None
    return failed is None


def _clear_parallel_cfg_cache(reference):
    if _parallel_cfg_cache is not None and _parallel_cfg_cache[0] is reference:
        _discard_parallel_cfg_cache()


def _invalidate_parallel_cfg_cache(model):
    if _parallel_cfg_cache is not None and _parallel_cfg_cache[0]() is model:
        _discard_parallel_cfg_cache()


def _parallel_cfg_patcher_eligible(unet):
    return not (unet.object_patches or unet.controlnet_linked_list is not None
                or unet.extra_model_patchers_during_sampling or unet.extra_concat_condition is not None)


def _parallel_batch_callbacks_safe():
    from modules import script_callbacks

    for entry in script_callbacks.callback_map["callbacks_cfg_denoiser"]:
        predicate = getattr(getattr(entry, "callback", None), "_forge_parallel_batch_safe", None)
        if not callable(predicate):
            return False
        try:
            if not predicate():
                return False
        except Exception:
            memory_management.logger.exception("Parallel batch callback safety check failed")
            return False
    return True


def _parallel_batch_model_supported(unet):
    from backend.nn.anima import Anima
    from backend.nn.chroma import IntegratedChromaTransformer2DModel
    from backend.nn.flux import IntegratedFluxTransformer2DModel
    from backend.nn.krea import SingleStreamDiT
    from backend.nn.moss_image import MOSSImage
    from backend.nn.qwen import QwenImageTransformer2DModel
    from backend.nn.qwen21 import QwenImage21Transformer2DModel
    from backend.nn.unet import IntegratedUNet2DConditionModel

    supported = (Anima, SingleStreamDiT, IntegratedFluxTransformer2DModel, IntegratedChromaTransformer2DModel,
                 IntegratedUNet2DConditionModel, MOSSImage, QwenImageTransformer2DModel, QwenImage21Transformer2DModel)
    return type(getattr(unet.model, "diffusion_model", None)) in supported


def condition_cache_allowed(model_options):
    return not any(
        model_options.get(option)
        for option in ("conditioning_modifiers", "sampler_pre_cfg_function", "model_function_wrapper")
    )


def get_area_and_mult(conds, x_in, timestep_in, condition_cache=None, direct_full_area=False, uniform_weights=False):
    batch_size = x_in.shape[0]
    batch_indices = conds.get("batch_indices")
    if batch_indices is not None:
        x_in = x_in[batch_indices]

    area = (x_in.shape[2], x_in.shape[3], 0, 0)
    strength = 1.0

    if "timestep_start" in conds:
        timestep_start = conds["timestep_start"]
        if timestep_in[0] > timestep_start:
            return None
    if "timestep_end" in conds:
        timestep_end = conds["timestep_end"]
        if timestep_in[0] < timestep_end:
            return None
    if "area" in conds:
        area = conds["area"]
    if "strength" in conds:
        strength = conds["strength"]

    input_x = x_in[:, :, area[2] : area[0] + area[2], area[3] : area[1] + area[3]]

    if direct_full_area:
        mult = None
    elif "mask" in conds:
        mask_strength = 1.0
        if "mask_strength" in conds:
            mask_strength = conds["mask_strength"]
        mask = conds["mask"]
        if batch_indices is not None and mask.shape[0] == batch_size:
            mask = mask[batch_indices]
        assert mask.shape[1] == x_in.shape[2]
        assert mask.shape[2] == x_in.shape[3]
        mask = mask[:, area[2] : area[0] + area[2], area[3] : area[1] + area[3]]
        if mask.shape[0] == 1 and input_x.shape[0] > 1:
            mask = mask.expand(input_x.shape[0], -1, -1)
        elif mask.shape[0] != input_x.shape[0]:
            mask = repeat_to_batch_size(mask, input_x.shape[0])
        if not isinstance(mask_strength, (int, float)) or mask_strength != 1.0:
            mask = mask * mask_strength
        if not isinstance(strength, (int, float)) or strength != 1.0:
            mask = mask * strength
        # Every channel uses the same mask. Keep it as a read-only broadcast
        # instead of materializing a second copy for each latent channel.
        mult = mask.unsqueeze(1).expand(-1, input_x.shape[1], -1, -1)
    elif (uniform_weights and batch_indices is None and type(strength) in (int, float)
          and tuple(area) == (x_in.shape[2], x_in.shape[3], 0, 0)):
        # Keep tensor dtype/promotion semantics, but broadcast a single value.
        mult = input_x.new_full((1,) * input_x.ndim, strength)
    else:
        mult = torch.full_like(input_x, strength)

    if not direct_full_area and "mask" not in conds:
        rr = 8
        if area[2] != 0:
            for t in range(rr):
                mult[:, :, t : 1 + t, :] *= (1.0 / rr) * (t + 1)
        if (area[0] + area[2]) < x_in.shape[2]:
            for t in range(rr):
                mult[:, :, area[0] - 1 - t : area[0] - t, :] *= (1.0 / rr) * (t + 1)
        if area[3] != 0:
            for t in range(rr):
                mult[:, :, :, t : 1 + t] *= (1.0 / rr) * (t + 1)
        if (area[1] + area[3]) < x_in.shape[3]:
            for t in range(rr):
                mult[:, :, :, area[1] - 1 - t : area[1] - t] *= (1.0 / rr) * (t + 1)

    conditioning = {}
    model_conds = conds["model_conds"]
    condition_cache_key = tuple((name, getattr(value, "cache_key", None)) for name, value in model_conds.items())
    if not model_conds or any(key is None for _, key in condition_cache_key):
        condition_cache_key = None
    elif condition_cache_key is not None:
        try:
            hash(condition_cache_key)
        except TypeError:
            condition_cache_key = None
    for c in model_conds:
        value = model_conds[c]
        if batch_indices is not None and isinstance(value.cond, torch.Tensor) and value.cond.ndim > 0 and value.cond.shape[0] == batch_size:
            value = value._copy_with(value.cond[batch_indices])
        conditioning[c] = value.process_cond(batch_size=x_in.shape[0], device=x_in.device, area=area, cache=condition_cache)

    control = conds.get("control", None)

    patches = None
    cond_obj = collections.namedtuple(
        "cond_obj", ["input_x", "mult", "conditioning", "area", "control", "patches", "batch_indices", "condition_cache_key"]
    )
    return cond_obj(input_x, mult, conditioning, area, control, patches, batch_indices, condition_cache_key)


def cond_equal_size(c1, c2):
    if c1 is c2:
        return True
    if c1.keys() != c2.keys():
        return False
    for k in c1:
        if not c1[k].can_concat(c2[k]):
            return False
    return True


def can_concat_cond(c1, c2):
    if not shared.batch_cond_uncond:
        return False
    if c1.batch_indices != c2.batch_indices:
        return False
    if any(ref.shape[0] > 1 for ref in dynamic_args.ref_latents):
        return False
    if c1.input_x.shape != c2.input_x.shape:
        return False

    def objects_concatable(obj1, obj2):
        if (obj1 is None) != (obj2 is None):
            return False
        if obj1 is not None:
            if obj1 is not obj2:
                return False
        return True

    if not objects_concatable(c1.control, c2.control):
        return False

    if not objects_concatable(c1.patches, c2.patches):
        return False

    return cond_equal_size(c1.conditioning, c2.conditioning)


def cond_cat(c_list):
    temp = {}
    for x in c_list:
        for k in x:
            cur = temp.get(k, [])
            cur.append(x[k])
            temp[k] = cur

    out = {}
    for k in temp:
        conds = temp[k]
        out[k] = conds[0].concat(conds[1:])

    return out


def _assembled_native_conditions(groups, model, x, model_options, condition_cache, key):
    if (key is None or not single_gpu_flag("assembled_condition_cache")
            or not invariant_scope_active()
            or not _native_full_area_cfg(model, x, model_options, condition_cache)
            or not groups or not all(_standard_condition_fields(group) for group in groups)
            or not cache_dependencies_safe(model.diffusion_model)):
        return cond_cat(groups)
    names = tuple(groups[0])
    if any(tuple(group) != names for group in groups):
        return cond_cat(groups)
    from backend.sampling.invariant_cache import cached_invariant
    source = groups[0][names[0]].cond
    def version(tensor):
        try:
            return tensor._version
        except RuntimeError:
            # Native inference tensors use the existing semantic schedule key.
            return None
    geometry = tuple(tuple((name, tuple(group[name].cond.shape), group[name].cond.dtype,
                            group[name].cond.device, version(group[name].cond)) for name in names)
                     for group in groups)
    def assemble():
        merged = cond_cat(groups)
        return tuple(merged[name] for name in names)
    with invariant_condition(key):
        values = cached_invariant(model.diffusion_model, "assembled_conditioning", source,
                                  model_options.get("transformer_options", {}), assemble, geometry=geometry)
    return dict(zip(names, values))


def compute_cond_mark(cond_or_uncond, sigmas):
    cond_or_uncond_size = int(sigmas.shape[0])
    return sigmas.new_tensor(cond_or_uncond).repeat_interleave(cond_or_uncond_size)


def should_skip_unconditional(step, sigma, s_min_uncond, every_step=False):
    """Check NGMS only when enabled, avoiding a disabled CUDA scalar read."""
    if not (step % 2 or every_step) or not (s_min_uncond > 0):
        return False
    return 0 < sigma[0] < s_min_uncond


def compute_cond_indices(cond_or_uncond, sigmas):
    cond_indices, uncond_indices = _cached_cond_indices(tuple(cond_or_uncond), int(sigmas.shape[0]))
    # Return fresh lists because model extensions receive these through
    # transformer_options and may mutate them.
    return list(cond_indices), list(uncond_indices)


@lru_cache(maxsize=64)
def _cached_cond_indices(cond_or_uncond, sigma_batch_size):
    cond_indices = []
    uncond_indices = []
    for i, cx in enumerate(cond_or_uncond):
        target = cond_indices if cx == 0 else uncond_indices
        target.extend(range(i * sigma_batch_size, (i + 1) * sigma_batch_size))
    return tuple(cond_indices), tuple(uncond_indices)


from backend.single_gpu_fastpaths import reference_signature, schedule_options_safe, single_gpu_flag


def _native_full_area_cfg(model, x, model_options, condition_cache):
    if (not getattr(args, "direct_full_area_cfg", False) or condition_cache is None
            or x.ndim not in (4, 5) or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or set(model_options) - {"transformer_options"}
            or not schedule_options_safe(model_options.get("transformer_options", {}))
            or dynamic_args.ref_latents or dynamic_args.context_handler is not None
            or any(getattr(args, key, None) is not None for key in
                   ("multi_gpu_devices", "parallel_cfg", "parallel_batch"))):
        return False
    from backend.modules.k_model import KModel
    from backend.nn.anima import Anima
    from backend.nn.flux import IntegratedFluxTransformer2DModel
    from backend.nn.lumina import NextDiT
    from backend.nn.krea import SingleStreamDiT
    from modules import script_callbacks

    diffusion = getattr(model, "diffusion_model", None)
    native_shape = (x.ndim == 4 and type(diffusion) in (Anima, IntegratedFluxTransformer2DModel, NextDiT)
                    or x.ndim == 5 and x.shape[2] == 1 and type(diffusion) in (Anima, SingleStreamDiT))
    return (type(model) is KModel and native_shape
            and not getattr(diffusion, "_multi_gpu_shard_devices", None)
            and not any(script_callbacks.callback_map.get(key) for key in
                        ("callbacks_cfg_denoiser", "callbacks_cfg_denoised", "callbacks_cfg_after_cfg")))


def _standard_condition_fields(fields):
    return (isinstance(fields, dict) and bool(fields)
            and fields.keys() <= {"c_crossattn", "y", "guidance"}
            and all(type(value) in (Condition, ConditionCrossAttn)
                    and type(value.cond) is torch.Tensor and value.cond.ndim > 0
                    for value in fields.values()))


def _unit_full_area(item, x):
    strength = item.get("strength", 1.0)
    if (not _standard_condition_fields(item.get("model_conds"))
            or item.keys() - {"cross_attn", "pooled_output", "model_conds", "strength", "area"}
            or not isinstance(strength, (int, float)) or strength != 1.0):
        return False
    area = item.get("area")
    # 5D full-frame path admits only implicit whole-latent areas.
    return area is None or (x.ndim == 4 and tuple(area) == (x.shape[2], x.shape[3], 0, 0))


def calc_cond_uncond_batch(model, cond, uncond, x_in, timestep, model_options, condition_cache=None, materialize_uncond=True):
    direct = (uncond is not None and len(cond) == len(uncond) == 1
              and _native_full_area_cfg(model, x_in, model_options, condition_cache)
              and _unit_full_area(cond[0], x_in) and _unit_full_area(uncond[0], x_in))
    from backend.single_gpu_fastpaths import single_gpu_flag
    lazy = (not direct and x_in.is_cuda and x_in.ndim == 4
            and type(x_in) is torch.Tensor and not torch.is_grad_enabled()
            and single_gpu_flag("remaining_experiments")
            and not torch.cuda.is_current_stream_capturing()
            and "model_function_wrapper" not in model_options
            and not model_options.get("transformer_options", {}).get("patches")
            and not model_options.get("transformer_options", {}).get("patches_replace"))
    if lazy:
        from backend.execution.stages.conditioning_accumulator import ConditioningAccumulator
        accumulators = [ConditioningAccumulator(x_in),
                        ConditioningAccumulator(x_in) if uncond is not None else None]
    out_cond = None if direct or lazy else torch.zeros_like(x_in)
    out_count = None if direct or lazy else torch.full_like(x_in, 1e-37)

    out_uncond = None if direct or lazy else (torch.zeros_like(x_in) if uncond is not None or materialize_uncond else None)
    out_uncond_count = torch.full_like(x_in, 1e-37) if uncond is not None and not direct and not lazy else None

    COND = 0
    UNCOND = 1

    stage_graph_ok = False
    if getattr(args, "experimental_resident_stage_graphs", False) and uncond is None and len(cond) == 1:
        from backend.execution.stages.native_stage_graph import graph_model_candidate
        from backend.memory.residency.resident_denoiser_graph import graph_scope_active
        stage_graph_ok = (condition_cache is not None and graph_scope_active()
                          and graph_model_candidate(model, x_in, model_options)
                          and _unit_full_area(cond[0], x_in))

    to_run = []
    area_kwargs = {"direct_full_area": True} if direct else ({"uniform_weights": True} if lazy else {})
    for x in cond:
        p = get_area_and_mult(x, x_in, timestep, condition_cache, **area_kwargs)
        if p is None:
            continue

        to_run += [(p, COND)]
    if uncond is not None:
        for x in uncond:
            p = get_area_and_mult(x, x_in, timestep, condition_cache, **area_kwargs)
            if p is None:
                continue

            to_run += [(p, UNCOND)]

    while len(to_run) > 0:
        first = to_run[0]
        first_shape = first[0][0].shape
        to_batch_temp = [0]
        for x in range(1, len(to_run)):
            if can_concat_cond(to_run[x][0], first[0]):
                to_batch_temp += [x]

        to_batch_temp.reverse()
        to_batch = to_batch_temp[:1]

        if memory_management.signal_empty_cache:
            memory_management.soft_empty_cache(force=False)

        free_memory = memory_management.get_free_memory(x_in.device)

        if (not args.disable_gpu_warning) and x_in.device.type == "cuda":
            free_memory_mb = free_memory / (1024.0 * 1024.0)
            safe_memory_mb = 1536.0
            if free_memory_mb < safe_memory_mb:
                logger = memory_management.logger

                logger.warning("The current free memory for GPU is {:.2f} MB".format(free_memory_mb))
                logger.warning("This number is lower than the safe threshold ; This may cause extreme slow performance")
                logger.warning('You can add "--reserve-vram 2" to keep a larger headroom')
                logger.warning('You can also (not recommended) add "--disable-gpu-warning" to remove this warning')

        # The old admission check saw eagerly allocated full accumulators
        # and weights. Lazy allocation must not turn their temporarily free
        # bytes into permission to enlarge a denoiser/CFG batch.
        admission_free = free_memory
        if lazy:
            deferred = sum(acc.deferred_bytes() for acc in accumulators if acc is not None)
            if uncond is None and materialize_uncond:
                deferred += x_in.numel() * x_in.element_size()
            deferred += sum(max(0, item.input_x.numel() - item.mult.numel()) * item.mult.element_size()
                            for item, _ in to_run if item.mult is not None and item.mult.numel() == 1)
            admission_free = max(0, free_memory - deferred)

        for i in range(1, len(to_batch_temp) + 1):
            batch_amount = to_batch_temp[: len(to_batch_temp) // i]
            input_shape = [len(batch_amount) * first_shape[0]] + list(first_shape)[1:]
            if model.memory_required(input_shape) < admission_free:
                to_batch = batch_amount
                break

        input_x = []
        mult = []
        c = []
        cond_or_uncond = []
        area = []
        control = None
        patches = None
        condition_parts = []
        condition_parts_valid = condition_cache is not None and condition_cache_allowed(model_options)
        for x in to_batch:
            o = to_run.pop(x)
            p = o[0]
            input_x.append(p.input_x)
            mult.append(p.mult)
            c.append(p.conditioning)
            area.append(p.area)
            cond_or_uncond.append(o[1])
            control = p.control
            patches = p.patches
            indices = p.batch_indices
            if indices is not None:
                if isinstance(indices, (list, tuple)) and all(isinstance(value, int) for value in indices):
                    indices = tuple(indices)
                else:
                    condition_parts_valid = False
            if p.condition_cache_key is None or p.control is not None or p.patches is not None:
                condition_parts_valid = False
            else:
                condition_parts.append((p.condition_cache_key, tuple(p.area), indices, o[1]))

        batch_chunks = len(cond_or_uncond)
        input_x = torch.cat(input_x)
        batch_indices = first[0].batch_indices
        batch_timestep = timestep if batch_indices is None else repeat_to_batch_size(timestep, x_in.shape[0])[batch_indices]
        timestep_ = torch.cat([batch_timestep] * batch_chunks)

        transformer_options = {}
        if "transformer_options" in model_options:
            transformer_options = model_options["transformer_options"].copy()

        if patches is not None:
            if "patches" in transformer_options:
                cur_patches = transformer_options["patches"].copy()
                for p in patches:
                    if p in cur_patches:
                        cur_patches[p] = cur_patches[p] + patches[p]
                    else:
                        cur_patches[p] = patches[p]
            else:
                transformer_options["patches"] = patches

        transformer_options["cond_or_uncond"] = cond_or_uncond[:]
        transformer_options["sigmas"] = batch_timestep

        transformer_options["cond_mark"] = compute_cond_mark(cond_or_uncond=cond_or_uncond, sigmas=batch_timestep)
        transformer_options["cond_indices"], transformer_options["uncond_indices"] = compute_cond_indices(cond_or_uncond=cond_or_uncond, sigmas=batch_timestep)

        krea_condition_key = None
        if condition_parts_valid and condition_parts:
            candidate = (id(model), getattr(model, "patches_uuid", None), tuple(condition_parts))
            try:
                hash(candidate)
                krea_condition_key = candidate
            except TypeError:
                pass

        c = _assembled_native_conditions(c, model, x_in, model_options, condition_cache, krea_condition_key)
        c["transformer_options"] = transformer_options
        batch_context = contextlib.nullcontext() if batch_indices is None else conditioning_batch(control, batch_indices, x_in.shape[0])
        with batch_context:
            if control is not None:
                p = control
                while p is not None:
                    p.transformer_options = transformer_options
                    p = p.previous_controlnet
                control_cond = c.copy()  # get_control may change items in this dict, so we need to copy it
                c["control"] = control.get_control(input_x, timestep_, control_cond, len(cond_or_uncond))
                c["control_model"] = control

            if getattr(getattr(model, "diffusion_model", None), "_multi_gpu_shard_devices", None):
                sources = [model_options.get("transformer_options", {})]
                if patches is not None:
                    sources.append({"patches": patches})
                transformer_options["_multi_gpu_patch_sources"] = sources

            if "model_function_wrapper" in model_options:
                output = model_options["model_function_wrapper"](model.apply_model, {"input": input_x, "timestep": timestep_, "c": c, "cond_or_uncond": cond_or_uncond}).chunk(batch_chunks)
            else:
                stage_graph_scope = contextlib.nullcontext()
                if stage_graph_ok and krea_condition_key is not None and batch_chunks == 1 and control is None and patches is None:
                    from backend.memory.residency.resident_denoiser_graph import graph_candidate
                    stage_graph_scope = graph_candidate(True)
                with krea_text_fusion_condition(krea_condition_key), invariant_condition(krea_condition_key), stage_graph_scope:
                    output = model.apply_model(input_x, timestep_, **c).chunk(batch_chunks)
        del input_x

        if direct:
            for index, kind in enumerate(cond_or_uncond):
                prediction = output[index].to(dtype=x_in.dtype)
                if kind == COND:
                    out_cond = prediction
                else:
                    out_uncond = prediction
            del output
            continue

        if lazy:
            for o in range(batch_chunks):
                accumulators[cond_or_uncond[o]].add(output[o], mult[o], area[o], batch_indices)
            del output, mult
            continue

        rows = slice(None) if batch_indices is None else batch_indices
        for o in range(batch_chunks):
            if cond_or_uncond[o] == COND:
                out_cond[rows, :, area[o][2] : area[o][0] + area[o][2], area[o][3] : area[o][1] + area[o][3]] += output[o] * mult[o]
                out_count[rows, :, area[o][2] : area[o][0] + area[o][2], area[o][3] : area[o][1] + area[o][3]] += mult[o]
            else:
                out_uncond[rows, :, area[o][2] : area[o][0] + area[o][2], area[o][3] : area[o][1] + area[o][3]] += output[o] * mult[o]
                out_uncond_count[rows, :, area[o][2] : area[o][0] + area[o][2], area[o][3] : area[o][1] + area[o][3]] += mult[o]
        del mult, output

    if direct:
        return out_cond, out_uncond
    if lazy:
        out_cond = accumulators[0].finish()
        out_uncond = (accumulators[1].finish() if uncond is not None
                      else torch.zeros_like(x_in) if materialize_uncond else None)
        return out_cond, out_uncond
    out_cond /= out_count
    del out_count
    if out_uncond_count is not None:
        out_uncond /= out_uncond_count
    del out_uncond_count
    return out_cond, out_uncond


def single_condition_fast_path_eligible(model, cond, x, model_options, condition_cache):
    if condition_cache is None or len(cond) != 1 or not condition_cache_allowed(model_options):
        return False
    if x.ndim != 4:
        return _native_full_area_cfg(model, x, model_options, condition_cache) and _unit_full_area(cond[0], x)
    if model_options.get("model_function_wrapper"):
        return False
    if getattr(getattr(model, "diffusion_model", None), "_multi_gpu_shard_devices", None):
        return False

    item = cond[0]
    if not isinstance(item.get("model_conds"), dict):
        return False
    if any(key in item for key in ("mask", "mask_strength", "batch_indices", "timestep_start", "timestep_end", "control", "patches")):
        return False

    area = item.get("area")
    if area is not None and tuple(area) != (x.shape[2], x.shape[3], 0, 0):
        return False
    strength = item.get("strength", 1.0)
    return isinstance(strength, (int, float)) and math.isclose(strength, 1.0)


def calc_single_condition(model, cond, x, timestep, model_options, condition_cache=None):
    """Run a single full-image condition without CFG accumulation buffers."""
    item = cond[0]
    area = (x.shape[2], x.shape[3], 0, 0)
    conditioning = {
        name: value.process_cond(batch_size=x.shape[0], device=x.device, area=area, cache=condition_cache)
        for name, value in item["model_conds"].items()
    }
    reuse_condition = (_native_full_area_cfg(model, x, model_options, condition_cache)
                       and _standard_condition_fields(item["model_conds"])
                       and _standard_condition_fields(conditioning)
                       and cache_dependencies_safe(model.diffusion_model))
    if reuse_condition:
        # Do not expose a reused conditioning tensor to extension hooks,
        # subclasses, or custom condition implementations.
        c = {name: value.cond for name, value in conditioning.items()}
    else:
        c = cond_cat([conditioning])
    transformer_options = model_options.get("transformer_options", {}).copy()
    transformer_options["cond_or_uncond"] = [0]
    transformer_options["sigmas"] = timestep
    transformer_options["cond_mark"] = torch.zeros_like(timestep)
    transformer_options["cond_indices"] = list(range(timestep.shape[0]))
    transformer_options["uncond_indices"] = []
    c["transformer_options"] = transformer_options
    keys = tuple((name, getattr(value, "cache_key", None)) for name, value in item["model_conds"].items())
    invariant_key = None
    if (condition_cache is not None and condition_cache_allowed(model_options)
            and keys and all(key is not None for _, key in keys)):
        candidate = (id(model), getattr(model, "patches_uuid", None), ((keys, area, None, 0),))
        try:
            hash(candidate)
            invariant_key = candidate
        except TypeError:
            pass
    # Krea has its own bounded sampling cache. Native CFG1 does not require
    # the separate opt-in invariant cache to use that existing text cache.
    krea_key = invariant_key if invariant_scope_active() or reuse_condition else None
    from backend.memory.residency.resident_denoiser_graph import graph_scope_active, graph_candidate
    graph_ok = (graph_scope_active() and _native_full_area_cfg(model, x, model_options, condition_cache)
                and _unit_full_area(item, x) and _standard_condition_fields(conditioning))
    if (not graph_ok and getattr(args, "experimental_resident_stage_graphs", False)
            and invariant_key is not None and graph_scope_active()):
        from backend.execution.stages.native_stage_graph import graph_model_candidate
        graph_ok = (graph_model_candidate(model, x, model_options)
                    and _unit_full_area(item, x) and _standard_condition_fields(conditioning))
    from backend.model_specific.anima.anima_schedule import native_schedule_model
    with (record_region("forge::single_condition_cfg1"), invariant_condition(invariant_key),
          krea_text_fusion_condition(krea_key), graph_candidate(graph_ok),
          native_schedule_model(model, timestep, x,
                                admitted = reuse_condition and _unit_full_area(item, x))):
        return model.apply_model(x, timestep, **c)


@contextlib.contextmanager
def conditioning_batch(control, indices, batch_size):
    saved = []
    out_of_memory = False

    def select(obj, key):
        value = getattr(obj, key)
        saved.append((obj, key, value))
        setattr(obj, key, repeat_to_batch_size(value, batch_size)[indices])

    try:
        refs = dynamic_args.ref_latents
        if any(ref.shape[0] > 1 for ref in refs):
            saved.append((dynamic_args, "ref_latents", refs))
            dynamic_args.ref_latents = [repeat_to_batch_size(ref, batch_size)[indices] for ref in refs]
            saved.append((dynamic_args, "moss_ref_kv", dynamic_args.get("moss_ref_kv")))
            dynamic_args.moss_ref_kv = None

        while control is not None:
            if isinstance(control.cond_hint_original, torch.Tensor) and control.cond_hint_original.shape[0] > 1:
                select(control, "cond_hint_original")
                for key in ("cond_hint", "control_input"):
                    if hasattr(control, key):
                        saved.append((control, key, getattr(control, key)))
                        setattr(control, key, None)
            mask = getattr(control, "advanced_mask_weighting", None)
            if isinstance(mask, torch.Tensor) and mask.shape[0] > 1:
                select(control, "advanced_mask_weighting")
            frames = getattr(control, "advanced_frame_weighting", None)
            if frames is not None and len(frames) == batch_size:
                saved.append((control, "advanced_frame_weighting", frames))
                control.advanced_frame_weighting = [frames[i] for i in indices]
            control = control.previous_controlnet

        yield
    except Exception as error:
        out_of_memory = memory_management.is_oom(error)
        raise
    finally:
        while saved:
            obj, key, value = saved.pop()
            # A batch-specific forward may have discarded the cache while
            # recovering from OOM. Do not revive the larger previous cache.
            setattr(obj, key, None if out_of_memory and obj is dynamic_args and key == "moss_ref_kv" else value)
            value = None


def sampling_function_inner(model, x, timestep, uncond, cond, cond_scale, model_options={}, seed=None, return_full=False, condition_cache=None, parallel_cfg=None, parallel_fallback=None):
    if any("batch_indices" in item for item in cond):
        edit_strength = x.new_zeros(x.shape[0])
        for item in cond:
            edit_strength[item.get("batch_indices", slice(None))] += item.get("strength", 1)
        edit_strength = edit_strength.reshape((-1,) + (1,) * (x.ndim - 1))
    else:
        edit_strength = sum((item["strength"] if "strength" in item else 1) for item in cond)

    if math.isclose(cond_scale, 1.0) and model_options.get("disable_cfg1_optimization", False) == False:
        uncond_ = None
    else:
        uncond_ = uncond

    for fn in model_options.get("sampler_pre_cfg_function", []):
        model, cond, uncond_, x, timestep, model_options = fn(model, cond, uncond_, x, timestep, model_options)

    use_context = getattr(dynamic_args.context_handler, "should_use_context", lambda *args: False)(x)
    direct_cond = (
        not return_full and cond_scale == 1.0 and not isinstance(edit_strength, torch.Tensor) and math.isclose(edit_strength, 1.0) and uncond_ is None
        and not use_context
        and not any(model_options.get(key) for key in (
            "disable_cfg1_optimization", "sampler_pre_cfg_function", "sampler_cfg_function", "sampler_post_cfg_function",
        ))
    )
    parallel_ready = (parallel_cfg is not None and not use_context and parallel_cfg.primary is model
                      and _parallel_inputs_eligible(parallel_cfg, cond, uncond_, model_options, x, timestep))
    if parallel_cfg is not None and not parallel_ready:
        # A modifier/context handler can change eligibility after outer
        # admission. Restore ordinary placement before the first prediction.
        if parallel_fallback is not None:
            parallel_fallback(x, cond, uncond_, cond_scale)
        parallel_cfg = None

    if use_context:
        cond_pred, uncond_pred = dynamic_args.context_handler.execute(calc_cond_uncond_batch, model, [cond, uncond_], x, timestep, model_options)
    elif parallel_ready:
        from backend.multi_gpu.parallel import ParallelBatch
        if direct_cond and isinstance(parallel_cfg, ParallelBatch):
            cond_pred = parallel_cfg.predict_cond(cond, uncond_, x, timestep, model_options)
            uncond_pred = None
        else:
            cond_pred, uncond_pred = parallel_cfg.predict(cond, uncond_, x, timestep, model_options)
    elif direct_cond and single_condition_fast_path_eligible(model, cond, x, model_options, condition_cache):
        cond_pred = calc_single_condition(model, cond, x, timestep, model_options, condition_cache)
        uncond_pred = None
    else:
        cond_pred, uncond_pred = calc_cond_uncond_batch(model, cond, uncond_, x, timestep, model_options, condition_cache, materialize_uncond=return_full or not direct_cond)

    if direct_cond:
        cfg_result = cond_pred
    elif "sampler_cfg_function" in model_options:
        args = {"cond": x - cond_pred, "uncond": x - uncond_pred, "cond_scale": cond_scale, "timestep": timestep, "input": x, "sigma": timestep, "cond_denoised": cond_pred, "uncond_denoised": uncond_pred, "model": model, "model_options": model_options}
        cfg_result = x - model_options["sampler_cfg_function"](args)
    elif isinstance(edit_strength, torch.Tensor) or not math.isclose(edit_strength, 1.0):
        cfg_result = uncond_pred + (cond_pred - uncond_pred) * cond_scale * edit_strength
    else:
        cfg_result = uncond_pred + (cond_pred - uncond_pred) * cond_scale

    for fn in model_options.get("sampler_post_cfg_function", []):
        args = {"denoised": cfg_result, "cond": cond, "uncond": uncond, "cond_scale": cond_scale, "model": model, "uncond_denoised": uncond_pred, "cond_denoised": cond_pred, "sigma": timestep, "model_options": model_options, "input": x}
        cfg_result = fn(args)

    if return_full:
        return cfg_result, cond_pred, uncond_pred

    return cfg_result


@sampling_step_scope
def sampling_function(self, denoiser_params, cond_scale, cond_composition, extra_model_options=None, condition_cache=None, cond_cache_key=None, uncond_cache_key=None, return_full=True):
    unet_patcher = self.inner_model.inner_model.forge_objects.unet
    model = unet_patcher.model
    control = unet_patcher.controlnet_linked_list
    extra_concat_condition = unet_patcher.extra_concat_condition
    x = denoiser_params.x
    timestep = denoiser_params.sigma
    uncond = compile_conditions(denoiser_params.text_uncond, cache_namespace=uncond_cache_key)
    cond = compile_weighted_conditions(denoiser_params.text_cond, cond_composition, cache_namespace=cond_cache_key)
    model_options = utils.join_dicts(unet_patcher.model_options, extra_model_options)
    if (not condition_cache_allowed(model_options) or unet_patcher.object_patches
            or unet_patcher.extra_model_patchers_during_sampling):
        condition_cache = None
    seed = self.p.seeds[0]

    if extra_concat_condition is not None:
        image_cond_in = extra_concat_condition
    else:
        image_cond_in = denoiser_params.image_cond

    if isinstance(image_cond_in, torch.Tensor) and self.inner_model.inner_model.is_inpaint:
        if image_cond_in.shape[0] == x.shape[0] and image_cond_in.shape[2] == x.shape[2] and image_cond_in.shape[3] == x.shape[3]:
            if uncond is not None:
                for i in range(len(uncond)):
                    uncond[i]["model_conds"]["c_concat"] = Condition(image_cond_in, cache_key=("image", id(image_cond_in)))
            for i in range(len(cond)):
                cond[i]["model_conds"]["c_concat"] = Condition(image_cond_in, cache_key=("image", id(image_cond_in)))

    if control is not None:
        for h in cond:
            h["control"] = control
        if uncond is not None:
            for h in uncond:
                h["control"] = control

    for modifier in model_options.get("conditioning_modifiers", []):
        model, x, timestep, uncond, cond, cond_scale, model_options, seed = modifier(model, x, timestep, uncond, cond, cond_scale, model_options, seed)

    parallel_cfg = getattr(unet_patcher, "_experimental_parallel_cfg", None)
    from backend.multi_gpu.parallel import ParallelBatch
    from backend.multi_gpu.workload import condition_token_bound

    from modules.generation.conditioning.lora_schedule import blocks_parallel
    scheduled = blocks_parallel()
    effective_uncond = (None if math.isclose(cond_scale, 1.0)
                        and not model_options.get("disable_cfg1_optimization", False) else uncond)
    batch_mode = (not scheduled and bool(getattr(unet_patcher, "_experimental_cfg_batch_mode", False))
                  and effective_uncond is None and cond_scale == 1.0 and _parallel_batch_callbacks_safe())
    can_parallel = (not scheduled and model is unet_patcher.model
                    and _parallel_cfg_patcher_eligible(unet_patcher)
                    and (batch_mode or (args.parallel_cfg is not None and effective_uncond is not None)))
    tokens = condition_token_bound(unet_patcher, cond, effective_uncond)
    plan_key = (tuple(x.shape), x.dtype, x.device, batch_mode, tokens)
    if parallel_cfg is not None:
        replica = getattr(unet_patcher, "_experimental_cfg_replica", None)
        valid = (can_parallel and _replica_revision_matches(replica, unet_patcher)
                 and parallel_cfg.primary is model and isinstance(parallel_cfg, ParallelBatch) == batch_mode
                 and _parallel_inputs_eligible(parallel_cfg, cond, effective_uncond, model_options, x, timestep))
        geometry_changed = getattr(unet_patcher, "_forge_replica_plan_key", None) != plan_key
        if not valid or geometry_changed:
            _release_parallel_cfg(unet_patcher)
            parallel_cfg = None
            replica = None
            if valid and geometry_changed:
                # No prediction has run for the new geometry. Replan rather
                # than spending a stale worker reserve on the changed inputs.
                _try_prepare_replica_group(unet_patcher, x, batch_mode,
                                           getattr(unet_patcher, "_forge_replica_selection", None),
                                           text_tokens=tokens)
    if can_parallel and parallel_cfg is None:
        parallel_cfg = _load_parallel_cfg(unet_patcher, cond, effective_uncond, model_options,
                                          x, batch_mode=batch_mode, timestep=timestep, text_tokens=tokens)
    if parallel_cfg is None:
        _restore_replica_fallback(unet_patcher, x, cond=cond,
                                  uncond=effective_uncond, cfg_scale=cond_scale)
    try:
        revision = (id(unet_patcher), unet_patcher.patches_uuid)
        from backend.execution.stages.cross_model_invariants import inactive_native_context
        context_inactive = inactive_native_context(getattr(model, "diffusion_model", None), x)
        invariant_revision_key = None
        ref_signature = None
        if dynamic_args.ref_latents:
            from backend.nn.flux import IntegratedFluxTransformer2DModel
            from backend.nn.krea import SingleStreamDiT
            from backend.nn.moss_image import MOSSImage
            diffusion_type = type(getattr(model, "diffusion_model", None))
            if ((diffusion_type is IntegratedFluxTransformer2DModel and single_gpu_flag("flux_reference_cache"))
                    or (diffusion_type is SingleStreamDiT and single_gpu_flag("krea_reference_cache"))
                    or (diffusion_type is MOSSImage and single_gpu_flag("experimental_memory_optimizations")
                        and dynamic_args.moss_reference_method not in ("index", "index_timestep_zero", None))):
                ref_signature = reference_signature(dynamic_args.ref_latents)
        # Scheduled online wrappers mutate strength without changing patches_uuid.
        # A cached projection/KV may depend on that strength even when its text
        # conditioning is identical. Adapter factor casts have separate stamps.
        if (not scheduled and feature_value(args, "invariant_cache_mib", 0) > 0 and condition_cache is not None
                and cond_cache_key is not None and (uncond is None or math.isclose(cond_scale, 1.0) or uncond_cache_key is not None)
                and parallel_cfg is None and control is None and extra_concat_condition is None
                and not unet_patcher.object_patches and not unet_patcher.extra_model_patchers_during_sampling
                and not getattr(unet_patcher, "weight_wrapper_patches", None)
                and set(model_options) <= {"transformer_options"}
                and not getattr(getattr(model, "diffusion_model", None), "_multi_gpu_shard_devices", None)
                and (not dynamic_args.ref_latents or ref_signature is not None) and context_inactive):
            from modules import script_callbacks
            from backend.nn.anima import Anima
            from backend.nn.flux import IntegratedFluxTransformer2DModel
            from backend.nn.krea import SingleStreamDiT
            from backend.nn.lumina import NextDiT
            diffusion = getattr(model, "diffusion_model", None)
            native = type(diffusion) in (Anima, IntegratedFluxTransformer2DModel, SingleStreamDiT, NextDiT)
            if not native and single_gpu_flag("remaining_experiments"):
                from backend.nn.wan import WanModel
                from backend.nn.qwen21 import QwenImage21Transformer2DModel
                from backend.nn.unet import IntegratedUNet2DConditionModel
                native = type(diffusion) in (WanModel, QwenImage21Transformer2DModel,
                                            IntegratedUNet2DConditionModel)
                if not native and single_gpu_flag("experimental_memory_optimizations"):
                    from backend.nn.chroma import IntegratedChromaTransformer2DModel
                    from backend.nn.qwen import QwenImageTransformer2DModel
                    from backend.nn.moss_image import MOSSImage
                    from backend.nn.pixeldit.pid import PidNet
                    native = type(diffusion) in (IntegratedChromaTransformer2DModel,
                                                QwenImageTransformer2DModel, MOSSImage, PidNet)
            packed_rope_only = False
            if (not native and single_gpu_flag("nunchaku_rope_cache")
                    and type(diffusion).__module__ == "backend.nn.svdq"):
                from backend.nn.svdq import nunchaku_rope_cache_safe
                packed_rope_only = nunchaku_rope_cache_safe(diffusion)
            if ((native or packed_rope_only)
                    and not any(script_callbacks.callback_map.get(key) for key in
                                ("callbacks_cfg_denoiser", "callbacks_cfg_denoised", "callbacks_cfg_after_cfg"))):
                invariant_revision_key = (revision, ref_signature) if ref_signature is not None else revision
        if (invariant_revision_key == revision and model is unet_patcher.model
                and parallel_cfg is None and control is None and extra_concat_condition is None
                and x.shape[0] == 1 and single_gpu_flag("experimental_memory_optimizations")):
            from backend.memory.pressure.native_pressure import evict_at_boundary
            evict_at_boundary(unet_patcher, x.device, revision)
        residency_capture = contextlib.nullcontext()
        lora_residency = getattr(unet_patcher, "_forge_lora_residency_revision", None) == unet_patcher.patches_uuid
        if (not scheduled and (single_gpu_flag("memory_safeguards") or getattr(args, "experimental_performance", False))
                and single_gpu_flag("adaptive_weight_residency") and x.device.type == "cuda"
                and not dynamic_args.ref_latents and not torch.is_grad_enabled()
                and not torch.is_autocast_enabled(x.device.type) and not torch.compiler.is_compiling()
                and getattr(model, "model_lowvram", False) and control is None and extra_concat_condition is None
                and (lora_residency or not unet_patcher.patches and not unet_patcher.weight_wrapper_patches)
                and not unet_patcher.force_cast_weights and not unet_patcher.object_patches
                and not unet_patcher.extra_model_patchers_during_sampling
                and (not unet_patcher.backup or lora_residency and unet_patcher.backup.keys() <= unet_patcher.patches.keys())
                and parallel_cfg is None and context_inactive
                and model_options.keys() <= {"transformer_options"}
                and model_options.get("transformer_options", {}).keys() <= {
                    "cond_or_uncond", "sigmas", "cond_mark", "cond_indices", "uncond_indices", "sampling_sigmas"}):
            from backend.modules.k_model import KModel
            from backend.performance import profiler_enabled
            from backend.memory.residency.runtime_residency import capture_residency
            from backend.execution.stages.stage_architectures import residency_prefixes
            from modules import script_callbacks
            from modules.runtime.memory.memory_admission import sampling_callbacks_safe
            from modules.paths_internal import extensions_builtin_dir
            if (type(model) is KModel and not getattr(model.diffusion_model, "_multi_gpu_shard_devices", None)
                    and not profiler_enabled() and not torch.cuda.is_current_stream_capturing()
                    and sampling_callbacks_safe(script_callbacks.callback_map,
                                ("callbacks_cfg_denoiser", "callbacks_cfg_denoised", "callbacks_cfg_after_cfg"),
                                extensions_builtin_dir)
                    and cache_dependencies_safe(model.diffusion_model)):
                prefixes = residency_prefixes(model.diffusion_model)
                if prefixes:
                    residency_capture = capture_residency(model.diffusion_model, x.device, unet_patcher.patches_uuid, prefixes)
        with krea_text_fusion_revision(revision), invariant_revision(invariant_revision_key), residency_capture:
            return sampling_function_inner(
                model, x, timestep, uncond, cond, cond_scale, model_options, seed,
                return_full=return_full, condition_cache=condition_cache, parallel_cfg=parallel_cfg,
                parallel_fallback=lambda latents, c, u, scale: _restore_replica_fallback(
                    unet_patcher, latents, cond=c, uncond=u, cfg_scale=scale))
    except BaseException as error:
        if fatal_cuda_error(error):
            # A poisoned CUDA context cannot authorize another placement.
            raise
        from backend.memory.transfer.prefetch_runtime import reset_sampling_prefetch
        reset_sampling_prefetch()
        clear_current_krea_cache()
        clear_invariants()
        _release_parallel_cfg(unet_patcher)
        if parallel_cfg is not None and isinstance(error, Exception) and memory_management.is_oom(error):
            try:
                memory_management.free_memory(float("inf"), unet_patcher.load_device)
            except Exception:
                memory_management.logger.exception("Failed to release the primary model after parallel CFG OOM")
        raise


def _release_parallel_cfg(unet, preserve_cpu=False):
    global _parallel_cfg_cache
    adapter = getattr(unet, "_experimental_parallel_cfg", None)
    if adapter is not None:
        adapter.close()
        unet._experimental_parallel_cfg = None
    replicas = getattr(unet, "_experimental_cfg_replica", None)
    if replicas is None:
        unet._forge_replica_counts = ()
        unet._forge_replica_plan_key = None
        return
    group = _replicas(replicas)
    unet._forge_replica_counts = ()
    unet._forge_replica_plan_key = None
    reusable = preserve_cpu and adapter is not None and _replica_revision_matches(replicas, unet)
    if (reusable and args.parallel_cfg_keep_resident
            and all(any(loaded.model is replica for loaded in memory_management.current_loaded_models) for replica in group)
            and _discard_parallel_cfg_cache()):
        unet._experimental_cfg_replica = None
        unet._experimental_cfg_needs_rollback = False
        _parallel_cfg_cache = (weakref.ref(unet.model, _clear_parallel_cfg_cache), replicas)
        return
    failed = _unload_replica_group(replicas, rollback=bool(getattr(unet, "_experimental_cfg_loading", False)
                                                         or getattr(unet, "_experimental_cfg_needs_rollback", False)))
    unet._experimental_cfg_replica = failed
    unet._experimental_cfg_needs_rollback = failed is not None
    if failed is None and reusable and _discard_parallel_cfg_cache():
        _parallel_cfg_cache = (weakref.ref(unet.model, _clear_parallel_cfg_cache), replicas)


def _auto_sharded_fallback(unet):
    """Create or reuse a sharded patcher for an automatic replica placement."""
    from backend.patcher.unet import UnetPatcher
    from backend.multi_gpu.patcher import ShardedModelPatcher

    model = getattr(unet, "model", None)
    diffusion = getattr(model, "diffusion_model", None)
    mode = getattr(diffusion, "_forge_auto_multi_gpu_mode", None)
    if (type(unet) is not UnetPatcher or mode not in ("replicas", "sharding")
            or args.multi_gpu_devices is None or not _parallel_cfg_patcher_eligible(unet)
            or getattr(unet, "_experimental_cfg_needs_rollback", False)):
        return None
    if not _discard_parallel_cfg_cache():
        raise RuntimeError("Could not release cached replicas before automatic sharding")
    previous = getattr(model, "_forge_auto_sharded_fallback", None)
    wrappers_match = (previous is not None and previous.weight_wrapper_patches.keys() == unet.weight_wrapper_patches.keys()
                      and all(len(previous.weight_wrapper_patches[key]) == len(values)
                              and all(old is new for old, new in zip(previous.weight_wrapper_patches[key], values))
                              for key, values in unet.weight_wrapper_patches.items()))
    if (previous is not None and previous.patches_uuid == unet.patches_uuid
            and previous.force_cast_weights == unet.force_cast_weights and wrappers_match):
        previous.model_options = utils.deepcopy_(unet.model_options)
        previous.extra_preserved_memory_during_sampling = unet.extra_preserved_memory_during_sampling
        return previous
    # A source may be tracked by a different clone of this patcher. Restore its
    # original weights before handing ownership to the sharded patcher.
    for loaded in list(memory_management.current_loaded_models):
        owner = loaded.model
        if owner is not None and owner.model is model:
            if not loaded.model_unload():
                return None
            memory_management.current_loaded_models.remove(loaded)
            unet.current_device = unet.offload_device
    try:
        fallback = ShardedModelPatcher(model, unet.load_device, unet.offload_device, unet.model_size(),
                                       current_device = unet.current_device, weight_inplace_update=unet.weight_inplace_update)
    except (ValueError, RuntimeError) as error:
        if fatal_cuda_error(error):
            raise
        memory_management.logger.exception("Could not prepare the automatic sharded fallback")
        return None
    fallback.patches = {key: value[:] for key, value in unet.patches.items()}
    fallback.weight_wrapper_patches = {key: value[:] for key, value in unet.weight_wrapper_patches.items()}
    fallback.patches_uuid = unet.patches_uuid
    fallback.model_options = utils.deepcopy_(unet.model_options)
    fallback.force_cast_weights = unet.force_cast_weights
    fallback.controlnet_linked_list = unet.controlnet_linked_list
    fallback.extra_preserved_memory_during_sampling = unet.extra_preserved_memory_during_sampling
    fallback.extra_model_patchers_during_sampling = unet.extra_model_patchers_during_sampling.copy()
    fallback.extra_concat_condition = unet.extra_concat_condition
    model._forge_auto_sharded_fallback = fallback
    memory_management.logger.info("Using automatic model sharding after replica setup failed")
    return fallback


def _load_auto_sharded_fallback(unet, fallback, memory_required, minimum_memory_required=None, *, strict_fallback=False):
    """Load shards or restore the ordinary patcher if sharding cannot fit."""
    try:
        memory_management.load_models_gpu([fallback], memory_required=memory_required,
                                          minimum_memory_required = minimum_memory_required)
        if not getattr(unet.model, "_multi_gpu_shard", None):
            raise RuntimeError("The sharded model was not loaded")
        return True
    except Exception as error:
        from backend.memory.recovery.memory_errors import fatal_cuda_error
        if fatal_cuda_error(error):
            raise
        memory_management.logger.exception("Automatic sharding failed; restoring the normal model")
        tracked = False
        for loaded in list(memory_management.current_loaded_models):
            if loaded.model is fallback:
                tracked = True
                if not loaded.model_unload():
                    raise RuntimeError("Could not unload the failed sharded fallback")
                memory_management.current_loaded_models.remove(loaded)
        if not tracked:
            fallback.detach()
        unet.model._forge_auto_sharded_fallback = None
        with component_scope(unet.load_device, "denoiser"):
            memory_management.load_models_gpu([unet], memory_required=memory_required,
                                              minimum_memory_required=minimum_memory_required,
                                              strict_minimum_memory=strict_fallback)
        return False


def _auto_single_device_fallback(unet):
    """Use the normal offloading patcher when automatic sharding cannot fit."""
    from backend.multi_gpu.patcher import ShardedModelPatcher
    from backend.patcher.unet import UnetPatcher

    model = getattr(unet, "model", None)
    diffusion = getattr(model, "diffusion_model", None)
    if not isinstance(unet, ShardedModelPatcher) or getattr(diffusion, "_forge_auto_multi_gpu_mode", None) != "sharding":
        return None
    previous = getattr(model, "_forge_auto_single_fallback", None)
    wrappers_match = (previous is not None and previous.weight_wrapper_patches.keys() == unet.weight_wrapper_patches.keys()
                      and all(len(previous.weight_wrapper_patches[key]) == len(values)
                              and all(old is new for old, new in zip(previous.weight_wrapper_patches[key], values))
                              for key, values in unet.weight_wrapper_patches.items()))
    objects_match = (previous is not None and previous.object_patches.keys() == unet.object_patches.keys()
                     and all(previous.object_patches[key] is value for key, value in unet.object_patches.items()))
    if (previous is not None and previous.patches_uuid == unet.patches_uuid
            and previous.force_cast_weights == unet.force_cast_weights and wrappers_match
            and objects_match):
        previous.model_options = utils.deepcopy_(unet.model_options)
        return previous

    tracked = False
    for loaded in list(memory_management.current_loaded_models):
        owner = loaded.model
        if owner is not None and owner.model is model:
            tracked = True
            if not loaded.model_unload():
                raise RuntimeError("Could not unload the model before single-device fallback")
            memory_management.current_loaded_models.remove(loaded)
    if not tracked and (getattr(model, "_multi_gpu_shard", None) or unet.loaded_size()):
        unet.detach()

    fallback = UnetPatcher(model, unet.load_device, unet.offload_device, unet.model_size(),
                           current_device = unet.offload_device, weight_inplace_update=unet.weight_inplace_update)
    fallback.patches = {key: value[:] for key, value in unet.patches.items()}
    fallback.weight_wrapper_patches = {key: value[:] for key, value in unet.weight_wrapper_patches.items()}
    fallback.patches_uuid = unet.patches_uuid
    fallback.model_options = utils.deepcopy_(unet.model_options)
    fallback.object_patches = unet.object_patches.copy()
    fallback.force_cast_weights = unet.force_cast_weights
    fallback.controlnet_linked_list = unet.controlnet_linked_list
    fallback.extra_preserved_memory_during_sampling = unet.extra_preserved_memory_during_sampling
    fallback.extra_model_patchers_during_sampling = unet.extra_model_patchers_during_sampling.copy()
    fallback.extra_concat_condition = unet.extra_concat_condition
    model._forge_auto_single_fallback = fallback
    return fallback


def _retire_automatic_shard(unet):
    """Release the tracked sharded owner before changing placement modes."""
    model = unet.model
    fallback = getattr(model, "_forge_auto_sharded_fallback", None)
    if fallback is None:
        if getattr(model, "_multi_gpu_shard", None):
            raise RuntimeError("Cannot replace an unowned sharded model")
        return
    tracked = False
    for loaded in list(memory_management.current_loaded_models):
        owner = loaded.model
        if owner is not None and owner.model is model and hasattr(owner, "shard_devices"):
            tracked = True
            for device in owner.resident_devices():
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
            if not loaded.model_unload():
                raise RuntimeError("Could not release the automatic sharded owner")
            memory_management.current_loaded_models.remove(loaded)
    if not tracked and getattr(model, "_multi_gpu_shard", None):
        for device in fallback.resident_devices():
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        fallback.detach()
    if getattr(model, "_multi_gpu_shard", None):
        raise RuntimeError("Automatic shard cleanup did not complete")
    if tracked or not unet.loaded_size():
        unet.current_device = unet.offload_device
    model._forge_auto_sharded_fallback = None


def _prepare_replica_group(unet, x, batch_mode, selection, *, max_workers=None, text_tokens=None):
    """Select, release incompatible ownership, replan, then create replicas."""
    global _parallel_cfg_cache
    from backend.patcher.unet import UnetPatcher
    from backend.multi_gpu.replicas import UnsupportedReplica, clone_unet_patcher
    from backend.multi_gpu.workload import plan_live_workers
    if (selection is None or type(unet) is not UnetPatcher
            or not _parallel_cfg_patcher_eligible(unet)):
        raise UnsupportedReplica("The request does not support independent replica ownership")
    if getattr(unet, "_experimental_cfg_needs_rollback", False):
        raise RuntimeError("Previous replica rollback is incomplete")
    devices = selected_cuda_devices(unet.load_device, selection)
    if len(devices) < 2:
        raise UnsupportedReplica("Distinct available CUDA devices are required")
    cached = _parallel_cfg_cache
    matching = (cached is not None and cached[0]() is unet.model
                and _replica_revision_matches(cached[1], unet))
    if cached is not None and not matching:
        if not _discard_parallel_cfg_cache():
            raise RuntimeError("Could not release incompatible cached replicas")
        cached = None

    def plan(warm=(), reclaim_shards=False):
        return plan_live_workers(unet, devices, x, batch_mode, warm,
                                 max_workers=max_workers, text_tokens=text_tokens,
                                 reclaim_shards=reclaim_shards)

    if getattr(unet.model, "_forge_auto_sharded_fallback", None) is not None:
        # Keep a working shard placement when even reclaiming its resident
        # weights would not make a viable replica group. Otherwise detach
        # the old owner and repeat admission against actual free memory.
        if not plan(reclaim_shards=True)[0]:
            raise UnsupportedReplica("The current workload still requires automatic sharding")
        _retire_automatic_shard(unet)

    group, counts = plan(_replicas(cached[1]) if cached is not None else ())
    reusable = bool(cached is not None and group and _replica_devices(cached[1]) == group[1:])
    if cached is not None and not reusable:
        # The first estimate may credit warm weights or host copies. Never
        # spend those credits for a replacement group. Release and replan.
        if not _discard_parallel_cfg_cache():
            raise RuntimeError("Could not release the previous replica group")
        cached = None
        import gc
        gc.collect()
        group, counts = plan()
    if not group:
        raise UnsupportedReplica("No feasible replica subset for the current workload")

    if reusable:
        _parallel_cfg_cache = None
        unet._experimental_cfg_replica = cached[1]
        memory_management.logger.info("Reusing cached parallel replicas on %s", group[1:])
    else:
        # Offload all clones of the source before CPU-first copying.
        if unet.offload_device.type != "cpu":
            raise UnsupportedReplica("Replica copying requires CPU model offloading")
        for loaded in list(memory_management.current_loaded_models):
            owner = loaded.model
            if owner is not None and owner.model is unet.model:
                if not loaded.model_unload():
                    raise UnsupportedReplica("The source model could not be fully offloaded")
                memory_management.current_loaded_models.remove(loaded)
                unet.current_device = unet.offload_device
        # An initial checkpoint can own GPU tensors before entering the
        # registry. Offload that native owner too, then take a cold snapshot.
        if unet.loaded_size() or any(t.device.type != "cpu"
                                     for t in (*unet.model.parameters(), *unet.model.buffers())):
            unet.detach()
            unet.current_device = unet.offload_device
        group, counts = plan()
        if not group:
            raise UnsupportedReplica("No replica group fits after source offload")
        created = []
        try:
            for device in group[1:]:
                created.append(clone_unet_patcher(unet, device))
        except BaseException as error:
            if fatal_cuda_error(error):
                raise
            unet._experimental_cfg_replica = _unload_replica_group(_replica_value(created), rollback=True)
            unet._experimental_cfg_needs_rollback = unet._experimental_cfg_replica is not None
            if unet._experimental_cfg_needs_rollback:
                raise RuntimeError("Replica creation rollback is incomplete") from error
            if isinstance(error, UnsupportedReplica):
                error._forge_max_replica_workers = len(group) - 1
                from traceback import clear_frames
                clear_frames(error.__traceback__)
            raise
        unet._experimental_cfg_replica = _replica_value(created)
    unet._forge_replica_selection = selection
    unet._forge_replica_counts = counts
    memory_management.logger.info("Parallel %s selected %s for worker batch sizes %s",
                                  "batch" if batch_mode else "CFG", group, counts)
    return True


def _try_prepare_replica_group(unet, x, batch_mode, selection, **kwargs):
    from backend.multi_gpu.replicas import UnsupportedReplica
    while True:
        smaller = None
        try:
            return _prepare_replica_group(unet, x, batch_mode, selection, **kwargs)
        except UnsupportedReplica as error:
            if fatal_cuda_error(error):
                raise
            memory_management.logger.info("Parallel %s unavailable: %s", "batch" if batch_mode else "CFG", error)
            smaller = getattr(error, "_forge_max_replica_workers", None)
        if smaller is None or smaller < 2:
            return False
        limit = kwargs.get("max_workers")
        if limit is not None and smaller >= limit:
            return False
        kwargs["max_workers"] = smaller
        import gc
        gc.collect()


def _restore_replica_fallback(unet, x, *, try_sharding=False, cond=None, uncond=None, cfg_scale=None):
    """Restore a complete ordinary workspace before any non-replica forward."""
    full = getattr(unet, "_forge_replica_full_reserve", None)
    if full is None and not try_sharding and getattr(unet, "_experimental_cfg_replica", None) is None:
        return
    _release_parallel_cfg(unet)
    if getattr(unet, "_experimental_cfg_replica", None) is not None:
        raise RuntimeError("Cannot resume ordinary sampling while replica cleanup is incomplete")
    from backend.multi_gpu.workload import condition_token_bound, inference_workspace
    from backend.model_specific.krea.krea_batch_policy import batch_guard
    shape = list(x.shape)
    if shared.batch_cond_uncond and (uncond is not None or cfg_scale is None
                                     or not math.isclose(cfg_scale, 1.0)):
        shape[0] *= 2
    with component_scope(unet.load_device, "denoiser"):
        needed, guarded, live = inference_workspace(unet, shape, unet.load_device,
                                                    condition_token_bound(unet, cond, uncond))
    additional = unet.extra_preserved_memory_during_sampling
    models = list(unet.extra_model_patchers_during_sampling)
    if unet.controlnet_linked_list is not None:
        additional += unet.controlnet_linked_list.inference_memory_requirements(unet.model_dtype())
        models.extend(unet.controlnet_linked_list.get_models())
    if unet.has_online_lora():
        additional += utils.nested_compute_size(
            unet.weight_wrapper_patches, element_size=utils.dtype_to_element_size(unet.model.computation_dtype))
    floor = needed if guarded else max(live, needed // 2)
    old = full or (0, 0)
    full = (max(old[0], needed + additional), max(old[1], floor + additional))
    if try_sharding:
        fallback = _auto_sharded_fallback(unet)
        if fallback is not None:
            _load_auto_sharded_fallback(unet, fallback, *full, strict_fallback=True)
            unet._forge_replica_full_reserve = None
            return
    if getattr(unet.model, "_forge_auto_sharded_fallback", None) is not None:
        _retire_automatic_shard(unet)
    if not getattr(unet.model, "_multi_gpu_shard", None):
        with component_scope(unet.load_device, "denoiser"), batch_guard(guarded, mode="strict"):
            memory_management.load_models_gpu([unet, *models], memory_required=full[0],
                                              minimum_memory_required=full[1], strict_minimum_memory=True)
    unet._forge_replica_full_reserve = None


def _parallel_inputs_eligible(adapter, cond, uncond, options, x, timestep):
    from backend.multi_gpu.parallel import ParallelBatch
    return (x.device == adapter.devices[0] and timestep.ndim > 0
            and timestep.shape[0] in (1, x.shape[0])
            and len(adapter.devices) <= x.shape[0] * (1 if isinstance(adapter, ParallelBatch) else 2)
            and adapter.eligible(cond, uncond, options, x))


def _load_parallel_cfg(unet, cond, uncond, model_options, x, batch_mode=False, *, timestep=None, text_tokens=None):
    from backend.multi_gpu.parallel import ParallelBatch, ParallelCFG
    from backend.multi_gpu.nd_parallel import MultiDeviceBatch, MultiDeviceCFG
    from backend.multi_gpu.replicas import UnsupportedReplica
    from backend.multi_gpu.selection import worker_counts
    from backend.multi_gpu.workload import missing_weights, worker_workspace, worker_reserve

    value = getattr(unet, "_experimental_cfg_replica", None)
    if value is None or getattr(unet, "_experimental_cfg_needs_rollback", False):
        return None
    if not _replica_revision_matches(value, unet) or not _parallel_cfg_patcher_eligible(unet):
        return None
    selection = getattr(unet, "_forge_replica_selection", None)

    def free_bytes(device):
        try:
            return memory_management.get_free_memory(device)
        except (RuntimeError, ValueError, AssertionError) as error:
            if fatal_cuda_error(error):
                raise
            raise UnsupportedReplica(f"Could not check free memory on {device}") from error

    while value is not None:
        replicas = _replicas(value)
        count = 1 + len(replicas)
        multiple = count > 2
        adapter_type = (MultiDeviceBatch if batch_mode else MultiDeviceCFG) if multiple else (ParallelBatch if batch_mode else ParallelCFG)
        devices = (unet.load_device, *_replica_devices(value))
        eligible = (x.device == devices[0]
                    and (timestep is None or timestep.ndim > 0 and timestep.shape[0] in (1, x.shape[0]))
                    and adapter_type.eligible(cond, uncond, model_options, x))
        if not eligible:
            # Two-way CFG accepts some full-batch conditions that cannot be
            # sliced for N-way CFG. It is safe to try that smaller geometry.
            if not (multiple and not batch_mode and ParallelCFG.eligible(cond, uncond, model_options, x)):
                return None
        retry = False
        try:
            if not eligible or count > x.shape[0] * (1 if batch_mode else 2):
                raise UnsupportedReplica("Worker geometry is no longer eligible")
            counts = worker_counts(x.shape[0], count, batch_mode)
            group = (unet, *replicas)
            workspaces = {d: worker_workspace(unet, x, n, i == 0, batch_mode, d, text_tokens)
                          for i, (d, n) in enumerate(zip(devices, counts))}
            for i, (owner, device, n) in enumerate(zip(group, devices, counts)):
                required = 1.1 * missing_weights(owner) + worker_reserve(
                    unet, x, n, i == 0, batch_mode, device, text_tokens)
                if free_bytes(device) < required:
                    raise UnsupportedReplica(f"Replica workspace no longer fits on {device}")
            unet._experimental_cfg_loading = True
            with component_scope(unet.load_device, "denoiser", "replica"):
                memory_management.load_models_gpu(list(group), force_full_load=True,
                                                  memory_required_by_device=workspaces)
            if any(owner.model.model_lowvram or owner.loaded_size() < owner.model_size() for owner in group):
                raise UnsupportedReplica("A replica is not fully resident")
            if any(free_bytes(d) <
                   worker_reserve(unet, x, n, i == 0, batch_mode, d, text_tokens)
                   for i, (d, n) in enumerate(zip(devices, counts))):
                raise UnsupportedReplica("Replica workspace was consumed during placement")
            kwargs = {}
            if batch_mode:
                split_cache = None
                if args.parallel_batch_adaptive:
                    from backend.multi_gpu.batch_split_cache import BatchSplitCache
                    owner = replicas[0]
                    revision = (unet.patches_uuid, tuple(map(str, devices)))
                    if getattr(owner, "_batch_split_revision", None) != revision:
                        owner._batch_split_cache = BatchSplitCache()
                        owner._batch_split_revision = revision
                    split_cache = owner._batch_split_cache
                kwargs = dict(adaptive=args.parallel_batch_adaptive, split_cache=split_cache,
                              reserve_for_count=lambda n, primary, latents, device:
                                  worker_reserve(unet, latents, n, primary, True, device, text_tokens))
            adapter = (adapter_type((unet.model, *(r.model for r in replicas)), devices, **kwargs)
                       if multiple else adapter_type(unet.model, replicas[0].model, devices, **kwargs))
            unet._experimental_parallel_cfg = adapter
            unet._forge_replica_counts = counts
            unet._forge_replica_plan_key = (tuple(x.shape), x.dtype, x.device, batch_mode, text_tokens)
            memory_management.logger.info("Parallel worker memory plan: %s", tuple(
                (str(d), n, round(workspaces[d] / 1024**2)) for d, n in zip(devices, counts)))
            return adapter
        except BaseException as error:
            if fatal_cuda_error(error):
                raise
            if not (isinstance(error, UnsupportedReplica) or is_device_allocation_oom(error, unet.load_device)):
                _release_parallel_cfg(unet)
                raise
            memory_management.logger.info("Parallel placement declined: %s; checking smaller groups", error)
            # Release traceback-owned scratch before retrying placement.
            from traceback import clear_frames
            clear_frames(error.__traceback__)
            retry = True
        finally:
            unet._experimental_cfg_loading = False
        if retry:
            # This includes partially placed but untracked replicas.
            unet._experimental_cfg_loading = True
            try:
                _release_parallel_cfg(unet)
            finally:
                unet._experimental_cfg_loading = False
            if getattr(unet, "_experimental_cfg_replica", None) is not None:
                raise RuntimeError("Replica placement rollback is incomplete")
            # Do not let this frame keep the previous CPU copies alive.
            value = replicas = group = owner = None
            import gc
            gc.collect()
            memory_management.soft_empty_cache(force=True)
            if count > 2 and _try_prepare_replica_group(
                    unet, x, batch_mode, selection, max_workers=count - 1, text_tokens=text_tokens):
                value = unet._experimental_cfg_replica
                continue
            break
    _restore_replica_fallback(unet, x, try_sharding=True, cond=cond, uncond=uncond,
                              cfg_scale=1.0 if batch_mode else None)
    return None


from backend.performance.preparation_timing import timed as _preparation_timed


@sampling_prepare_scope
@_preparation_timed("request/sampler placement")
def sampling_prepare(unet: "UnetPatcher", x: torch.Tensor, cfg_scale=None, cfg1_single_condition=False):
    global _parallel_cfg_cache
    from backend.memory.transfer.prefetch_runtime import reset_sampling_prefetch
    reset_sampling_prefetch()
    _release_parallel_cfg(unet)
    unet._forge_replica_full_reserve = None
    unet._forge_replica_counts = ()
    unet._forge_replica_selection = None
    unet._forge_replica_plan_key = None
    from modules.generation.conditioning.lora_schedule import blocks_parallel
    scheduled = blocks_parallel()
    batch_mode = (not scheduled and cfg1_single_condition and cfg_scale == 1.0 and x.shape[0] > 1 and args.parallel_batch is not None
                  and (args.parallel_cfg is None or args.parallel_cfg == args.parallel_batch)
                  and _parallel_batch_model_supported(unet)
                  and _parallel_batch_callbacks_safe())
    unet._experimental_cfg_batch_mode = batch_mode
    unet._experimental_batch_fallback_reported = False
    fallback = None
    diffusion = getattr(unet.model, "diffusion_model", None)
    auto_mode = getattr(diffusion, "_forge_auto_multi_gpu_mode", None)
    runtime_replicas = getattr(diffusion, "_forge_auto_runtime_replicas", False)
    previous_shard = getattr(unet.model, "_forge_auto_sharded_fallback", None) is not None
    single_fallback = None
    if getattr(unet.model, "_forge_auto_single_fallback", None) is not None:
        single_fallback = _auto_single_device_fallback(unet)
    if args.parallel_batch is not None and cfg_scale == 1.0 and x.shape[0] > 1 and not batch_mode:
        memory_management.logger.info("Parallel batch unavailable for this model or conditioning; using the normal sampler")
    secondary_index = args.parallel_batch if batch_mode else args.parallel_cfg
    if scheduled or (auto_mode in ("sharding", "single") and not runtime_replicas):
        secondary_index = None
    if getattr(unet, "_experimental_cfg_replica", None) is not None:
        raise RuntimeError("Previous replica cleanup is incomplete; refusing new placement")
    wants_replicas = (secondary_index is not None
                      and (batch_mode or cfg_scale is None or not math.isclose(cfg_scale, 1.0)))
    from backend.multi_gpu.workload import condition_token_bound
    text_tokens = condition_token_bound(unet)
    if not wants_replicas:
        cached = _parallel_cfg_cache
        retained_index = args.parallel_batch if cfg_scale is not None and math.isclose(cfg_scale, 1.0) and args.parallel_batch is not None else secondary_index
        retained = selected_cuda_devices(unet.load_device, retained_index)
        keep_cached = (not scheduled and args.parallel_cfg_keep_resident and retained and cached
                       and cached[0]() is unet.model and _replica_revision_matches(cached[1], unet)
                       and set(_replica_devices(cached[1])).issubset(retained[1:])
                       and _parallel_cfg_patcher_eligible(unet))
        if not keep_cached and not _discard_parallel_cfg_cache():
            raise RuntimeError("Could not release cached replicas before ordinary placement")
    if wants_replicas:
        if not _try_prepare_replica_group(unet, x, batch_mode, secondary_index, text_tokens=text_tokens):
            fallback = _auto_sharded_fallback(unet)
    elif previous_shard or runtime_replicas and auto_mode == "sharding":
        fallback = _auto_sharded_fallback(unet)
    if fallback is None and not unet._forge_replica_counts and getattr(unet.model, "_forge_auto_sharded_fallback", None) is not None:
        _retire_automatic_shard(unet)
    placement_mode = ("replica" if unet._forge_replica_counts else
                      "sharded" if fallback is not None else
                      "single" if single_fallback is not None else patcher_execution_mode(unet))
    with component_scope(unet.load_device, "denoiser", placement_mode):
        try:
            shape = list(x.shape)
            single_condition = cfg1_single_condition and cfg_scale == 1.0
            mem_shape = [(2 if shared.batch_cond_uncond and not single_condition else 1) * shape[0]] + shape[1:]

            unet_inference_memory = unet.memory_required(mem_shape)
            from backend.model_specific.krea.krea_batch_policy import limited_krea_batch, estimate_extra, activation_reserve, batch_guard
            if unet._forge_replica_counts or fallback is not None:
                # Keep the full single-owner activation floor available for
                # any fallback from replica or automatic sharded placement.
                with component_scope(unet.load_device, "denoiser"):
                    krea_guarded = limited_krea_batch(getattr(unet.model, "diffusion_model", None), mem_shape, unet.load_device)
            else:
                krea_guarded = limited_krea_batch(getattr(unet.model, "diffusion_model", None), mem_shape, unet.load_device)
            from backend.model_specific.krea.krea_txt2img import current_text_sampling, live_reserve
            text_state = current_text_sampling()
            text_tokens = text_state.tokens if text_state is not None and text_state.patcher is unet else None
            live = 0
            if text_tokens is not None:
                dit = unet.model.diffusion_model
                live = live_reserve(mem_shape, dit.patch, dit.first.out_features,
                                    dit.blocks[0].mlp.gate.out_features,
                                    memory_management.dtype_size(unet.model.computation_dtype), text_tokens)
                # Never cut the ordinary native reservation on an unmeasured GPU.
                unet_inference_memory = max(unet_inference_memory, live)
                memory_management.logger.debug("Krea txt2img reserve: %d text tokens, %.0f MiB working-set estimate",
                                               text_tokens, live / 1024**2)
            if krea_guarded:
                extra = estimate_extra(unet.model.diffusion_model, mem_shape,
                                       memory_management.dtype_size(unet.model.computation_dtype),
                                       text_tokens = text_tokens if text_tokens is not None else 1024)
                base_reserve = max(0, memory_management.minimum_inference_memory() - memory_management.extra_reserved_memory())
                unet_inference_memory = activation_reserve(unet_inference_memory, base_reserve, extra)
                memory_management.logger.info("Krea batched native plan: batch %d, activation reserve %.0f MiB (incremental %.0f MiB); speculative staging subject to live workspace limits",
                                              mem_shape[0], unet_inference_memory / 1024**2, extra / 1024**2)
            # Use the exact admitted token bound for the guarded incremental
            # reserve, but retain the measured-geometry live floor. Do not trade
            # an unverified placement gain for a new long-prompt OOM.
            placement_minimum = unet_inference_memory if krea_guarded else max(live, unet_inference_memory // 2)
            memory_management.logger.debug("Sampling memory plan: CFG=%s, latent batch=%s, estimated batch=%s, inference bytes=%s", cfg_scale, shape[0], mem_shape[0], unet_inference_memory)
            if single_condition and shared.batch_cond_uncond:
                memory_management.logger.info("CFG 1 memory plan uses batch %s (single conditioning branch)", shape[0])
            additional_inference_memory = unet.extra_preserved_memory_during_sampling
            additional_model_patchers = list(unet.extra_model_patchers_during_sampling)

            unet._forge_lora_residency_revision = None
            if (not scheduled and single_gpu_flag("adaptive_weight_residency") and not krea_guarded
                    and fallback is None and single_fallback is None and not unet._forge_replica_counts
                    and unet.controlnet_linked_list is None and not additional_model_patchers
                    and not dynamic_args.ref_latents and dynamic_args.context_handler is None
                    and (unet.patches or unet.weight_wrapper_patches)):
                from backend.ops.lora import native_lora_residency_eligible
                if native_lora_residency_eligible(unet):
                    unet._forge_lora_residency_revision = unet.patches_uuid

            if unet.controlnet_linked_list is not None:
                additional_inference_memory += unet.controlnet_linked_list.inference_memory_requirements(unet.model_dtype())
                additional_model_patchers += unet.controlnet_linked_list.get_models()

            if unet.has_online_lora():
                lora_memory = utils.nested_compute_size(unet.weight_wrapper_patches, element_size=utils.dtype_to_element_size(unet.model.computation_dtype))
                additional_inference_memory += lora_memory

            if unet._forge_replica_counts and getattr(unet, "_experimental_cfg_replica", None) is not None:
                unet._forge_replica_full_reserve = (unet_inference_memory + additional_inference_memory,
                                                    placement_minimum + additional_inference_memory)
                from backend.multi_gpu.workload import worker_workspace
                while unet._forge_replica_counts:
                    count = len(unet._forge_replica_counts)
                    required = worker_workspace(unet, x, unet._forge_replica_counts[0], True, batch_mode,
                                                unet.load_device, text_tokens)
                    retry = False
                    try:
                        with component_scope(unet.load_device, "denoiser", "replica"):
                            memory_management.load_models_gpu([unet], memory_required=required,
                                                              minimum_memory_required=required, strict_minimum_memory=True)
                    except Exception as error:
                        if fatal_cuda_error(error) or not is_device_allocation_oom(error, unet.load_device):
                            raise
                        from traceback import clear_frames
                        clear_frames(error.__traceback__)
                        retry = True
                    if not retry:
                        break
                    _release_parallel_cfg(unet)
                    if getattr(unet, "_experimental_cfg_replica", None) is not None:
                        raise RuntimeError("Primary placement rollback is incomplete")
                    memory_management.soft_empty_cache(force=True)
                    if count > 2 and _try_prepare_replica_group(
                            unet, x, batch_mode, secondary_index, max_workers=count - 1, text_tokens=text_tokens):
                        continue
                    _restore_replica_fallback(unet, x, try_sharding=True, cfg_scale=cfg_scale)
                    break
            elif fallback is not None:
                _load_auto_sharded_fallback(unet, fallback, unet_inference_memory + additional_inference_memory,
                                            placement_minimum + additional_inference_memory)
            else:
                try:
                    placement_pack = (krea_guarded and single_fallback is None and not additional_model_patchers
                                      and not dynamic_args.ref_latents and dynamic_args.context_handler is None
                                      and not unet.object_patches and not unet.weight_wrapper_patches)
                    with batch_guard(krea_guarded, mode="placement" if placement_pack else "strict"):
                        memory_management.load_models_gpu(models=[single_fallback or unet] + additional_model_patchers, memory_required=unet_inference_memory + additional_inference_memory, minimum_memory_required=placement_minimum + additional_inference_memory)
                except Exception as error:
                    if single_fallback is not None or not memory_management.is_oom(error):
                        raise
                    retry_offload = getattr(unet, "enable_cpu_offload_retry", None)
                    loaded_with_offload = False
                    if callable(retry_offload) and retry_offload():
                        memory_management.logger.warning("Multi-GPU placement ran out of memory; retrying with CPU-offloaded stages")
                        try:
                            memory_management.soft_empty_cache(force=True)
                            memory_management.load_models_gpu(models=[unet] + additional_model_patchers, memory_required=unet_inference_memory + additional_inference_memory, minimum_memory_required=placement_minimum + additional_inference_memory)
                            loaded_with_offload = True
                        except Exception as retry_error:
                            if not memory_management.is_oom(retry_error):
                                raise
                    if loaded_with_offload:
                        single_fallback = None
                    else:
                        single_fallback = _auto_single_device_fallback(unet)
                        if single_fallback is None:
                            raise
                        memory_management.logger.warning("Automatic sharding could not fit; using single-GPU CPU offloading")
                        memory_management.soft_empty_cache(force=True)
                        memory_management.load_models_gpu(models=[single_fallback] + additional_model_patchers, memory_required=unet_inference_memory + additional_inference_memory, minimum_memory_required=placement_minimum + additional_inference_memory)

            real_model = unet.model
            percent_to_timestep_function = lambda p: real_model.predictor.percent_to_sigma(p)

            for cnet in unet.list_controlnets():
                cnet.pre_run(real_model, percent_to_timestep_function)
        except BaseException as error:
            if not fatal_cuda_error(error):
                _release_parallel_cfg(unet)
            raise


def sampling_cleanup(unet: "UnetPatcher"):
    from backend.memory.transfer.prefetch_runtime import reset_sampling_prefetch
    reset_sampling_prefetch()
    _release_parallel_cfg(unet, preserve_cpu=True)
    unet._forge_replica_full_reserve = None
    unet._forge_replica_counts = ()
    unet._forge_replica_selection = None
    unet._forge_replica_plan_key = None
    for cnet in unet.list_controlnets():
        cnet.cleanup()

    memory_management.soft_empty_cache(force=False)
