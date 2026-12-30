import functools
import logging
import os.path
import re
from typing import TYPE_CHECKING, Optional

import network
import torch

if TYPE_CHECKING:
    from backend.patcher.clip import CLIP
    from backend.patcher.unet import UnetPatcher

from backend.args import dynamic_args
from backend.logging import setup_logger
from backend.loading.storage.file_identity import file_identity
from backend.performance.preparation_timing import phase, timed
from backend.adapters.lora.adapter_key_maps import activation_key_maps, current_key_maps
from backend.nn.anima import BLOCK_MAPPINGS
from backend.patcher.lora import load_lora, model_lora_keys_clip, model_lora_keys_unet
from backend.state_dict import state_dict_prefix_replace
from backend.utils import load_torch_file
from modules import errors, scripts, sd_models, shared

logger = logging.getLogger("lora")
setup_logger(logger)

ANIMA_BLOCK_MAPPING = (0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 7, 8, 9, 9, 10, 11, 11, 12, 13, 14, 14, 15, 16, 16, 17, 18, 18, 19, 20, 20, 21, 22, 22, 23, 24, 24, 25, 26, 27)


load_lora_state_dict = functools.partial(load_torch_file, safe_load=True)


def get_lora_state_keys(network_on_disk):
    """Read only safetensors keys for categorization; do not load LoRA weights."""
    filename = network_on_disk.filename
    try:
        identity = file_identity(filename)
    except OSError:
        return ()
    indexed_identity = getattr(network_on_disk, "_identity", None)
    if network_on_disk.lora_state_keys is not None and (indexed_identity is None or identity == indexed_identity):
        return network_on_disk.lora_state_keys
    if not str(filename).lower().endswith(".safetensors"):
        network_on_disk.lora_state_keys = ()
        return network_on_disk.lora_state_keys

    try:
        from safetensors import safe_open

        with safe_open(filename, framework="pt", device="cpu") as handle:
            keys = tuple(handle.keys())
        if file_identity(filename) != identity:
            return ()
    except Exception:
        return ()
    if indexed_identity is None or identity == indexed_identity:
        network_on_disk.lora_state_keys = keys
    return keys


def process_anima(lora: dict[str, torch.Tensor], blocks: int) -> bool:
    # LLMAdapter was moved from transformer to text_encoder

    keys = list(lora.keys())
    for k in keys:
        if k.startswith("diffusion_model.llm_adapter"):
            lora[k.replace("diffusion_model", "text_encoders.qwen3_06b")] = lora.pop(k)
        elif k.startswith("lora_unet_llm_adapter"):
            lora[k.replace("lora_unet_llm_adapter", "lora_te_llm_adapter")] = lora.pop(k)

    parsed: dict[str, tuple[int, str]] = {}
    prefix, sep = ("lora_unet_blocks_", "_") if any(k.startswith("lora_unet_blocks_") for k in keys) else ("diffusion_model.blocks.", ".")

    for k in keys:
        if not k.startswith(prefix):
            continue
        num, s, tail = k[len(prefix) :].partition(sep)
        if s and num.isdigit():
            parsed[k] = (int(num), tail)

    _blocks: int = (max(n for n, _ in parsed.values()) + 1) if parsed else 0
    lora_blocks: int = next(size for size in (28, 40, 52) if _blocks <= size)

    if lora_blocks == blocks:
        return True

    if lora_blocks > blocks:
        logger.error(f"Cannot map larger Anima LoRA to smaller Anima Model ({lora_blocks} > {blocks})")
        return False

    temp = lora.copy()

    if (mapping := BLOCK_MAPPINGS.get((lora_blocks, blocks))) is None:
        logger.error(f"Failed to recognize LoRA ({lora_blocks}) to Model ({blocks}) Mapping")
        return False

    logger.warning(f"Re-Mapping Anima LoRA ({lora_blocks} to {blocks})")

    reverse: dict[int, list[int]] = {}

    for target, source in enumerate(mapping):
        reverse.setdefault(source, []).append(target)

    for k, (source, tail) in parsed.items():
        for target in reverse.get(source, []):
            # Keep remapped adapters versioned as well.
            with torch.inference_mode(False), torch.no_grad():
                lora[f"{prefix}{target}{sep}{tail}"] = temp[k].clone()

    del temp
    return True


def load_lora_for_models(model: "UnetPatcher", clip: "CLIP", lora: dict[str, torch.Tensor], strength_model: float, strength_clip: float, filename: str = "default", online_mode: bool = False):
    if dynamic_args.nunchaku:
        model.model.diffusion_model.loras.append((filename, strength_model))
        return model, clip
    if dynamic_args.anima:
        if not process_anima(lora, len(model.model.diffusion_model.blocks)):
            return model, clip

    model_flag: str = type(model.model).__name__ if model is not None else "default"

    maps = current_key_maps()
    with phase("LoRA/model key mapping"):
        unet_keys = maps.get("unet", model.model, model_lora_keys_unet) if model is not None else {}
        clip_keys = maps.get("clip", clip.cond_stage_model, model_lora_keys_clip) if clip is not None else {}

    with phase("LoRA/adapter matching"):
        lora_unmatch = lora
        lora_unet, lora_unmatch = load_lora(lora_unmatch, unet_keys)
        lora_clip, lora_unmatch = load_lora(lora_unmatch, clip_keys)

    _unmatches = len(lora_unmatch)

    if _unmatches / len(lora) > 0.5:
        logger.warning(f"[LORA] LoRA mismatch for {model_flag}: {filename}")
        return model, clip

    if _unmatches > 0:
        logger.info(f"[LORA] Loading {os.path.basename(filename)} for {model_flag} with {_unmatches} unmatched keys")

    if model is not None and len(lora_unet) > 0:
        new_model = model.clone()
        loaded_keys = new_model.add_patches(filename=filename, patches=lora_unet, strength_patch=strength_model, online_mode=online_mode)
        skipped_keys = [item for item in lora_unet if item not in loaded_keys]
        if len(skipped_keys) / len(lora_unet) > 0.25:
            logger.warning(f"[LORA] Mismatch {filename} for {model_flag}-UNet with {len(skipped_keys)} keys mismatched in {len(loaded_keys)} keys")
        else:
            logger.info(f"[LORA] Loaded {os.path.basename(filename)} for {model_flag}-UNet with {len(loaded_keys)} keys at weight {strength_model} (skipped {len(skipped_keys)} keys) with on_the_fly = {online_mode}")
            model = new_model

    if clip is not None and len(lora_clip) > 0:
        new_clip = clip.clone()
        loaded_keys = new_clip.add_patches(filename=filename, patches=lora_clip, strength_patch=strength_clip, online_mode=online_mode)
        skipped_keys = [item for item in lora_clip if item not in loaded_keys]
        if len(skipped_keys) / len(lora_clip) > 0.25:
            logger.warning(f"[LORA] Mismatch {filename} for {model_flag}-CLIP with {len(skipped_keys)} keys mismatched in {len(loaded_keys)} keys")
        else:
            logger.info(f"[LORA] Loaded {os.path.basename(filename)} for {model_flag}-CLIP with {len(loaded_keys)} keys at weight {strength_clip} (skipped {len(skipped_keys)} keys) with on_the_fly = {online_mode}")
            clip = new_clip

    return model, clip


def load_network(name: str, network_on_disk: network.NetworkOnDisk):
    net = network.Network(name, network_on_disk)
    net.mtime = os.path.getmtime(network_on_disk.filename)
    return net


@timed("LoRA/activation")
def load_networks(names: list[str], te_multipliers: list[float] = None, unet_multipliers: list[float] = None) -> dict[str, str]:
    failed: dict[str, str] = {}

    if failed_networks:
        keep = [i for i, name in enumerate(names) if name not in failed_networks]
        if len(keep) != len(names):
            names = [names[i] for i in keep]
            te_multipliers = [te_multipliers[i] for i in keep]
            unet_multipliers = [unet_multipliers[i] for i in keep]

    current_sd = sd_models.model_data.get_sd_model()
    if current_sd is None:
        return failed

    loaded_networks.clear()

    unavailable_networks = []
    for name in names:
        if name.lower() in forbidden_network_aliases and available_networks.get(name) is None:
            unavailable_networks.append(name)
        elif available_network_aliases.get(name) is None:
            unavailable_networks.append(name)

    if unavailable_networks:
        update_available_networks_by_names(unavailable_networks)

    networks_on_disk = [available_networks.get(name, None) if name.lower() in forbidden_network_aliases else available_network_aliases.get(name, None) for name in names]
    if any(x is None for x in networks_on_disk):
        list_available_networks()
        networks_on_disk = [available_networks.get(name, None) if name.lower() in forbidden_network_aliases else available_network_aliases.get(name, None) for name in names]

    revisions = {}
    for network_on_disk, name in zip(networks_on_disk, names):
        try:
            assert network_on_disk is not None, "LoRA does not exist"
            net = load_network(name, network_on_disk)
            net.mentioned_name = name
            revision = file_identity(network_on_disk.filename)
            network_on_disk.read_hash()
            if file_identity(network_on_disk.filename) != revision:
                raise OSError("LoRA changed during metadata/hash lookup")
            revisions[name] = revision
            loaded_networks.append(net)
        except Exception as e:
            logger.error(f'Failed to load LoRA: "{name}"')
            failed[name] = failed_networks[name] = str(e)
            continue

    online_mode = dynamic_args.online_lora or False

    compiled_lora_targets = []
    compiled_names = []

    for n, u, t, f in zip(networks_on_disk, unet_multipliers, te_multipliers, names):
        if n is None or f in failed:
            continue
        compiled_lora_targets.append([n.filename, u, t, online_mode])
        compiled_names.append(f)

    compiled_lora_targets_hash = str([(target, revisions[name])
                                     for target, name in zip(compiled_lora_targets, compiled_names)])
    if current_sd.current_lora_hash == compiled_lora_targets_hash:
        return failed

    # Do not publish a partial application as reusable on exception.
    current_sd.current_lora_hash = ""
    current_sd.forge_objects.unet = current_sd.forge_objects_original.unet
    current_sd.forge_objects.clip = current_sd.forge_objects_original.clip

    if dynamic_args.nunchaku:
        current_sd.forge_objects.unet.model.diffusion_model.loras.clear()

    with activation_key_maps():
        for (filename, strength_model, strength_clip, online_mode), name in zip(compiled_lora_targets, compiled_names):
            try:
                if file_identity(filename) != revisions[name]:
                    raise OSError("LoRA changed before loading")
                # Adapter casts require real mutation counters. Loading inside
                # process_images' inference_mode otherwise defeats that cache.
                from backend.adapters.lora.adapter_key_maps import read_versioned_adapter
                lora_sd = read_versioned_adapter(load_torch_file, filename)
                if file_identity(filename) != revisions[name]:
                    raise OSError("LoRA changed while loading")
            except Exception as e:
                logger.error(f'Failed to read LoRA: "{filename}"')
                failed[name] = failed_networks[name] = str(e)
                loaded_networks[:] = [item for item in loaded_networks if item.network_on_disk.filename != filename]
                continue
            if any(key.startswith("lora_unet__") for key in lora_sd):
                lora_sd = state_dict_prefix_replace(lora_sd, {"lora_unet__": "lora_unet_"})
            current_sd.forge_objects.unet, current_sd.forge_objects.clip = load_lora_for_models(current_sd.forge_objects.unet, current_sd.forge_objects.clip, lora_sd, strength_model, strength_clip, filename=filename, online_mode=online_mode)

    current_sd.forge_objects_after_applying_lora = current_sd.forge_objects.shallow_copy()
    if not failed:
        current_sd.current_lora_hash = compiled_lora_targets_hash

    return failed


def process_network_files(names: Optional[list[str]] = None, *, _previous=None):
    candidates: set[str] = set()
    requested = set(names or ())
    visited = set()

    for _dir in [shared.cmd_opts.lora_dir, *shared.cmd_opts.lora_dirs]:
        root = os.path.abspath(_dir)
        if root in visited:
            continue
        visited.add(root)
        candidates.update(shared.walk_files(_dir, allowed_extensions=[".pt", ".pth", ".bin", ".ckpt", ".safetensors"]))

    for filename in sorted(candidates, key=shared.natural_sort_key):
        name = os.path.splitext(os.path.basename(filename))[0]
        # Avoid filesystem work for unrelated targeted lookups.
        if requested and name not in requested:
            continue
        if os.path.isdir(filename):
            continue
        try:
            entry = network.NetworkOnDisk(name, filename)
        except OSError:  # should catch FileNotFoundError and PermissionError etc.
            errors.report(f"Failed to load network {name} from {filename}", exc_info=True)
            continue

        # Rebuild the public registry as before, but reuse immutable header
        # keys when the exact file identity has not changed.
        previous = _previous.get(name) if _previous is not None else None
        if (previous is not None and type(previous) is type(entry) is _NATIVE_NETWORK_ON_DISK
                and previous.filename == entry.filename and previous._identity == entry._identity
                and type(previous.lora_state_keys) is tuple):
            entry.lora_state_keys = previous.lora_state_keys
        available_networks[name] = entry

        if entry.alias in available_network_aliases:
            forbidden_network_aliases.add(entry.alias.lower())

        available_network_aliases[name] = entry
        available_network_aliases[entry.alias] = entry


def update_available_networks_by_names(names: list[str]):
    process_network_files(names)


_NATIVE_PROCESS_NETWORK_FILES = process_network_files
_NATIVE_NETWORK_ON_DISK = network.NetworkOnDisk


def list_available_networks():
    previous = available_networks.copy()
    failed_networks.clear()
    available_networks.clear()
    available_network_aliases.clear()
    available_network_hash_lookup.clear()
    forbidden_network_aliases.clear()
    forbidden_network_aliases.update(["none", "Addams"])

    os.makedirs(shared.cmd_opts.lora_dir, exist_ok=True)

    if process_network_files is _NATIVE_PROCESS_NETWORK_FILES:
        process_network_files(_previous=previous)
    else:
        process_network_files()


re_network_name = re.compile(r"(.*)\s*\([0-9a-fA-F]+\)")


def infotext_pasted(infotext, params: dict):
    if "AddNet Module 1" in [x[1] for x in scripts.scripts_txt2img.infotext_fields]:
        return  # if the other extension is active, it will handle those fields, no need to do anything

    added = []

    for k in params:
        if not k.startswith("AddNet Model "):
            continue

        num = k[13:]

        if params.get("AddNet Module " + num) != "LoRA":
            continue

        name = params.get("AddNet Model " + num)
        if name is None:
            continue

        if m := re_network_name.match(name):
            name = m.group(1)

        multiplier = params.get("AddNet Weight A " + num, "1.0")

        added.append(f"<lora:{name}:{multiplier}>")

    if added:
        params["Prompt"] += "\n" + "".join(added)


extra_network_lora = None

failed_networks: dict[str, str] = {}
available_networks: dict[str, "network.NetworkOnDisk"] = {}
available_network_aliases: dict[str, "network.NetworkOnDisk"] = {}
available_network_hash_lookup: dict[bytes, "network.NetworkOnDisk"] = {}
forbidden_network_aliases: set[str] = set()
loaded_networks: list["network.Network"] = []

list_available_networks()
