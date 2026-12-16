"""Create a mixed INT4/INT8 Qwen3-VL-4B encoder without requantizing weights.

Both inputs must derive from the SAME original encoder. Architecture and
packed shapes are verified; weight provenance cannot be inferred from shapes.
The writer copies bounded raw safetensors ranges, never holds whole models.
"""
import argparse
import json
import os
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

from safetensors import safe_open


PROJECTIONS = {
    "self_attn.q_proj": (4096, 2560),
    "self_attn.k_proj": (1024, 2560),
    "self_attn.v_proj": (1024, 2560),
    "self_attn.o_proj": (2560, 4096),
    "mlp.gate_proj": (9728, 2560),
    "mlp.up_proj": (9728, 2560),
    "mlp.down_proj": (2560, 9728),
}
INT4_FORMATS = {"asym_w4a8_int8", "awq_w4a16", "convrot_w4a4"}
FIELDS = {"weight", "weight_scale", "weight_s_rel", "weight_s_channel",
          "weight_zero", "weight_zeros", "weight_correction", "weight_codebook",
          "input_scale", "comfy_quant"}


@dataclass(frozen=True)
class Part:
    dtype: str
    shape: tuple
    length: int
    path: Path | None = None
    offset: int = 0
    literal: bytes | None = None


def read_source(path):
    path = Path(path).resolve()
    # The library validates the complete file geometry before raw copying.
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        metadata = dict(f.metadata() or {})
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    if keys != set(header) - {"__metadata__"}:
        raise ValueError("Safetensors header/key mismatch")
    tensors = {}
    for key in sorted(keys):
        entry = header[key]
        begin, end = entry["data_offsets"]
        tensors[key] = Part(entry["dtype"], tuple(entry["shape"]), end - begin, path, 8 + size + begin)
    layers = {}
    if "_quantization_metadata" in metadata:
        config = json.loads(metadata["_quantization_metadata"])
        for name, value in config.get("layers", {}).items():
            matches = [key[:-7] for key in keys if key == name + ".weight" or key.endswith("." + name + ".weight")]
            if len(matches) != 1 or not isinstance(value, dict):
                raise ValueError(f"Ambiguous quantization metadata: {name}")
            layers[matches[0]] = value
    return tensors, metadata, layers


def marker(part):
    if part.dtype != "U8" or part.length > 65536:
        raise ValueError("Invalid quantization marker")
    if part.literal is not None:
        raw = part.literal
    else:
        with part.path.open("rb") as f:
            f.seek(part.offset)
            raw = f.read(part.length)
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Quantization marker is not an object")
    return data


def quant_config(tensors, layers, name):
    # Forge's metadata conversion takes precedence over inline markers.
    if name in layers:
        return layers[name]
    part = tensors.get(name + ".comfy_quant")
    if part is None:
        raise ValueError(f"Explicit quantization metadata is required: {name}")
    return marker(part)


def marker_part(config):
    raw = json.dumps(config, separators=(",", ":")).encode("utf-8")
    return Part("U8", (len(raw),), len(raw), literal=raw)


def projection_group(tensors, name):
    group = {key[len(name)+1:]: value for key, value in tensors.items() if key.startswith(name + ".")}
    if not group or group.keys() - FIELDS or "weight" not in group:
        raise ValueError(f"Unknown or incomplete projection group: {name}")
    return group


def check_projection(group, config, shape, bits):
    w = group["weight"]
    n, k = shape
    expected = (n, k if bits == 8 else k // 2)
    if w.dtype != "I8" or w.shape != expected:
        raise ValueError(f"Wrong packed geometry: {w.shape}, expected {expected}")
    fmt = config.get("format")
    if bits == 8:
        scale = group.get("weight_scale")
        if fmt != "int8_tensorwise" or scale is None or scale.length <= 0:
            raise ValueError("Expected INT8 tensorwise weights and scales")
        if scale.shape not in ((), (1,), (1, 1), (n,), (n, 1)) or scale.dtype not in ("F32", "BF16", "F16"):
            raise ValueError("Unexpected INT8 scale geometry")
        if group.keys() - {"weight", "weight_scale", "comfy_quant", "input_scale"}:
            raise ValueError("Unexpected INT8 auxiliary fields")
    else:
        required = {"asym_w4a8_int8": {"weight_s_rel", "weight_s_channel"},
                    "awq_w4a16": {"weight_scale"}, "convrot_w4a4": {"weight_scale"}}
        if fmt not in INT4_FORMATS or not required[fmt] <= group.keys():
            raise ValueError("Unsupported INT4 format or missing scales")
        if fmt == "awq_w4a16" and not ({"weight_zero", "weight_zeros"} & group.keys()):
            raise ValueError("Missing AWQ zero points")


def mix_projection(output, base_layers, donor, donor_layers, name, shape):
    base_config = quant_config(output, base_layers, name)
    donor_config = quant_config(donor, donor_layers, name)
    old = projection_group(output, name)
    new = projection_group(donor, name)
    check_projection(old, base_config, shape, 4)
    check_projection(new, donor_config, shape, 8)
    for field in old:
        del output[name + "." + field]
    for field, part in new.items():
        output[name + "." + field] = part
    # Carry the donor's entire quantization config, including rotation.
    output[name + ".comfy_quant"] = marker_part(donor_config)
    base_layers[name] = donor_config


def language_prefix(tensors):
    candidates = [p for p in ("model.language_model", "model")
                  if p + ".layers.0.input_layernorm.weight" in tensors
                  and tensors[p + ".layers.0.input_layernorm.weight"].shape == (2560,)]
    visual = tensors.get("model.visual.merger.linear_fc2.weight")
    if len(candidates) != 1 or visual is None or visual.shape[0] != 2560:
        raise ValueError("Expected a standalone Qwen3-VL-4B encoder")
    prefix = candidates[0]
    for index in range(36):
        key = f"{prefix}.layers.{index}.input_layernorm.weight"
        if key not in tensors or tensors[key].shape != (2560,):
            raise ValueError("Expected all 36 Qwen3-VL-4B language layers")
    if f"{prefix}.layers.36.input_layernorm.weight" in tensors:
        raise ValueError("Unexpected extra language layers")
    return prefix


def parse_layers(text):
    selected = set()
    for part in text.split(","):
        ends = part.strip().split("-")
        if len(ends) not in (1, 2) or not all(s.isdecimal() for s in ends):
            raise ValueError("Use comma-separated layer numbers or inclusive ranges")
        start, stop = int(ends[0]), int(ends[-1])
        if not 0 <= start <= stop <= 35:
            raise ValueError("Qwen3-VL-4B layer indices must be 0–35")
        selected.update(range(start, stop + 1))
    return sorted(selected)


def write_output(path, tensors, metadata):
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError(path)
    header = {"__metadata__": metadata}
    offset = 0
    for key, part in tensors.items():
        header[key] = {"dtype": part.dtype, "shape": list(part.shape),
                       "data_offsets": [offset, offset + part.length]}
        offset += part.length
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".krea-hybrid-", suffix=".partial")
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(struct.pack("<Q", len(encoded)))
            out.write(encoded)
            for part in tensors.values():
                if part.literal is not None:
                    out.write(part.literal)
                    continue
                with part.path.open("rb") as source:
                    source.seek(part.offset)
                    remaining = part.length
                    while remaining:
                        data = source.read(min(8 * 1024**2, remaining))
                        if not data:
                            raise IOError("Input ended during tensor copy")
                        out.write(data)
                        remaining -= len(data)
            out.flush()
            os.fsync(out.fileno())
        with safe_open(temporary, framework="pt", device="cpu") as f:
            if set(f.keys()) != set(tensors):
                raise ValueError("Output failed safetensors verification")
        # Atomic publish without overwriting any pre-existing checkpoint.
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("int4")
    parser.add_argument("int8")
    parser.add_argument("output")
    parser.add_argument("--int8-layers", required=True, type=parse_layers)
    parser.add_argument("--confirm-same-source", required=True, action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    base, metadata, layers = read_source(args.int4)
    donor, _, donor_layers = read_source(args.int8)
    if language_prefix(base) != language_prefix(donor):
        raise ValueError("Encoder naming differs; no automatic remapping is attempted")
    prefix = language_prefix(base)
    before = sum(p.length for p in base.values())
    for index in args.int8_layers:
        for projection, shape in PROJECTIONS.items():
            mix_projection(base, layers, donor, donor_layers,
                           f"{prefix}.layers.{index}.{projection}", shape)
    # Normalize metadata names to actual tensor paths, so Forge cannot
    # recreate stale INT4 markers on a replaced INT8 projection.
    original = json.loads(metadata.get("_quantization_metadata", "{}"))
    original["layers"] = layers
    metadata["_quantization_metadata"] = json.dumps(original)
    metadata["forge_hybrid_int8_layers"] = json.dumps(args.int8_layers)
    after = sum(p.length for p in base.values())
    print(f"INT8 layers: {args.int8_layers}; payload {before / 1024**3:.3f} -> {after / 1024**3:.3f} GiB")
    if not args.dry_run:
        write_output(args.output, base, metadata)


if __name__ == "__main__":
    main()
