"""Compatibility imports for the original shared performance helpers.

Implementations now live with their owning subsystems. Keep these entry
points and their signatures for extensions, older configurations and callers
that patch this module. Imports stay lazy to preserve startup behavior.
"""
import torch  # noqa: F401 - retained for compatibility


def lora_addmm(output, hidden, up, scale):
    from backend.adapters.lora.bounded_lora import lora_addmm as implementation

    return implementation(output, hidden, up, scale)


def try_lora_addmm(output, hidden, up, scale, *, owned_output=False):
    from backend.adapters.lora.bounded_lora import _try_lora_addmm as implementation

    return implementation(output, hidden, up, scale, owned_output=owned_output, addmm=lora_addmm)


def feather_mask(shape, feathers, *, dtype, device):
    from backend.vae.tiling.vae_tile_policy import feather_mask as implementation

    return implementation(shape, feathers, dtype=dtype, device=device)


def preview_uint8(image):
    from backend.vae.image_postprocessing import preview_uint8 as implementation

    return implementation(image)


def packed_row_view(data, nrows, width, block_size, block_bytes):
    from backend.loading.gguf.gguf_tile_transfer import packed_row_view as implementation

    return implementation(data, nrows, width, block_size, block_bytes)


def gather_packed_rows(rows, indices):
    from backend.loading.gguf.gguf_tile_transfer import gather_packed_rows as implementation

    return implementation(rows, indices)


def upsample_conv_weight(weight):
    from backend.vae.transfer.vae_fused_strips import upsample_conv_weight as implementation

    return implementation(weight)


def eager_int8_epilogue(acc, row_scale, weight_scale, bias, dtype):
    from backend.quantization.packing.native_int8_rows import eager_int8_epilogue as implementation

    return implementation(acc, row_scale, weight_scale, bias, dtype)


def complete_prefix_sources(rows, *, special_tokens=()):
    from backend.text_processing.prefix_reuse import complete_prefix_sources as implementation

    return implementation(rows, special_tokens=special_tokens)


def consecutive_tile_groups(tiles, allow_pair):
    from backend.vae.tiling.vae_tile_policy import consecutive_tile_groups as implementation

    return implementation(tiles, allow_pair)


def bounded_int8_row_chunks(m, n, max_bytes=32 * 1024**2):
    from backend.quantization.packing.native_int8_rows import bounded_int8_row_chunks as implementation

    return implementation(m, n, max_bytes=max_bytes)
