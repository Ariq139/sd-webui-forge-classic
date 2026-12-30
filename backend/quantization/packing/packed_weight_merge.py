"""Compatibility entry points for the packed LoRA merge.

The dense and packed merge implementation is owned by tiled_weight_merge.
Keep old imports and signatures available to extensions.
"""
import torch  # noqa: F401 - retained for compatibility

from backend.adapters.merging.tiled_weight_merge import DTYPES as DTYPES
from backend.adapters.merging.tiled_weight_merge import MIB as MIB
from backend.adapters.merging.tiled_weight_merge import additive_plans as additive_plans
from backend.adapters.merging.tiled_weight_merge import merge_rows as merge_rows


def merge_row_plan(n, k, element, rank, down_bytes, free, margin=512 * MIB):
    from backend.adapters.merging.tiled_weight_merge import merge_row_plan as implementation

    return implementation(n, k, element, rank, down_bytes, free, margin)


def try_packed_merge(weight, patches, device, dtype, set_func, convert_func):
    from backend.adapters.merging.tiled_weight_merge import try_packed_merge as implementation

    return implementation(weight, patches, device, dtype, set_func, convert_func)
