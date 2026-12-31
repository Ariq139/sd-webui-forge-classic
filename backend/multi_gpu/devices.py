"""Explicit CUDA selection shared by the loader, sampler and shard planner."""
import argparse


ALL_CUDA_DEVICES = "all"


def parse_cuda_indices(value):
    if value.lower() == ALL_CUDA_DEVICES:
        return ALL_CUDA_DEVICES
    try:
        indices = tuple(int(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected 'all' or comma-separated CUDA indexes") from error
    if not indices or min(indices) < 0 or len(set(indices)) != len(indices):
        raise argparse.ArgumentTypeError("CUDA indexes must be distinct and non-negative")
    # Preserve the historical scalar form for existing command lines.
    return indices[0] if len(indices) == 1 else indices


def resolve_cuda_selection(selection, primary, device_count):
    """Expand 'all' only after CUDA visibility and the primary are settled."""
    if selection != ALL_CUDA_DEVICES:
        return selection
    if primary is None or not 0 <= primary < device_count:
        return None
    indices = tuple(i for i in range(device_count) if i != primary)
    return indices[0] if len(indices) == 1 else indices or None


def secondary_indices(selection):
    if selection is None:
        return ()
    return (selection,) if isinstance(selection, int) else tuple(selection)


def valid_indices(selection, primary, device_count):
    indices = secondary_indices(resolve_cuda_selection(selection, primary, device_count))
    return bool(indices and primary is not None and len(set(indices)) == len(indices)
                and all(0 <= i < device_count and i != primary for i in indices))


def selected_cuda_devices(primary, selection):
    import torch

    if selection is None or primary.type != "cuda" or primary.index is None:
        return ()
    count = torch.cuda.device_count()
    selection = resolve_cuda_selection(selection, primary.index, count)
    if not valid_indices(selection, primary.index, count):
        return ()
    return (primary, *(torch.device("cuda", i) for i in secondary_indices(selection)))
