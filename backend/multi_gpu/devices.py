"""Explicit CUDA selection shared by the loader, sampler and shard planner."""
import argparse


def parse_cuda_indices(value):
    try:
        indices = tuple(int(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected comma-separated CUDA indexes") from error
    if not indices or min(indices) < 0 or len(set(indices)) != len(indices):
        raise argparse.ArgumentTypeError("CUDA indexes must be distinct and non-negative")
    # Preserve the historical scalar form for existing command lines.
    return indices[0] if len(indices) == 1 else indices


def secondary_indices(selection):
    if selection is None:
        return ()
    return (selection,) if isinstance(selection, int) else tuple(selection)


def valid_indices(selection, primary, device_count):
    indices = secondary_indices(selection)
    return bool(indices and primary is not None and len(set(indices)) == len(indices)
                and all(0 <= i < device_count and i != primary for i in indices))


def selected_cuda_devices(primary, selection):
    import torch

    if primary.type != "cuda" or not valid_indices(selection, primary.index, torch.cuda.device_count()):
        return ()
    return (primary, *(torch.device("cuda", i) for i in secondary_indices(selection)))
