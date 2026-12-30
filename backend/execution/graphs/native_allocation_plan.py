"""Compatibility entry points for aligned static graph input allocation."""
import torch  # noqa: F401 - retained for compatibility

from backend.memory.transfer.transfer_arena import allocate_arena as allocate_arena
from backend.memory.transfer.transfer_arena import arena_offsets as arena_offsets


def plan_inputs(values, device):
    from backend.memory.transfer.transfer_arena import plan_inputs as implementation

    return implementation(values, device)


def graph_input_plan(values, device):
    from backend.memory.transfer.transfer_arena import graph_input_plan as implementation

    return implementation(values, device)


def allocate_graph_inputs(values, device, plan):
    from backend.memory.transfer.transfer_arena import allocate_graph_inputs as implementation

    return implementation(values, device, plan)
