"""Stage boundary lookup. Preserve the historical two-device shard record."""
from bisect import bisect_right


def make_shard_layout(devices, boundaries):
    devices, boundaries = tuple(devices), tuple(boundaries)
    if len(devices) != len(boundaries) + 1 or not boundaries:
        raise ValueError("Expected one boundary between each pair of devices")
    if len(devices) == 2:
        return devices[0], devices[1], boundaries[0]
    return devices[0], devices[1:], boundaries


def shard_devices(shard):
    return (shard[0], *shard[1]) if isinstance(shard[2], tuple) else shard[:2]


def shard_boundary_device(shard, stage):
    if isinstance(shard[2], tuple):
        for boundary, device in zip(shard[2], shard[1]):
            if stage == boundary:
                return device
        return None
    return shard[1] if stage == shard[2] else None


def stage_owner(boundaries, stage):
    return bisect_right(boundaries, stage)
