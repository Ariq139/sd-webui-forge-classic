from types import SimpleNamespace
from unittest.mock import Mock

from backend.multi_gpu.placement_policy import compute_aware_split, estimate_compute_rates, peer_access


def test_compute_policy_respects_capacity_candidates_and_headroom():
    candidates = [(0.90, 1), (0.60, 2), (0.68, 3), (0.95, 4)]
    sizes = [10] * 5
    assert compute_aware_split(candidates, sizes, (100, 20)) == 3
    assert compute_aware_split(candidates, sizes, (20, 100)) == 2
    assert compute_aware_split(candidates, sizes, (100, 100)) == 2
    assert compute_aware_split(candidates, sizes, (0, 20)) == 2
    assert compute_aware_split(candidates, sizes, None) == 2


def test_compute_policy_requires_estimated_improvement():
    assert compute_aware_split([(0.6, 2), (0.65, 3)], [10] * 5, (101, 100)) == 2


def test_device_rate_probe_is_conservative():
    cuda = Mock()
    cuda.get_device_properties.side_effect = [SimpleNamespace(major=8, minor=6, multi_processor_count=80),
                                              SimpleNamespace(major=8, minor=6, multi_processor_count=40)]
    assert estimate_compute_rates(cuda, 0, 1) == (80, 40)
    cuda.get_device_properties.side_effect = [SimpleNamespace(major=8, minor=6, multi_processor_count=80),
                                              SimpleNamespace(major=8, minor=9, multi_processor_count=40)]
    assert estimate_compute_rates(cuda, 0, 1) is None
    cuda.get_device_properties.side_effect = RuntimeError("unavailable")
    assert estimate_compute_rates(cuda, 0, 1) is None


def test_peer_access_checks_both_directions_and_handles_failure():
    cuda = Mock()
    cuda.can_device_access_peer.side_effect = [True, False]
    a, b = SimpleNamespace(index=0), SimpleNamespace(index=1)
    assert peer_access(cuda, a, b) == (True, False)
    cuda.can_device_access_peer.side_effect = RuntimeError("unavailable")
    assert peer_access(cuda, a, b) is None


def test_expand_staging_window_uses_only_spare_capacity():
    from backend.multi_gpu.placement_policy import expand_staging_window
    sizes = [40, 40, 20, 30, 30, 10]
    offloaded = {0, 1, 3, 4}
    assert expand_staging_window(sizes, 3, offloaded, (100, 70), (40, 30)) == (80, 60)
    assert expand_staging_window(sizes, 3, offloaded, (75, 45), (40, 30)) == (55, 35)
    assert expand_staging_window(sizes, 3, offloaded, (60, 40), (40, 30)) == (40, 30)


def test_expand_staging_window_never_increases_single_stage_reserve():
    from backend.multi_gpu.placement_policy import expand_staging_window
    assert expand_staging_window([40, 20, 30, 10], 2, {0, 2}, (1000, 1000), (40, 30)) == (40, 30)
    assert expand_staging_window([40, 20, 30, 10], 2, set(), (1000, 1000), (0, 0)) == (0, 0)
