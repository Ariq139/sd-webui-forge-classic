"""Pure policy regression tests; no CUDA context is required."""
import unittest

from backend.multi_gpu.selection import (
    checkpoint_subset, choose_workers, worker_counts, HOST_MARGIN,
)


class ReplicaSelectionTests(unittest.TestCase):
    def test_weak_secondary_does_not_exclude_other_devices(self):
        self.assertEqual(checkpoint_subset(
            (0, 1, 2, 3), (120, 20, 150, 140), 100,
            HOST_MARGIN + 200, 10), (0, 2, 3))

    def test_host_memory_caps_number_of_copies(self):
        self.assertEqual(checkpoint_subset(
            (0, 1, 2), (120, 130, 150), 100, HOST_MARGIN + 100, 10), (0, 2))
        self.assertEqual(checkpoint_subset(
            (0, 1), (100, 500), 100, HOST_MARGIN + 100, 10), ())

    def test_cfg_counts_match_the_two_branches(self):
        self.assertEqual(worker_counts(3, 4, False), (2, 1, 2, 1))
        self.assertEqual(worker_counts(7, 4, True), (2, 2, 2, 1))
        self.assertEqual(worker_counts(1, 2, False), (1, 1))

    def test_secondary_slots_match_actual_slice_workspace(self):
        devices, counts = choose_workers(
            (0, 1, 2), {0: 25, 1: 10, 2: 20}, 5, True,
            lambda n, primary: 10*n + (5 if primary else 0), host_slots=2)
        self.assertEqual(devices, (0, 2, 1))
        self.assertEqual(counts, (2, 2, 1))

    def test_device_specific_workspace_uses_feasible_assignment(self):
        devices, counts = choose_workers(
            (0, 1, 2), {0: 100, 1: 100, 2: 60}, 5, True,
            lambda n, primary: 10*n, host_slots=2,
            device_reserve=lambda d, n, primary: (
                120 if d == 1 and n > 1 else 25*n))
        self.assertEqual(devices, (0, 2, 1))
        self.assertEqual(counts, (2, 2, 1))

    def test_smaller_retry_never_reintroduces_failed_worker_count(self):
        devices, counts = choose_workers(
            (0, 1, 2, 3), {d: 100 for d in range(4)}, 6, True,
            lambda n, primary: 10*n, host_slots=3, max_workers=2)
        self.assertEqual(len(devices), 2)
        self.assertEqual(counts, (3, 3))

    def test_nonfinite_primary_is_never_admitted(self):
        self.assertEqual(choose_workers(
            (0, 1), {0: float("nan"), 1: 100}, 2, True,
            lambda n, primary: 10, host_slots=1), ((), ()))

    def test_no_idle_replica_for_single_cfg1_image(self):
        self.assertEqual(choose_workers(
            (0, 1, 2), {0: 100, 1: 100, 2: 100}, 1, True,
            lambda n, primary: 10, host_slots=2), ((), ()))


if __name__ == "__main__":
    unittest.main()
