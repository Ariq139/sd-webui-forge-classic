"""CPU regression tests for failed placement ownership and retry budgeting."""
import random
import unittest

from backend.memory.placement.placement_recovery import remove_record, rollback_placement, strict_resident_delta


class Record:
    def __init__(self, events, *, unload_result=True, error=None):
        self.events = events
        self.unload_result = unload_result
        self.error = error

    def __eq__(self, other):
        # LoadedModel wrappers may compare equal while not owning the same
        # finalizer/registry entry. Recovery must use object identity.
        return isinstance(other, Record)

    def model_unload(self):
        self.events.append("detach")
        if self.error is not None:
            raise self.error
        return self.unload_result


class PlacementBudgetTests(unittest.TestCase):
    def test_cold_reserve(self):
        self.assertEqual(strict_resident_delta(8192, 0, 4096), 4096)

    def test_warm_reserve(self):
        self.assertEqual(strict_resident_delta(2048, 4096, 4096), -2048)

    def test_reserve_larger_than_total(self):
        self.assertEqual(strict_resident_delta(1024, 512, 4096), -512)

    def test_no_full_load_sentinel(self):
        self.assertEqual(strict_resident_delta(0, 0, 4096), 0.1)
        self.assertEqual(strict_resident_delta(4096, 3072, 4096), 0.1)

    def test_randomized_reserve(self):
        rng = random.Random(3060)
        for _ in range(500):
            free, resident, reserve = (rng.randrange(0, 8193) for _ in range(3))
            delta = strict_resident_delta(free, resident, reserve)
            expected = max(0, free + resident - reserve)
            # The fractional sentinel cannot admit a real tensor allocation.
            actual = resident + (0 if delta == 0.1 else delta)
            self.assertEqual(actual, expected)


class PlacementOwnershipTests(unittest.TestCase):
    def test_remove_equal_record_by_identity(self):
        a, b = Record([]), Record([])
        records = [a, b]
        self.assertTrue(remove_record(records, b))
        self.assertEqual(len(records), 1)
        self.assertIs(records[0], a)

    def test_remove_absent_equal_record(self):
        a, b = Record([]), Record([])
        records = [a]
        self.assertFalse(remove_record(records, b))
        self.assertIs(records[0], a)

    def test_fresh_failure_tracked_before_detach(self):
        events = []
        record = Record(events)
        records = []

        def track():
            events.append("track")
            records.append(record)

        def flush():
            self.assertFalse(records)
            events.append("flush")

        rollback_placement(record, records, track, flush)
        self.assertEqual(events, ["track", "detach", "flush"])

    def test_failed_detach_retains_record(self):
        events = []
        record = Record(events, error=ValueError("copy failed"))
        records = []
        with self.assertRaisesRegex(ValueError, "copy failed"):
            rollback_placement(record, records, lambda: records.append(record),
                               lambda: self.fail("flushed after failed detach"))
        self.assertIs(records[0], record)

    def test_partial_detach_retains_record(self):
        record = Record([], unload_result=False)
        records = [record]
        with self.assertRaisesRegex(RuntimeError, "did not complete"):
            rollback_placement(record, records, lambda: None,
                               lambda: self.fail("flushed after partial detach"))
        self.assertIs(records[0], record)

    def test_track_failure_aborts(self):
        events = []
        record = Record(events)

        def track():
            raise ValueError("registration failed")

        with self.assertRaisesRegex(ValueError, "registration failed"):
            rollback_placement(record, [], track, lambda: events.append("flush"))
        self.assertEqual(events, [])

    def test_flush_failure_does_not_republish_retired_record(self):
        record = Record([])
        records = [record]

        def flush():
            raise RuntimeError("event drain failed")

        with self.assertRaisesRegex(RuntimeError, "event drain failed"):
            rollback_placement(record, records, lambda: None, flush)
        self.assertFalse(records)


if __name__ == "__main__":
    unittest.main()
