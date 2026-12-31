"""Regression contracts for adaptive, non-replaying memory policy."""
import unittest

from backend.memory.pressure.adaptive_policy import (
    GIB, MIB, batch_pressure, inference_floor, incremental_batch_reserve,
)
from backend.memory.pressure.native_pressure import select_shadows, pressure_retryable


class AdaptivePressureTests(unittest.TestCase):
    def test_large_device_floor_never_reduces_legacy_reserve(self):
        self.assertEqual(inference_floor(8 * GIB), 0.8 * GIB)
        self.assertGreater(inference_floor(80 * GIB), inference_floor(8 * GIB))

    def test_batch_admission_depends_on_workload_not_capacity(self):
        self.assertTrue(batch_pressure(4, 2 * GIB, 3 * GIB, reserve=GIB))
        self.assertFalse(batch_pressure(4, 12 * GIB, 3 * GIB, reserve=GIB))
        self.assertTrue(batch_pressure(2, 4 * GIB, 2 * GIB, missing_weights=3 * GIB))
        self.assertFalse(batch_pressure(1, 0, 3 * GIB))
        self.assertEqual(incremental_batch_reserve(400, 200, 500), 700)

    def test_eviction_can_exceed_old_ceiling_without_unknown_weights(self):
        candidates = [("a", 200*MIB, 1), ("b", 200*MIB, 2),
                      ("c", 200*MIB, 3), ("unknown", GIB, None)]
        self.assertEqual(select_shadows(candidates, 500*MIB), {"a", "b", "c"})
        self.assertEqual(select_shadows(candidates, 500*MIB, limit=256*MIB), {"a"})

    def test_failed_eviction_requires_new_evidence(self):
        self.assertFalse(pressure_retryable((1000*MIB, 256*MIB), 1000*MIB, 256*MIB))
        self.assertTrue(pressure_retryable((1000*MIB, 256*MIB), 1000*MIB, 384*MIB))
        self.assertTrue(pressure_retryable((1000*MIB, 256*MIB), 1100*MIB, 256*MIB))

    def test_vae_retry_reduces_until_one_without_replaying_rows(self):
        import torch
        from backend.vae.vae_batch_retry import retry_native_batches
        source = torch.arange(16).reshape(16, 1)
        attempted = []
        committed = []
        def run(rows):
            attempted.append(len(rows))
            if len(rows) > 1:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            committed.extend(rows.flatten().tolist())
            return rows.clone()
        output, completed, batch = retry_native_batches(None, 0, source, 16, run, lambda: None)
        self.assertEqual(attempted[:4], [8, 4, 2, 1])
        self.assertEqual(committed, list(range(16)))
        self.assertEqual((completed, batch), (16, 1))
        self.assertTrue(torch.equal(output, source))


if __name__ == "__main__":
    unittest.main()
