"""Regression contracts for adaptive compute admission (no device allocations)."""
import unittest
from types import SimpleNamespace

from backend.execution.workspace.compute_capacity import (
    MIB, GIB, scaled_compute_capacity, affordable_rows, pressure_rows,
)
from backend.execution.graphs.graph_span_policy import choose_span, graph_span_limit
from backend.kernels.device_capability import cuda_target_matches, gemm_index_geometry
from backend.quantization.packing.packed_row_policy import packed_row_plan
from backend.quantization.packing.packed_projection_reuse import PackedProjectionCache
from backend.quantization.packing.grouped_projection_packing import group_geometry


class AdaptiveComputeTests(unittest.TestCase):
    def test_capacity_preserves_baseline_and_scales(self):
        self.assertEqual(scaled_compute_capacity(8*GIB, 32*MIB), 32*MIB)
        self.assertEqual(scaled_compute_capacity(64*GIB, 32*MIB), 128*MIB)
        self.assertEqual(scaled_compute_capacity(0, 32*MIB), 0)

    def test_affordable_tiles_preserve_tail(self):
        self.assertEqual(affordable_rows(4096, 1024, 256*1024, alignment=128, minimum=128), 256)
        self.assertEqual(affordable_rows(1025, 1024, MIB, alignment=128,
                                         minimum=128, minimum_tail=128), 896)
        self.assertEqual(affordable_rows(4096, 1024, 1024, alignment=128, minimum=128), 0)

    def test_workspace_not_fixed_tile_ceiling(self):
        self.assertEqual(pressure_rows(4096, 512*MIB, 64*MIB, 128*1024,
                                       384*MIB, 128*MIB, alignment=128), 1536)
        self.assertEqual(pressure_rows(4096, 512*MIB, 64*MIB, 128*1024,
                                       640*MIB, 128*MIB, alignment=128), 0)
        self.assertEqual(packed_row_plan(8192, MIB, 128*MIB, 8*GIB, alignment=128), (128, 128))

    def test_target_and_index_geometry(self):
        target = SimpleNamespace(backend="cuda", arch=90, warp_size=32)
        self.assertTrue(cuda_target_matches((9, 0), target))
        self.assertFalse(cuda_target_matches((8, 6), target))
        self.assertFalse(cuda_target_matches((7, 5), target))
        self.assertTrue(gemm_index_geometry(20000, 4096, 4096))
        self.assertFalse(gemm_index_geometry(32, 32, 131072, int8=True))
        self.assertFalse(gemm_index_geometry(32, 33, 4096))
        self.assertFalse(gemm_index_geometry(2**20, 4096, 4096))

    def test_graph_span_scales_and_preserves_last(self):
        self.assertEqual(choose_span([True]*10, maximum=6), (0, 6))
        self.assertEqual(choose_span([True]*10), (0, 9))
        self.assertEqual(choose_span([True, False, True, True, True, True]), (2, 5))
        self.assertEqual(graph_span_limit(4096*MIB, 512*MIB, 512*MIB, 0, maximum=10), 8)
        self.assertEqual(graph_span_limit(4096*MIB, 512*MIB, 512*MIB, 0, baseline=1), 7)
        self.assertEqual(graph_span_limit(512*MIB, 512*MIB, 512*MIB, 0), 0)

    def test_group_and_cache_use_bytes_not_counts(self):
        self.assertTrue(group_geometry(1024, [128]*6, 256, 4, 1024, 2048))
        self.assertFalse(group_geometry(1024, [128]*6, 255, 4, 1024, 2048))
        self.assertFalse(group_geometry(1024, [128]*6, 256, 4, 4096, 2048))
        cache = PackedProjectionCache(limit=256)
        for i in range(4):
            self.assertTrue(cache.remember(i, i, (), (), 64, 512))
        self.assertFalse(cache.remember(4, 4, (), (), 64, 512))
        self.assertEqual(cache.bytes, 256)


if __name__ == "__main__":
    unittest.main()
