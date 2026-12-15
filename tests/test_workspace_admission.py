"""No PyTorch import: conservative chunk geometry and workspace admission."""
import unittest
from backend.workspace_admission import projection_tile_rows, MIB


class WorkspaceAdmissionTests(unittest.TestCase):
    def test_native_fit_and_too_small_budget_decline(self):
        self.assertEqual(projection_tile_rows(1, 4096, 4096, 16384, 2, 1024*MIB, 384*MIB), 0)
        self.assertEqual(projection_tile_rows(1, 4096, 4096, 16384, 2, 400*MIB, 384*MIB), 0)

    def test_largest_affordable_aligned_tile(self):
        rows = projection_tile_rows(1, 4096, 4096, 16384, 2, 500*MIB, 384*MIB)
        self.assertGreater(rows, 0)
        self.assertEqual(rows % 128, 0)
        self.assertLessEqual((4096 + rows - 1)//rows, 16)
        self.assertLessEqual(4096*4096*2 + rows*(4096+16384)*2 + 384*MIB, 500*MIB)
        self.assertEqual(rows, 1536)


if __name__ == "__main__":
    unittest.main()
