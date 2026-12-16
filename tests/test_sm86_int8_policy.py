"""CPU-stdlib geometry tests; does not import or execute PyTorch."""
import unittest

from backend.sm86_int8_policy import weight_only_tile


class SM86Int8PolicyTests(unittest.TestCase):
    def test_sm86_selects_larger_row_tile_only_for_audited_envelope(self):
        self.assertEqual(weight_only_tile(64, 128, 512, (8, 6)), (32, 64, 32))
        self.assertEqual(weight_only_tile(2048, 256, 2048, (8, 6)), (32, 64, 32))

    def test_other_devices_and_small_shapes_preserve_original_tile(self):
        for capability in ((8, 0), (8, 9), (9, 0), None):
            self.assertEqual(weight_only_tile(512, 256, 1024, capability), (16, 64, 32))
        for shape in ((2, 256, 1024), (32, 256, 1024), (2049, 256, 1024),
                      (256, 64, 1024), (256, 256, 4096)):
            self.assertEqual(weight_only_tile(*shape, (8, 6)), (16, 64, 32))


if __name__ == "__main__":
    unittest.main()
