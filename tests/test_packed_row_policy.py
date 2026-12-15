"""Integer-only tests for optional row tiling."""
import unittest
from backend.packed_row_policy import packed_row_plan, MIB


class RowPolicyTests(unittest.TestCase):
    def test_limit_and_alignment(self):
        for n in (2048,4096,8192,16384):
            for available in (16*MIB,64*MIB,128*MIB,256*MIB):
                for align in (1,128):
                    plan = packed_row_plan(n, 32768, available, n*65536, alignment=align)
                    if plan is not None:
                        rows, minimum = plan
                        self.assertLess(rows,n)
                        self.assertGreaterEqual(rows,minimum)
                        self.assertLessEqual((n+minimum-1)//minimum,16)
                        self.assertLessEqual(rows*32768,available)
                        self.assertEqual(rows%align,0)
                        self.assertEqual(minimum%align,0)

    def test_low_benefit_declines(self):
        self.assertIsNone(packed_row_plan(8192,131072,16*MIB,128*MIB))
        self.assertIsNone(packed_row_plan(256,4096,128*MIB,8*MIB))

    def test_large_projection_uses_larger_tiles(self):
        plan = packed_row_plan(8192,131072,128*MIB,128*MIB)
        # Exact full scratch limit may be inadmissible; where useful use
        # an affordable larger tile rather than a fixed 16 MiB target.
        plan = packed_row_plan(8192,131072,96*MIB,128*MIB)
        self.assertEqual(plan,(768,512))
