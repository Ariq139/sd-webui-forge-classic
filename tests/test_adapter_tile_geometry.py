"""Pure Python coverage; no PyTorch import."""
import unittest
from backend.adapter_tile_geometry import kron_row_tiles


class KronTilesTests(unittest.TestCase):
    def test_order_and_bound(self):
        for outer,inner,limit in ((3,4,8),(5,7,3),(1,1,1),(4,2,3)):
            actual = []
            for a0,a1,b0,b1,start,stop in kron_row_tiles(outer,inner,limit):
                self.assertEqual(start,len(actual))
                self.assertLessEqual(stop-start,limit)
                rows = [a*inner+b for a in range(a0,a1) for b in range(b0,b1)]
                self.assertEqual(rows,list(range(start,stop)))
                actual.extend(rows)
            self.assertEqual(actual,list(range(outer*inner)))

    def test_invalid_geometry(self):
        with self.assertRaises(ValueError):
            list(kron_row_tiles(1,1,0))


if __name__ == "__main__":
    unittest.main()
