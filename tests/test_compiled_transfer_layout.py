"""Standard-library-only geometry and bounded cache tests."""
import itertools
import unittest
from backend.transfer_arena import arena_offsets, _compiled_offsets


class LayoutTests(unittest.TestCase):
    def test_aligned_layout(self):
        for sizes in itertools.product((1,2,255,256,257,4096),repeat=4):
            offsets,total = arena_offsets(sizes)
            self.assertEqual(offsets[0],0)
            self.assertTrue(all(v%256==0 for v in offsets))
            self.assertTrue(all(a+s<=b<a+s+256 for a,s,b in zip(offsets,sizes,offsets[1:])))
            self.assertEqual(total,offsets[-1]+sizes[-1])

    def test_cache_bound_and_validation(self):
        _compiled_offsets.cache_clear()
        first = arena_offsets((8,16))
        self.assertIs(first,arena_offsets([8,16]))
        for i in range(1,400):
            arena_offsets((i,))
        self.assertLessEqual(_compiled_offsets.cache_info().currsize,256)
        for sizes in ((0,),(-1,),(True,),([1],),(1.5,)):
            with self.assertRaises(ValueError):
                arena_offsets(sizes)


if __name__ == "__main__":
    unittest.main()
