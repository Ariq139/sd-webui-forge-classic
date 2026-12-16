"""Pure-stdlib check for shared packed arena byte accounting."""
import unittest

from backend.transfer_arena import owned_storage_bytes


class Storage:
    def __init__(self, ptr, size):
        self.ptr, self.size = ptr, size

    def data_ptr(self):
        return self.ptr

    def nbytes(self):
        return self.size


class View:
    def __init__(self, storage):
        self.storage = storage

    def untyped_storage(self):
        return self.storage


class PackedStorageTests(unittest.TestCase):
    def test_shared_arena_counted_once(self):
        arena = Storage(128, 4096)
        scale = Storage(8192, 512)
        self.assertEqual(owned_storage_bytes([View(arena), View(arena), View(scale)]),
                         4096 + 512)

    def test_independent_layout_unchanged(self):
        self.assertEqual(owned_storage_bytes([View(Storage(1, 32)),
                                              View(Storage(2, 64))]), 96)


if __name__ == "__main__":
    unittest.main()
