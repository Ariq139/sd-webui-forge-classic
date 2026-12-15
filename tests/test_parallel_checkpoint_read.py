"""Standard-library tests; no torch import."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
import unittest

from backend.checkpoint_read_order import read_parallel


class Reader:
    def __init__(self, state):
        self.state = state

    def keys(self):
        return tuple(self.state)

    def offset_keys(self):
        return tuple(reversed(self.state))

    def get_tensor(self, key):
        return self.state[key]


class ParallelReadTests(unittest.TestCase):
    def test_independent_handles_and_original_order(self):
        state = {"c": b"3", "a": b"1", "b": b"2", "d": b"4"}
        handles = []
        lock = Lock()

        @contextmanager
        def opener(path):
            reader = Reader(state)
            with lock:
                handles.append(reader)
            yield reader

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.sft"
            path.write_bytes(b"checkpoint")
            result = read_parallel(path, Reader(state), opener)
            self.assertEqual(list(result), list(state))
            self.assertEqual(result, state)
            self.assertEqual(len(handles), 2)
            self.assertIsNot(handles[0], handles[1])

    def test_seek_penalty_descriptor_is_conservative(self):
        from backend.checkpoint_storage import seek_penalty_absent
        import struct
        ssd = struct.pack("<IIB", 12, 12, 0)
        hdd = struct.pack("<IIB", 12, 12, 1)
        self.assertTrue(seek_penalty_absent(ssd, 9))
        self.assertFalse(seek_penalty_absent(hdd, 9))
        self.assertFalse(seek_penalty_absent(ssd, 8))
        self.assertFalse(seek_penalty_absent(bytes(9), 9))

    def test_read_error_is_not_hidden(self):
        class Broken(Reader):
            def get_tensor(self, key):
                raise OSError("incomplete file")

        @contextmanager
        def opener(path):
            yield Broken({"a": 1, "b": 2})

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.sft"
            path.write_bytes(b"checkpoint")
            with self.assertRaisesRegex(OSError, "incomplete file"):
                read_parallel(path, Reader({"a": 1, "b": 2}), opener)


if __name__ == "__main__":
    unittest.main()
