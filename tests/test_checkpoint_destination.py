import json
import os
import struct

import pytest

from backend.checkpoint_destination import CheckpointDestination, identity


def make_checkpoint(path):
    payload = b"abcdefgh"
    header = json.dumps({"weight": {"dtype": "I8", "shape": [2, 4], "data_offsets": [0, 8]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)


def test_exact_read_into_existing_destination(tmp_path):
    path = tmp_path / "model.safetensors"
    make_checkpoint(path)
    with open(path, "rb", buffering=0) as handle:
        reader = CheckpointDestination(path, handle, identity(os.stat(path)))
        result = bytearray(8)
        assert reader.read_into("weight", (2, 4), 8, memoryview(result), dtype="I8")
        assert not reader.read_into("weight", (2, 4), 8, memoryview(result), dtype="U8")
        assert result == b"abcdefgh"
        assert not reader.read_into("weight", (4, 2), 8, memoryview(result))
        assert not reader.read_into("weight", (2, 4), 7, memoryview(result))
        assert not reader.read_into("weight", (2, 4), 8, memoryview(bytes(8)))


def test_changed_file_declines_before_destination_write(tmp_path):
    path = tmp_path / "model.safetensors"
    make_checkpoint(path)
    with open(path, "rb", buffering=0) as handle:
        reader = CheckpointDestination(path, handle, identity(os.stat(path)))
        st = os.stat(path)
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1000000000))
        result = bytearray(8)
        with pytest.raises(RuntimeError, match="changed during load"):
            reader.read_into("weight", (2, 4), 8, memoryview(result))
        assert result == bytes(8)
