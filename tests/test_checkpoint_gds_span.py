"""No GPU dependency: test the exact byte span independently of GDS."""
import io
import json
import os
import struct
import tempfile
import unittest
from backend.checkpoint_destination import CheckpointDestination, identity


class SpanTests(unittest.TestCase):
    def test_offsets_and_shape(self):
        header = json.dumps({"w":{"dtype":"F16","shape":[2,3],"data_offsets":[0,12]}}).encode()
        with tempfile.NamedTemporaryFile() as f:
            f.write(struct.pack("<Q",len(header))+header+b"0123456789ab")
            f.flush()
            with open(f.name,"rb",buffering=0) as h:
                reader = CheckpointDestination(f.name,h,identity(os.stat(f.name)))
                self.assertEqual(reader.byte_span("w",(2,3),12,dtype="F16"),8+len(header))
                self.assertIsNone(reader.byte_span("w",(3,2),12,dtype="F16"))
                self.assertIsNone(reader.byte_span("w",(2,3),11,dtype="F16"))
                self.assertIsNone(reader.byte_span("w",(2,3),12,dtype="BF16"))
                dest = bytearray(12)
                self.assertTrue(reader.read_into("w",(2,3),12,memoryview(dest),dtype="F16"))
                self.assertEqual(dest,b"0123456789ab")


if __name__ == "__main__":
    unittest.main()
