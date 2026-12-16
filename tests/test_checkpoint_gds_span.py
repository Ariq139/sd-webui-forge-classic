"""No GPU dependency: test the exact byte span independently of GDS."""
import json
import os
import struct
import tempfile
import unittest
from backend.checkpoint_destination import CheckpointDestination, identity
from backend.checkpoint_gds import read_exact


class SpanTests(unittest.TestCase):
    def test_short_read_not_published(self):
        class Reader:
            def __init__(self,count):
                self.count = count
            def read(self,buffer,size,file_offset):
                self.args = (buffer,size,file_offset)
                return self.count
        reader = Reader(8)
        read_exact(reader,b"12345678",4096,8,"w")
        self.assertEqual(reader.args,(b"12345678",8,4096))
        with self.assertRaises(OSError):
            read_exact(Reader(7),b"12345678",4096,8,"w")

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
