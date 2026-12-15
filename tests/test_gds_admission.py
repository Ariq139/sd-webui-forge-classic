"""Standard-library checks; no torch or optional GDS dependency."""
import errno
import unittest
from backend.gds_admission import gpu_supported, local_filesystem_supported, unsupported_io


class AdmissionTests(unittest.TestCase):
    def test_conservative_devices(self):
        self.assertFalse(gpu_supported("NVIDIA GeForce RTX 3060 Ti", (8,6)))
        self.assertFalse(gpu_supported("NVIDIA RTX A5000 Laptop GPU", (8,6)))
        self.assertFalse(gpu_supported("Unknown GPU", (9,0)))
        self.assertTrue(gpu_supported("NVIDIA A100-SXM4-80GB", (8,0)))
        self.assertTrue(gpu_supported("NVIDIA RTX A6000", (8,6)))
        self.assertFalse(gpu_supported("NVIDIA RTX A6000", (6,0)))

    def test_nested_mounts(self):
        mounts = "1 0 0:1 / / rw - ext4 /dev/a rw\n2 1 0:2 / /models rw - nfs server rw\n3 2 0:3 / /models/local rw - xfs /dev/b rw"
        self.assertTrue(local_filesystem_supported("/tmp/model", mounts))
        self.assertFalse(local_filesystem_supported("/models/model", mounts))
        self.assertTrue(local_filesystem_supported("/models/local/model", mounts))
        self.assertFalse(local_filesystem_supported("/model", ""))

    def test_only_known_unsupported_errors(self):
        self.assertTrue(unsupported_io(OSError(errno.EOPNOTSUPP,"unsupported")))
        self.assertFalse(unsupported_io(OSError("Short cuFile checkpoint read")))
        self.assertFalse(unsupported_io(OSError(errno.EIO,"I/O error")))
        self.assertFalse(unsupported_io(RuntimeError("CUDA error")))
