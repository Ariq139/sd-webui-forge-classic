"""Conservative, dependency-free checks for an optional direct-I/O route."""
import errno
import os
import re


def gpu_supported(name, capability):
    # GDS native support is limited to eligible workstation/data-center
    # devices. GeForce, mobile and unrecognized models use ordinary loading.
    name = name.strip().upper()
    if capability < (7, 0) or any(s in name for s in ("GEFORCE", "LAPTOP", "MOBILE")):
        return False
    name = name.removeprefix("NVIDIA ").removeprefix("TESLA ")
    return bool(re.match(r"^(?:QUADRO RTX |RTX A[2-6]000\b|RTX [246]000 ADA\b|RTX PRO [2456]000\b|(?:A100|A800|A10|A16|A30|A40|H100|H200|H800|B100|B200|B300|GB200|GB300|L4|L40|L40S|T4|V100)\b)", name))


def local_filesystem_supported(path, mountinfo):
    # Longest matching mount, not the filesystem of the parent directory.
    path = os.path.realpath(path)
    best = (-1, None)
    for line in mountinfo.splitlines():
        before, separator, after = line.partition(" - ")
        fields, info = before.split(), after.split()
        if not separator or len(fields) < 5 or not info:
            continue
        mount = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4])
        if (path == mount or path.startswith(mount.rstrip("/") + "/")) and len(mount) > best[0]:
            best = (len(mount), info[0])
    return best[1] in ("ext4", "xfs")


def unsupported_io(error):
    # Never classify a short read, ordinary I/O error or unknown CUDA
    # RuntimeError as a recoverable capability failure.
    return isinstance(error, OSError) and error.errno in {
        errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.ENODEV
    }
