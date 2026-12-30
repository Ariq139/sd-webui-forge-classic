"""Conservative local non-rotational storage admission for parallel pread."""
import os
from pathlib import Path
import struct
import sys


def seek_penalty_absent(data, returned):
    if returned < 9 or len(data) < 9:
        return False
    version, size = struct.unpack_from("<II", data)
    return version >= 9 and size >= 9 and data[8] == 0


def _windows_no_seek_penalty(path):
    import ctypes
    from ctypes import wintypes as w
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    resolved = os.path.realpath(path)
    root = ctypes.create_unicode_buffer(32768)
    volume = kernel.GetVolumePathNameW
    volume.argtypes = (w.LPCWSTR, w.LPWSTR, w.DWORD)
    volume.restype = w.BOOL
    if not volume(resolved, root, len(root)):
        return False
    # Unknown mount-point layouts, network shares and removable media
    # retain the original ordered reader.
    if len(root.value) != 3 or root.value[1:] != ":\\":
        return False
    drive_type = kernel.GetDriveTypeW
    drive_type.argtypes = (w.LPCWSTR,)
    drive_type.restype = w.UINT
    if drive_type(root.value) != 3:  # DRIVE_FIXED
        return False
    create = kernel.CreateFileW
    create.argtypes = (w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE)
    create.restype = w.HANDLE
    close = kernel.CloseHandle
    close.argtypes = (w.HANDLE,)
    close.restype = w.BOOL
    control = kernel.DeviceIoControl
    control.argtypes = (w.HANDLE, w.DWORD, w.LPVOID, w.DWORD, w.LPVOID, w.DWORD,
                        ctypes.POINTER(w.DWORD), w.LPVOID)
    control.restype = w.BOOL
    handle = create("\\\\.\\" + root.value[:2], 0, 3, None, 3, 0, None)
    if handle in (None, ctypes.c_void_p(-1).value):
        return False
    try:
        # IOCTL_STORAGE_QUERY_PROPERTY, StorageDeviceSeekPenaltyProperty,
        # PropertyStandardQuery. No write access or privileged disk mutation.
        query = ctypes.create_string_buffer(struct.pack("<III", 7, 0, 0))
        result = ctypes.create_string_buffer(64)
        returned = w.DWORD()
        return bool(control(handle, 0x002D1400, query, 12, result, len(result),
                            ctypes.byref(returned), None)
                    and seek_penalty_absent(result.raw, returned.value))
    finally:
        close(handle)


def local_nonrotational(path):
    """Unknown/virtual/remote storage is not a parallel-loading candidate."""
    try:
        if sys.platform == "win32":
            return _windows_no_seek_penalty(path)
        if sys.platform.startswith("linux"):
            device = os.stat(path).st_dev
            node = (Path("/sys/dev/block") / f"{os.major(device)}:{os.minor(device)}").resolve(strict=True)
            if "virtual" in node.parts:
                return False
            if (node / "partition").exists():
                node = node.parent
            return (node / "queue" / "rotational").read_text().strip() == "0"
    except (OSError, ValueError, AttributeError, RuntimeError):
        return False
    return False
