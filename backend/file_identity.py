"""Exact file hashes and identity-bound cache records (no model dependencies)."""
import hashlib
import os
import stat
from threading import Lock


_HASH_LOCKS = tuple(Lock() for _ in range(32))
_HASH_BUFFER = 4 * 1024 * 1024


def canonical_path(filename):
    return os.path.normcase(os.path.realpath(os.fsdecode(os.fspath(filename))))


def stat_identity(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def file_identity(filename):
    path = canonical_path(filename)
    path_stat = os.stat(path)
    if stat.S_ISDIR(path_stat.st_mode):
        return (path, *stat_identity(path_stat))
    if os.name == "nt":
        # Windows path stat and handle stat can report different ctimes.
        with open(path, "rb", buffering=0) as handle:
            return (path, *stat_identity(os.fstat(handle.fileno())))
    return (path, *stat_identity(path_stat))


def stable_sha256(filename):
    """Hash the complete file, rejecting replacement/modification during reading."""
    identity = file_identity(filename)
    digest = hashlib.sha256()
    buffer = bytearray(min(_HASH_BUFFER, max(1, identity[3])))
    view = memoryview(buffer)
    with open(identity[0], "rb", buffering=0) as handle:
        if stat_identity(os.fstat(handle.fileno())) != identity[1:]:
            raise OSError("File changed before hashing")
        while count := handle.readinto(buffer):
            digest.update(view[:count])
        if stat_identity(os.fstat(handle.fileno())) != identity[1:]:
            raise OSError("File changed while hashing")
    if file_identity(filename) != identity:
        raise OSError("File replaced while hashing")
    return digest.hexdigest(), identity


def cached_sha256(records, filename):
    try:
        identity = file_identity(filename)
    except FileNotFoundError:
        return None
    entry = records.get(("file-v2", identity[0]))
    if entry and entry.get("identity") == identity:
        return entry.get("sha256")
    return None


def get_or_hash(records, filename, *, allow_hash=True, calculate=stable_sha256):
    value = cached_sha256(records, filename)
    if value is not None or not allow_hash:
        return value
    # Serialize same-file misses, without blocking unrelated files globally.
    lock = _HASH_LOCKS[hash(canonical_path(filename)) % len(_HASH_LOCKS)]
    with lock:
        value = cached_sha256(records, filename)
        if value is not None:
            return value
        value, identity = calculate(filename)
        if file_identity(filename) != identity:
            raise OSError("File changed before hash cache publication")
        records[("file-v2", identity[0])] = {"identity": identity, "sha256": value}
        return value
