"""Local, durable section checkpoints. No pickle or arbitrary resume paths."""
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import tempfile

from .history import DiskHistory

_VERSION = 1


def job_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{32}", value):
        raise ValueError("Invalid progressive job ID")
    return value


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def sync_dir(path):
    # Windows does not support opening directories with os.open.
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic_manifest(path, value):
    fd, temporary = tempfile.mkstemp(prefix=".manifest-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        # Do not report a rollback after the atomic commit point. A power
        # loss on a filesystem without directory durability may lose the
        # latest checkpoint, but the old manifest still describes a prefix.
        try:
            sync_dir(path.parent)
        except OSError:
            pass
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_manifest(root):
    path = Path(root) / "manifest.json"
    if path.is_symlink() or path.stat().st_size > 1024*1024:
        raise ValueError("Invalid progressive manifest")
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or data.get("version") != _VERSION:
        raise ValueError("Unsupported progressive job version")
    return data


def job_path(root, identifier, *, create=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / job_id(identifier)
    if create:
        path.mkdir(exist_ok=True)
    if path.is_symlink() or not path.is_dir() or path.resolve().parent != root.resolve():
        raise ValueError("Progressive job does not exist")
    return path


@contextmanager
def locked_job(root, identifier, *, create=False):
    path = job_path(root, identifier, create=create)
    lock = path / ".lock"
    if lock.is_symlink():
        raise ValueError("Invalid progressive lock")
    # OS locks are released on process exit, unlike a stale lock directory.
    with lock.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("Progressive job is already running") from error
        try:
            yield path
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def list_jobs(root):
    root = Path(root)
    if not root.is_dir():
        return []
    result = []
    for path in root.iterdir():
        if not re.fullmatch(r"[a-f0-9]{32}", path.name) or path.is_symlink() or not path.is_dir():
            continue
        try:
            data = read_manifest(path)
            request = data["request"]
            result.append((f"{path.name} | {data['committed_frames']}/{request['frames']} frames | seed {request['seed']}", path.name))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(result)


class PersistentHistory(DiskHistory):
    """Manifest is the sole commit point; a crash may leave only an extra tail."""
    def __init__(self, root, plan, *, signature, **kwargs):
        super().__init__(root, plan, **kwargs)
        self.identity = dict(version=_VERSION, request=asdict(plan.request),
                             policy=asdict(plan.policy), signature=signature)

    def __enter__(self):
        path = self.root / "manifest.json"
        rgb = self.root / "frames.rgb"
        if rgb.is_symlink():
            raise ValueError("Invalid progressive frame spool")
        if path.exists():
            manifest = read_manifest(self.root)
            if any(manifest.get(k) != v for k, v in self.identity.items()):
                raise ValueError("Resume settings, source images or model files differ from the saved job")
            count = manifest.get("committed_sections")
            frames = self.plan.completed_frames(count)
            if manifest.get("committed_frames") != frames:
                raise ValueError("Invalid progressive checkpoint counters")
            if not rgb.is_file() or rgb.stat().st_size < frames*self.plan.request.frame_bytes:
                raise ValueError("Progressive checkpoint frame spool is truncated")
            context_bytes = 0
            for child in self.root.iterdir():
                if child.name == ".pending-context":
                    if child.is_symlink():
                        raise ValueError("Invalid progressive context path")
                    shutil.rmtree(child)
                elif re.fullmatch(r"section-\d+", child.name):
                    if child.is_symlink() or not child.is_dir():
                        raise ValueError("Invalid progressive context path")
                    index = int(child.name.split("-")[1])
                    if index >= count:
                        shutil.rmtree(child)
                    else:
                        for record in child.iterdir():
                            if record.is_symlink() or not record.is_file() or record.suffix != ".npy":
                                raise ValueError("Invalid progressive context record")
                            context_bytes += record.stat().st_size
                elif child.name.startswith(".manifest-") and child.is_file():
                    child.unlink()
            if context_bytes != manifest.get("context_bytes"):
                raise ValueError("Progressive context checkpoint is incomplete")
            self.committed_sections, self.committed_frames, self.context_bytes = count, frames, context_bytes
            self._file = rgb.open("r+b")
            try:
                self._file.truncate(frames*self.plan.request.frame_bytes)
                self._room()
            except BaseException:
                self._file.close()
                self._file = None
                raise
        else:
            # An interrupted initial creation cannot contain committed frames.
            if rgb.exists() and rgb.stat().st_size:
                raise ValueError("Progressive job is missing its manifest")
            self._room()
            self._file = rgb.open("w+b")
            try:
                self._checkpoint()
            except BaseException:
                self._file.close()
                self._file = None
                raise
        return self

    def _checkpoint(self):
        self._file.flush()
        os.fsync(self._file.fileno())
        atomic_manifest(self.root / "manifest.json",
                        dict(self.identity, committed_sections=self.committed_sections,
                             committed_frames=self.committed_frames, context_bytes=self.context_bytes))

    def commit(self, section, result, check_cancelled):
        super().commit(section, result, check_cancelled)
        context = self.root / f"section-{section.index}"
        if context.exists():
            for record in context.iterdir():
                with record.open("r+b") as stream:
                    os.fsync(stream.fileno())
            sync_dir(context)
        sync_dir(self.root)
        # If anything before the atomic manifest fails, resume truncates the
        # extra RGB tail and removes all uncommitted context directories.
        self._checkpoint()
