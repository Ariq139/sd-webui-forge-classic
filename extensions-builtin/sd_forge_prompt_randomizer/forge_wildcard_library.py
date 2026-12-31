"""Bounded local wildcard files, shared by expansion and the editor."""

import hashlib
import os
from pathlib import Path
import re
import stat
import tempfile
import threading

MAX_FILE_BYTES = 256 * 1024
MAX_LINES = 8192
_LOCK = threading.RLock()


class ExpansionError(ValueError):
    pass


def resolve_wildcard_path(root, name):
    if (not isinstance(name, str) or not 1 <= len(name) <= 200
            or not re.fullmatch(r"[\w./\\: -]+", name)
            or "\\" in name or ":" in name
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ExpansionError("Invalid wildcard name")
    relative = name if name.lower().endswith(".txt") else name + ".txt"
    root = Path(root).resolve()
    try:
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ExpansionError("Wildcard path escapes its directory")
        if not stat.S_ISREG(path.stat().st_mode):
            raise ExpansionError("Wildcard is not a regular file")
    except (OSError, RuntimeError) as exc:
        raise ExpansionError(f"Cannot read wildcard: {name}") from exc
    return path


def _revision(raw):
    return hashlib.blake2b(raw, digest_size=16).hexdigest()


def _normalize(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _read(path):
    with path.open("rb") as stream:
        raw = stream.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise ExpansionError("Wildcard exceeds the file size limit")
    return raw, raw.decode("utf-8-sig")


class WildcardLibrary:
    """Edit existing regular text files only; never accept an arbitrary path."""

    def __init__(self, root):
        self.root = Path(root).resolve()

    def _path(self, name):
        if not isinstance(name, str) or not name.lower().endswith(".txt") or "__" in name:
            raise ExpansionError("Select an existing wildcard text file")
        path = resolve_wildcard_path(self.root, name)
        if path != self.root.joinpath(*name.split("/")):
            raise ExpansionError("The editor does not modify symbolic links")
        return path

    def names(self):
        names = []
        for directory, dirs, files in os.walk(self.root, followlinks=False):
            base = Path(directory)
            dirs[:] = [d for d in dirs if not (base / d).is_symlink()]
            for filename in files:
                if not filename.lower().endswith(".txt"):
                    continue
                name = (base / filename).relative_to(self.root).as_posix()
                try:
                    self._path(name)
                except ExpansionError:
                    continue
                names.append(name)
        return sorted(names, key=lambda name: (name.casefold(), name))

    def read(self, name):
        with _LOCK:
            try:
                raw, text = _read(self._path(name))
                return _normalize(text), _revision(raw)
            except (OSError, UnicodeError) as exc:
                raise ExpansionError("Cannot read wildcard as UTF-8 text") from exc

    def save(self, name, text, revision):
        if not isinstance(text, str) or len(text) > MAX_FILE_BYTES or "\x00" in text:
            raise ExpansionError("Invalid wildcard text or file size exceeded")
        if not isinstance(revision, str) or not revision:
            raise ExpansionError("Load the wildcard before saving")
        text = _normalize(text)
        entries = sum(bool(line.strip()) and not line.lstrip().startswith("#")
                      for line in text.splitlines())
        if not 1 <= entries <= MAX_LINES:
            raise ExpansionError(f"A wildcard must contain 1 to {MAX_LINES} non-comment entries")
        with _LOCK:
            try:
                path = self._path(name)
                raw, original = _read(path)
                if _revision(raw) != revision:
                    raise ExpansionError("Wildcard changed on disk. Reload it before saving; your editor text was kept.")
                if text == _normalize(original):
                    return revision, False
                if "\r\n" in original and "\n" not in original.replace("\r\n", ""):
                    text = text.replace("\n", "\r\n")
                encoded = text.encode("utf-8")
                if raw.startswith(b"\xef\xbb\xbf"):
                    encoded = b"\xef\xbb\xbf" + encoded
                if len(encoded) > MAX_FILE_BYTES:
                    raise ExpansionError("Wildcard exceeds the file size limit")
                mode = stat.S_IMODE(path.stat().st_mode)
                fd, temporary = tempfile.mkstemp(prefix=".forge-wildcard-", suffix=".tmp", dir=path.parent)
                try:
                    with os.fdopen(fd, "wb") as stream:
                        stream.write(encoded)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.chmod(temporary, mode)
                    current, _ = _read(self._path(name))
                    if _revision(current) != revision:
                        raise ExpansionError("Wildcard changed on disk. Reload it before saving; your editor text was kept.")
                    os.replace(temporary, path)
                finally:
                    try:
                        os.unlink(temporary)
                    except FileNotFoundError:
                        pass
                return _revision(encoded), True
            except (OSError, UnicodeError) as exc:
                raise ExpansionError("Cannot save wildcard as UTF-8 text") from exc
