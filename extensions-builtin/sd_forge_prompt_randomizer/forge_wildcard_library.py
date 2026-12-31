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


def _relative_name(name):
    if (not isinstance(name, str) or not 1 <= len(name) <= 200
            or not re.fullmatch(r"[\w./\\: -]+", name)
            or "\\" in name or ":" in name
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ExpansionError("Invalid wildcard name")
    return name if name.lower().endswith(".txt") else name + ".txt"


def resolve_wildcard_path(root, name):
    relative = _relative_name(name)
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


def _validated_text(text):
    if not isinstance(text, str) or len(text) > MAX_FILE_BYTES or "\x00" in text:
        raise ExpansionError("Invalid wildcard text or file size exceeded")
    text = _normalize(text)
    entries = sum(bool(line.strip()) and not line.lstrip().startswith("#")
                  for line in text.splitlines())
    if not 1 <= entries <= MAX_LINES:
        raise ExpansionError(f"A wildcard must contain 1 to {MAX_LINES} non-comment entries")
    try:
        encoded = text.encode("utf-8")
    except UnicodeError as exc:
        raise ExpansionError("Invalid UTF-8 wildcard text") from exc
    if len(encoded) > MAX_FILE_BYTES:
        raise ExpansionError("Wildcard exceeds the file size limit")
    return text, encoded


def _new_name(name):
    if not isinstance(name, str):
        raise ExpansionError("Enter a wildcard name")
    name = _relative_name(name.strip())
    # A copied reference must be representable by the wildcard parser.
    if len(name) > 200 or "__" in name or name.split("/")[-1].lower() == ".txt":
        raise ExpansionError("Invalid wildcard name")
    # Reject ambiguous or reserved Windows filenames on every platform.
    for part in name.split("/"):
        stem = part.split(".", 1)[0].rstrip().upper()
        if (part != part.strip() or part.endswith(".")
                or stem in ("CON", "PRN", "AUX", "NUL")
                or re.fullmatch(r"(?:COM|LPT)[1-9¹²³]", stem)):
            raise ExpansionError("Invalid wildcard file or folder name")
    return name


class WildcardLibrary:
    """Manage regular text files inside the configured wildcard directory."""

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
        if not isinstance(revision, str) or not revision:
            raise ExpansionError("Load the wildcard before saving")
        text, _ = _validated_text(text)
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


    def create(self, name, text):
        """Publish a new file atomically without replacing an existing name."""
        name = _new_name(name)
        text, encoded = _validated_text(text)
        with _LOCK:
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                if self.root.resolve(strict=True) != self.root:
                    raise ExpansionError("Wildcard directory changed")
                parent = self.root
                for part in name.split("/")[:-1]:
                    parent = parent / part
                    # Check both before and after mkdir, including junctions
                    # whose resolved path differs from the lexical path.
                    if parent.is_symlink() or parent.resolve() != parent:
                        raise ExpansionError("The editor does not modify symbolic links")
                    parent.mkdir(exist_ok=True)
                    if parent.is_symlink() or parent.resolve(strict=True) != parent:
                        raise ExpansionError("The editor does not modify symbolic links")
                path = parent / name.split("/")[-1]
                if path.exists() or path.is_symlink():
                    raise ExpansionError("Wildcard already exists. Load it to edit.")
                fd, temporary = tempfile.mkstemp(prefix=".forge-wildcard-", suffix=".tmp", dir=parent)
                try:
                    with os.fdopen(fd, "wb") as stream:
                        stream.write(encoded)
                        stream.flush()
                        os.fsync(stream.fileno())
                    if parent.resolve(strict=True) != parent:
                        raise ExpansionError("Wildcard directory changed")
                    # Windows rename refuses an existing destination. POSIX
                    # rename replaces it, so use a no-replace hard link there.
                    if os.name == "nt":
                        os.rename(temporary, path)
                    else:
                        os.link(temporary, path)
                finally:
                    try:
                        os.unlink(temporary)
                    except FileNotFoundError:
                        pass
                return name, text, _revision(encoded)
            except FileExistsError as exc:
                raise ExpansionError("Wildcard or folder already exists. Load an existing file to edit.") from exc
            except (OSError, RuntimeError) as exc:
                raise ExpansionError("Cannot create wildcard in the selected directory") from exc

    def remove(self, name, revision):
        """Remove only the loaded file revision; never delete directories."""
        if not isinstance(revision, str) or not revision:
            raise ExpansionError("Load the wildcard before removing it")
        with _LOCK:
            try:
                path = self._path(name)
                raw, _ = _read(path)
                if _revision(raw) != revision:
                    raise ExpansionError("Wildcard changed on disk. Reload it before removing.")
                path.unlink()
            except (OSError, UnicodeError) as exc:
                raise ExpansionError("Cannot remove wildcard") from exc
