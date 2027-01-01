"""Request-local disk history; only committed sections are readable."""
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from io import BytesIO
import re
import shutil

import numpy as np

from .plan import integer


@dataclass(frozen=True)
class ContextRecord:
    name: str
    value: np.ndarray


def _record_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", name):
        raise ValueError("Invalid context record name")
    # Windows device names are not valid filenames, even with an extension.
    if name.upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                        *(f"LPT{i}" for i in range(1, 10))}:
        raise ValueError("Reserved context record name")
    return name.lower() + ".npy"


class HistoryView:
    """Read one frame or typed context record at a time, not a full clip.

    Adapters must not retain unbounded arrays from successive reads. Context
    records are model-defined (e.g. packed latents, indices, anchor state).
    """
    def __init__(self, store):
        self._store = store

    @property
    def committed_sections(self):
        return self._store.committed_sections

    def read_frame(self, index):
        return self._store.read_frame(index)

    def read_context(self, section, name):
        return self._store.read_context(section, name)


class DiskHistory:
    """One append-only RGB spool plus optional per-section NumPy records.

    The raw spool follows generation order; playback uses Plan.location.
    No frame index table or frame list grows with clip length in RAM.
    The caller owns a private temporary directory and removes it on exit.
    """
    def __init__(self, root, plan, *, max_disk_bytes=None, reserve_bytes=0, admit_host):
        self.root = Path(root)
        self.plan = plan
        self.total_rgb = plan.request.frames * plan.request.frame_bytes
        if max_disk_bytes is not None:
            integer(max_disk_bytes, "max_disk_bytes")
        integer(reserve_bytes, "reserve_bytes", 0)
        self.max_disk_bytes = max_disk_bytes
        self.reserve_bytes = reserve_bytes
        self.admit_host = admit_host
        self.committed_sections = self.committed_frames = self.context_bytes = 0
        self._file = None
        self.view = HistoryView(self)

    def _room(self, *, staged_frames=0, staged_context=0, additional_context=0):
        # Reserve remaining raw output plus proposed context. Staged bytes
        # are already reflected in the filesystem's available space.
        remaining = self.total_rgb - (self.committed_frames + staged_frames) * self.plan.request.frame_bytes
        if (self.max_disk_bytes is not None and
                self.total_rgb + self.context_bytes + staged_context + additional_context > self.max_disk_bytes):
            raise OSError("Progressive video exceeds the configured scratch-byte budget")
        if remaining + additional_context + self.reserve_bytes > shutil.disk_usage(self.root).free:
            raise OSError("Insufficient scratch disk space for progressive video history")

    def __enter__(self):
        self._room()
        self._file = (self.root / "frames.rgb").open("w+b")
        return self

    def __exit__(self, *exc):
        if self._file is not None:
            self._file.close()
            self._file = None

    def _committed(self, index):
        if type(index) is not int or not 0 <= index < self.committed_sections:
            raise IndexError("Section has not been committed")

    def read_frame(self, index):
        section, record = self.plan.location(index)
        self._committed(section)
        self.admit_host(self.plan.request.frame_bytes, "progressive RGB frame")
        value = np.empty(self.plan.request.frame_shape, dtype=np.uint8)
        self._file.seek(record * value.nbytes)
        if self._file.readinto(memoryview(value).cast("B")) != value.nbytes:
            raise IOError("Truncated progressive video history")
        return value

    def read_context(self, section, name):
        self._committed(section)
        path = self.root / f"section-{section}" / _record_name(name)
        self.admit_host(path.stat().st_size, "progressive context record")
        return np.load(path, allow_pickle=False)

    @staticmethod
    def _iterator(stack, values):
        iterator = iter(values)
        close = getattr(iterator, "close", None)
        if close is not None:
            stack.callback(close)
        return iterator

    @staticmethod
    def _checked_items(iterator, check_cancelled):
        while True:
            # Advancing an adapter iterator can start expensive GPU work.
            check_cancelled()
            try:
                value = next(iterator)
            except StopIteration:
                check_cancelled()
                return
            check_cancelled()
            yield value
            del value

    def commit(self, section, result, check_cancelled):
        request = self.plan.request
        offset = self.committed_frames * request.frame_bytes
        pending = self.root / ".pending-context"
        written = payload = records = count = 0
        staged = False
        try:
            with ExitStack() as stack:
                # Own both iterators before any admission or staging failure.
                frames = self._iterator(stack, result.frames)
                contexts = self._iterator(stack, result.context)
                if section != self.plan.section(self.committed_sections):
                    raise ValueError("Section is not next in generation order")
                check_cancelled()
                self._room()
                pending.mkdir()
                staged = True
                for frame in self._checked_items(frames, check_cancelled):
                    if (count >= section.frames or not isinstance(frame, np.ndarray)
                            or frame.shape != request.frame_shape or frame.dtype != np.uint8):
                        raise ValueError("Unexpected progressive RGB frame count, shape or dtype")
                    # The adapter may read history while yielding frames. Seek
                    # explicitly because the read and write owner is shared.
                    self._file.seek(offset + count * request.frame_bytes)
                    if not frame.flags.c_contiguous:
                        self.admit_host(request.frame_bytes, "contiguous progressive frame")
                    self._file.write(memoryview(np.ascontiguousarray(frame)).cast("B"))
                    count += 1
                    del frame
                if count != section.frames:
                    raise ValueError("Section returned an incomplete frame sequence")
                self._file.flush()
                self._room(staged_frames=count)
                for record in self._checked_items(contexts, check_cancelled):
                    if not isinstance(record, ContextRecord):
                        raise ValueError("Invalid context record")
                    value = record.value
                    if (not isinstance(value, np.ndarray) or value.dtype.kind not in "buifc"
                            or not value.flags.c_contiguous or value.nbytes == 0):
                        raise ValueError("Context must be a nonempty contiguous numeric array")
                    payload += value.nbytes
                    if payload > self.plan.policy.context_bytes_per_section:
                        raise ValueError("Adapter exceeded its declared context payload budget")
                    path = pending / _record_name(record.name)
                    # Write a standard NPY header and the existing buffer.
                    # This accounts for metadata exactly before allocation.
                    header = BytesIO()
                    np.lib.format.write_array_header_2_0(header, np.lib.format.header_data_from_array_1_0(value))
                    size = header.tell() + value.nbytes
                    self._room(staged_frames=count, staged_context=written, additional_context=size)
                    with path.open("xb") as file:
                        file.write(header.getbuffer())
                        file.write(memoryview(value).cast("B"))
                    written += size
                    records += 1
                    del record, value, header
                check_cancelled()
                self._room(staged_frames=count, staged_context=written)
            check_cancelled()
            if records:
                pending.rename(self.root / f"section-{section.index}")
            else:
                pending.rmdir()
        except BaseException:
            if staged:
                try:
                    self._file.seek(offset)
                    self._file.truncate()
                    self._file.flush()
                finally:
                    shutil.rmtree(pending, ignore_errors=True)
            raise
        self.committed_frames += count
        self.context_bytes += written
        self.committed_sections += 1

    def playback(self, check_cancelled):
        if self.committed_sections != self.plan.count:
            raise RuntimeError("Cannot export incomplete progressive video")
        for index in range(self.plan.request.frames):
            check_cancelled()
            yield self.read_frame(index)
        check_cancelled()
