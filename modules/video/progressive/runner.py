"""Synchronous progressive runner; adapters own all model-specific sampling."""
from contextlib import AbstractContextManager, ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable, Protocol

import numpy as np

from modules.video.video_stream import encode_frames
from .history import ContextRecord, DiskHistory, HistoryView
from .plan import Plan, Section, SectionPolicy, VideoRequest


@dataclass(frozen=True)
class SectionResult:
    # Exact new output frames in chronological order, even for reverse jobs.
    # The adapter owns any latent geometry, overlap, padding and trimming.
    frames: Iterable[np.ndarray]
    context: Iterable[ContextRecord] = ()


class Session(Protocol):
    def generate(self, section: Section, history: HistoryView, check_cancelled) -> SectionResult: ...


class Adapter(Protocol):
    def policy(self, request: VideoRequest) -> SectionPolicy: ...
    def open(self, request: VideoRequest, plan: Plan) -> AbstractContextManager[Session]: ...


@dataclass(frozen=True)
class Progress:
    section: Section
    completed_frames: int
    total_frames: int
    completed_sections: int
    total_sections: int


@dataclass(frozen=True)
class Report:
    path: str
    frames: int
    sections: int
    seed: int


def _noop(*args):
    pass


def run_progressive(request, adapter, command, output_path, *, scratch_dir=None,
                    max_disk_bytes=None, reserve_bytes=0, check_cancelled=_noop, progress=_noop,
                    admit_host=None, resume_root=None, signature=None, prepare_export=None):
    """Run on the existing serialized generation worker, not a new GPU thread.

    The adapter must check cancellation inside long sampling operations and
    release all device/conditioning owners in its context manager, including
    on exceptions. The core never replays a failed section or changes quality.
    The caller supplies the existing raw RGB FFmpeg command (without output
    filename). A caller-owned locked resume_root retains committed sections;
    prepare_export may add model-defined audio inputs before final encoding.
    """
    if not isinstance(request, VideoRequest):
        raise TypeError("Expected a VideoRequest")
    output = Path(output_path).absolute()
    if not output.parent.is_dir() or output.is_dir():
        raise ValueError("Provide an output file in an existing directory")
    if isinstance(command, (str, bytes)):
        raise ValueError("Encoder command must be an argument sequence")
    try:
        command = tuple(command)
    except TypeError:
        raise ValueError("Encoder command must be an argument sequence") from None
    if (not command or any(not isinstance(arg, str) or "\x00" in arg for arg in command)
            or not command[0]):
        raise ValueError("Provide a valid encoder argument sequence")
    output_path = str(output)
    check_cancelled()
    policy = adapter.policy(request)
    if not isinstance(policy, SectionPolicy):
        raise TypeError("Adapter must return a SectionPolicy")
    plan = Plan(request, policy)
    if admit_host is None:
        from backend.memory.pressure.video_budget import require_host_room
        admit_host = require_host_room
    with ExitStack() as scratch:
        if resume_root is None:
            root = scratch.enter_context(TemporaryDirectory(prefix="forge-progressive-", dir=scratch_dir))
            store = DiskHistory(root, plan, max_disk_bytes=max_disk_bytes, reserve_bytes=reserve_bytes,
                                admit_host=admit_host)
        else:
            from .resume import PersistentHistory
            if not isinstance(signature, str) or not signature:
                raise ValueError("Persistent generation requires a settings fingerprint")
            store = PersistentHistory(resume_root, plan, signature=signature, max_disk_bytes=max_disk_bytes,
                                      reserve_bytes=reserve_bytes, admit_host=admit_host)
        history = scratch.enter_context(store)
        check_cancelled()
        if history.committed_sections < plan.count:
            with adapter.open(request, plan) as session:
                for index in range(history.committed_sections, plan.count):
                    section = plan.section(index)
                    check_cancelled()
                    result = session.generate(section, history.view, check_cancelled)
                    if not isinstance(result, SectionResult):
                        raise TypeError("Adapter must return a SectionResult")
                    history.commit(section, result, check_cancelled)
                    del result
                    progress(Progress(section, history.committed_frames, request.frames,
                                      history.committed_sections, plan.count))
        # Release the model session before starting output encoding.
        check_cancelled()
        if prepare_export is not None:
            export_dir = scratch.enter_context(TemporaryDirectory(prefix="forge-progressive-export-", dir=scratch_dir))
            command = prepare_export(history.view, plan, command, Path(export_dir), check_cancelled)

        def before_publish():
            check_cancelled()
            # The writer has consumed every frame and closed its subprocess.
            # Dispose of scratch before publication, so cleanup failure cannot
            # replace an earlier completed clip or report a false success.
            scratch.close()
            check_cancelled()

        with closing(history.playback(check_cancelled)) as frames:
            encode_frames(command, output_path, request.frame_shape, frames,
                          before_publish=before_publish)
    return Report(output_path, request.frames, plan.count, request.seed)
