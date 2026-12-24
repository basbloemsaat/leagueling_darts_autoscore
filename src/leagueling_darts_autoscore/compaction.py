"""Compaction: removes frames from a Recording where nothing happens.

Most of a Recording is the board standing still between Throws, and a long
run of frames that all look the same adds nothing for training or for
measuring accuracy. Compaction keeps at most ``keep`` frames of each such run:
its first and last, which are the frames just after and just before a change,
and others spread evenly between them.

Frames are "the same" as change detection sees it: in every camera, less than
``DetectorConfig.min_change`` of the view differs from the first frame of the
run. Comparing with the first frame rather than the previous one means slow
drift, such as daylight fading, still ends a run.

Frame numbers are identifiers, not positions: the frames that are kept keep
their numbers, so a compacted Recording has gaps in its numbering. Every frame
a Label refers to, and every frame a change in ``changes.jsonl`` is matched to,
is kept, so Labels and detected changes stay valid.

Compacting can be interrupted at any moment without harm: until the new
``frames.jsonl`` is in place nothing has changed, and after that there are
only images left over that nothing refers to, which compacting again removes.
The engine compacts each Recording when it stops, with a ``Compactor``.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import sys
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leagueling_darts_autoscore.change import DetectorConfig, difference, prepare
from leagueling_darts_autoscore.labels import FrameInfo, load, read_detected_changes, read_frame_index
from leagueling_darts_autoscore.recording import FRAMES, RecordingError, frame_path, read_info, write_metadata
from leagueling_darts_autoscore.throw import format_timestamp

log = logging.getLogger(__name__)

KEEP = 4
"""Frames kept of each run of frames that are the same."""

_JPEG = re.compile(r"^(\d+)\.jpg$")
_REDUCED = ((8, cv2.IMREAD_REDUCED_GRAYSCALE_8), (4, cv2.IMREAD_REDUCED_GRAYSCALE_4),
            (2, cv2.IMREAD_REDUCED_GRAYSCALE_2))


class Cancelled(Exception):
    """Compacting was stopped before anything was changed."""


@dataclass(frozen=True, slots=True)
class CompactionResult:
    name: str
    frames: int
    """Frames before compacting."""
    kept: int
    bytes_freed: int
    """For a dry run: what would be freed."""

    @property
    def removed(self) -> int:
        return self.frames - self.kept


def compact(
    directory: Path,
    keep: int = KEEP,
    config: DetectorConfig | None = None,
    dry_run: bool = False,
    force: bool = False,
    cancelled: Callable[[], bool] | None = None,
) -> CompactionResult:
    """Compacts the Recording in ``directory``. Unless ``force`` is set, it
    must have been stopped properly, so a Recording that is still being made
    is never touched. ``cancelled`` is asked now and then while the frames are
    compared; if it says so, ``Cancelled`` is raised and nothing is changed."""
    if keep < 2:
        raise ValueError("at least 2 frames of each run must be kept: its first and its last")
    config = config or DetectorConfig()
    info = read_info(directory)
    if not info.complete and not force:
        raise RecordingError(f"{info.name} is still being recorded, or was interrupted; "
                             "compact an interrupted Recording with --force")
    entries = _read_entries(directory)
    index = read_frame_index(directory)
    slots = len(info.metadata.get("cameras") or []) or (len(index[0].present) if index else 0)

    protected = _protected_frames(directory, index, slots)
    flag = _reduced_flag(info.metadata.get("resolution"), config.width)
    kept: set[int] = set()
    run: list[int] = []
    reference: list[np.ndarray | None] | None = None
    for entry in entries:
        if cancelled is not None and cancelled():
            raise Cancelled(info.name)
        images = _read_prepared(directory, entry, flag, config)
        if images is not None and reference is not None and _same(reference, images, config):
            run.append(entry["frame"])
            continue
        kept.update(_keep_of(run, keep))
        # A frame with an unreadable image is kept as it is, and starts no run.
        run, reference = [entry["frame"]], images
    kept.update(_keep_of(run, keep))
    kept.update(protected & {e["frame"] for e in entries})

    removed = [e["frame"] for e in entries if e["frame"] not in kept]
    freed = sum(_size(frame_path(directory, slot, n)) for n in removed for slot in range(slots))
    result = CompactionResult(info.name, len(entries), len(kept), freed)
    if dry_run:
        return result

    # frames.jsonl first: if this is interrupted, there are only JPEGs left
    # over that nothing refers to, and compacting again removes them.
    _write_lines(directory / FRAMES, [e["_line"] for e in entries if e["frame"] in kept])
    result = CompactionResult(info.name, len(entries), len(kept), _remove_unreferenced(directory, slots, kept))
    metadata = read_info(directory).metadata
    previous = metadata.get("compacted") or {}
    metadata["frames"] = len(kept)
    if info.complete:
        metadata["bytes"] = sum(f.stat().st_size for f in directory.rglob("*.jpg"))
    metadata["compacted"] = {
        "time": format_timestamp(datetime.now(UTC)),
        "keep": keep,
        "removed": previous.get("removed", 0) + result.removed,
    }
    write_metadata(directory, metadata)
    log.info("compacted %s: kept %d of %d frames", info.name, result.kept, result.frames)
    return result


def _keep_of(run: list[int], keep: int) -> list[int]:
    """The first and last frame of ``run``, and others spread evenly between them."""
    if len(run) <= keep:
        return run
    return [run[round(i * (len(run) - 1) / (keep - 1))] for i in range(keep)]


def _same(reference: list[np.ndarray | None], images: list[np.ndarray | None], config: DetectorConfig) -> bool:
    for a, b in zip(reference, images, strict=True):
        if (a is None) != (b is None):
            return False
        if a is None or b is None:
            continue
        if a.shape != b.shape or difference(a, b, config)[0] >= config.min_change:
            return False
    return True


def _read_prepared(directory: Path, entry: dict[str, Any], flag: int, config: DetectorConfig
                   ) -> list[np.ndarray | None] | None:
    """Each camera's image, ready for comparing; None if one can't be read."""
    images: list[np.ndarray | None] = []
    for slot, captured in enumerate(entry["cameras"]):
        if captured is None:
            images.append(None)
            continue
        image = cv2.imread(str(frame_path(directory, slot, entry["frame"])), flag)
        if image is None:
            return None
        images.append(prepare(image, config))
    return images


def _reduced_flag(resolution: Any, width: int) -> int:
    """Decoding JPEGs at a reduced size is several times faster, and they're
    shrunk to ``width`` for comparing anyway."""
    try:
        full = int(str(resolution).lower().partition("x")[0])
    except ValueError:
        return cv2.IMREAD_GRAYSCALE
    for factor, flag in _REDUCED:
        if full // factor >= width:
            return flag
    return cv2.IMREAD_GRAYSCALE


def _protected_frames(directory: Path, index: list[FrameInfo], slots: int) -> set[int]:
    """Frames that Labels, or changes the engine detected, refer to."""
    protected = set()
    for change in read_detected_changes(directory, index):
        protected.update(change.key)
    labels = load(directory, slots)
    for label in labels.changes:
        protected.update(label.key)
    for slot in labels.calibrations:
        protected.update(c.frame for c in slot)
    return protected


def _read_entries(directory: Path) -> list[dict[str, Any]]:
    entries = []
    try:
        with open(directory / FRAMES, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    entry = json.loads(line)
                    entry["_line"] = line if line.endswith("\n") else line + "\n"
                    entries.append(entry)
    except (OSError, ValueError) as e:
        raise RecordingError(f"{directory.name}: {FRAMES} can't be read: {e}") from None
    numbers = [e.get("frame") for e in entries]
    if any(not isinstance(n, int) for n in numbers) or numbers != sorted(set(numbers)):
        raise RecordingError(f"{directory.name}: the frame numbers in {FRAMES} don't keep going up")
    return entries


def _write_lines(path: Path, lines: list[str]) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.writelines(lines)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def _remove_unreferenced(directory: Path, slots: int, kept: set[int]) -> int:
    freed = 0
    for slot in range(slots):
        folder = directory / f"cam{slot + 1}"
        if not folder.is_dir():
            continue
        for path in folder.iterdir():
            match = _JPEG.match(path.name)
            if match and int(match.group(1)) not in kept:
                freed += _size(path)
                path.unlink()
    return freed


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


class Compactor:
    """Compacts Recordings one at a time in a background thread, at low
    priority, so live detection keeps the CPU it needs."""

    def __init__(self, root: Path, keep: int = KEEP, config: DetectorConfig | None = None) -> None:
        self.root = root
        self.keep = keep
        self.config = config
        self._queue: queue.Queue[tuple[str, bool] | None] = queue.Queue()
        self._lock = threading.Lock()
        self._pending: list[str] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="compactor", daemon=True)
        self._thread.start()

    def submit(self, name: str, force: bool = False) -> None:
        """Compacts Recording ``name`` once the ones before it are done.
        ``force`` compacts it even if it was interrupted."""
        with self._lock:
            if name in self._pending:
                return
            self._pending.append(name)
        self._queue.put((name, force))

    def busy(self) -> list[str]:
        """Recordings that are being compacted or waiting for it."""
        with self._lock:
            return list(self._pending)

    def stop(self) -> None:
        """Stops straight away, leaving the Recording being compacted as it was."""
        self._stop.set()
        self._queue.put(None)
        self._thread.join()

    def _run(self) -> None:
        _lower_priority()
        while (item := self._queue.get()) is not None and not self._stop.is_set():
            name, force = item
            try:
                compact(self.root / name, self.keep, self.config, force=force, cancelled=self._stop.is_set)
            except Cancelled:
                log.info("stopped compacting %s; it's left as it was", name)
            except Exception:  # noqa: BLE001 - one bad Recording mustn't stop the others being compacted
                log.exception("could not compact %s", name)
            finally:
                with self._lock:
                    self._pending.remove(name)


def _lower_priority() -> None:
    """Lowers the priority of the calling thread. On Linux, each thread has a
    priority of its own; elsewhere this would lower the whole process."""
    if not sys.platform.startswith("linux"):
        return
    try:
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 19)
    except OSError:
        log.debug("could not lower the priority of compacting", exc_info=True)
