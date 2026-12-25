"""Recordings: continuous footage from every camera of a Board, for labeling
and evaluation. See ``docs/recording-format.md`` for what's on disk.

The Recorder is offered every FrameSet the engine processes and keeps about
``RECORDING_FPS`` of them. JPEG encoding and writing happen in a background
thread; if the disk can't keep up, frames are dropped rather than slowing
down detection. Frames in which nothing changed can be left out, so a Board
where nobody plays hardly writes anything.
"""

from __future__ import annotations

import io
import json
import logging
import os
import queue
import re
import shutil
import tarfile
import tempfile
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

import cv2
import numpy as np

from leagueling_darts_autoscore._version import __version__
from leagueling_darts_autoscore.camera import Frame, FrameSet
from leagueling_darts_autoscore.change import Change, DetectorConfig, prepare, same
from leagueling_darts_autoscore.throw import format_timestamp

log = logging.getLogger(__name__)

FORMAT = 1
RECORDING_FPS = 4.0
JPEG_QUALITY = 90
MIN_FREE_BYTES = 1 << 30
"""A Recording stops before the disk has less than this free."""
MAX_QUEUED_FRAMES = 8
UNCHANGED_KEPT = 4
"""If unchanged frames are left out: how many are kept after something
changed, enough for replaying change detection to see that it's over."""
UNCHANGED_INTERVAL = 60.0
"""And seconds between those that are kept after that. If the power fails, no more than this is missing."""
UNCHANGED_HELD = 2
"""And how many are kept just before something changes."""
MAXIMUM_LENGTH = "maximum length"
"""Why a Recording stopped, if a new one took over."""
INTERRUPTED = "interrupted"
"""Why a Recording stopped, if the power failed, say, and it was finished afterwards."""

METADATA = "recording.json"
FRAMES = "frames.jsonl"
CHANGES = "changes.jsonl"
DOWNLOADED = "downloaded"
"""Says when the Recording was last downloaded. It's only on the Board, not in the download."""

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


class RecordingError(Exception):
    """A Recording can't be started, found or removed; the message is meant for a person."""


def is_valid_name(name: str) -> bool:
    return bool(_NAME.match(name)) and not name.endswith(".tmp")


def frame_path(directory: Path, slot: int, number: int) -> Path:
    """Where frame ``number`` of camera slot ``slot`` (0-based) is stored."""
    return directory / f"cam{slot + 1}" / f"{number:06d}.jpg"


@dataclass(frozen=True, slots=True)
class RecorderStatus:
    name: str
    started: datetime
    frames: int
    dropped: int
    skipped: int
    bytes: int
    stopped: bool
    stop_reason: str | None


class Recorder:
    """Writes one Recording into a new directory ``root/name``."""

    def __init__(
        self,
        root: Path,
        name: str,
        metadata: dict[str, Any],
        slots: int,
        fps: float = RECORDING_FPS,
        min_free_bytes: int = MIN_FREE_BYTES,
        max_queued: int = MAX_QUEUED_FRAMES,
        first_frame: int = 1,
        skip_unchanged: DetectorConfig | None = None,
    ) -> None:
        """``first_frame`` is the number of its first frame: if it takes over
        from another Recording, the numbering goes on. If ``skip_unchanged``
        is given, most frames are left out in which nothing changed, going by
        its ``min_change``, as compaction does."""
        if not is_valid_name(name):
            raise RecordingError(f"invalid Recording name {name!r}")
        root.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(root).free
        if free < min_free_bytes:
            raise RecordingError(f"not enough disk space: {free / 1e9:.1f} GB free")
        self.directory = root / name
        try:
            self.directory.mkdir()
        except FileExistsError:
            raise RecordingError(f"a Recording called {name} already exists") from None
        for slot in range(slots):
            (self.directory / f"cam{slot + 1}").mkdir()

        self.name = name
        self._interval = 1 / fps
        self._min_free = min_free_bytes
        self._max_queued = max_queued
        self._started = datetime.now(UTC)
        self._start_at: float | None = None
        self._next_due = 0.0
        self._lock = threading.Lock()
        self._next_frame = first_frame
        self._frames = 0
        self._dropped = 0
        self._skipped = 0
        self._bytes = 0
        self._stopped = False
        self._stop_reason: str | None = None
        self._skip_unchanged = skip_unchanged
        # The current run of frames that are the same; only the writing thread uses these.
        self._reference: list[np.ndarray | None] | None = None
        """The first frame of the run, prepared for comparing."""
        self._run_length = 0
        """How many frames of the run there have been, since the last change that was over."""
        self._held: list[tuple[int, FrameSet]] = []
        """Its latest frames, which are only written if they turn out to be the last."""
        self._written_at = 0.0
        self._metadata = {
            "format": FORMAT,
            "leagueling_darts_autoscore_version": __version__,
            **metadata,
            "fps": fps,
            "started": format_timestamp(self._started),
            "stopped": None,
        }
        self._write_metadata()
        self._frames_file = open(self.directory / FRAMES, "a", encoding="utf-8")
        _lock_file(self._frames_file)  # until it's closed, also by a crash; see ``finish_interrupted``
        self._changes_file = open(self.directory / CHANGES, "a", encoding="utf-8")
        self._queue: queue.Queue[tuple[str, Any] | None] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name=f"recorder {name}", daemon=True)
        self._thread.start()
        log.info("started Recording %s", name)

    def offer(self, frames: FrameSet) -> None:
        """Keeps ``frames`` if a frame is due. Never blocks."""
        with self._lock:
            if self._stopped:
                return
            if self._start_at is None:
                self._start_at = self._next_due = frames.at
            if frames.at < self._next_due - 0.02:
                return
            self._next_due = max(self._next_due + self._interval, frames.at)
            if self._queue.qsize() >= self._max_queued:
                self._dropped += 1
                return
            number = self._next_frame
            self._next_frame += 1
        self._queue.put(("frames", (number, frames)))

    def add_change(self, change: Change) -> None:
        with self._lock:
            if self._stopped or self._start_at is None:
                return
        self._queue.put(("change", change))

    @property
    def next_frame(self) -> int:
        """The number the next frame gets."""
        with self._lock:
            return self._next_frame

    def status(self) -> RecorderStatus:
        with self._lock:
            return RecorderStatus(
                self.name, self._started, self._frames, self._dropped, self._skipped,
                self._bytes, self._stopped, self._stop_reason,
            )

    def stop(self, reason: str = "stopped") -> RecorderStatus:
        """Writes what's queued, finishes the Recording and returns its final status."""
        with self._lock:
            already = self._stopped
            self._stopped = True
            if self._stop_reason is None:
                self._stop_reason = reason
        if not already:
            self._queue.put(None)
        self._thread.join()
        return self.status()

    def _run(self) -> None:
        try:
            while (item := self._queue.get()) is not None:
                kind, value = item
                if kind == "change":
                    # The frames on either side of a change are kept: the last ones, and the next.
                    if not self._write_held():
                        break
                    self._run_length = 0
                    self._write_change(value)
                elif not self._keep(*value):
                    break
            else:
                self._write_held()
        except Exception as e:  # noqa: BLE001 - a full or broken disk must not take the engine down
            log.exception("Recording %s failed", self.name)
            with self._lock:
                self._stopped = True
                self._stop_reason = f"error: {e}"
        finally:
            self._frames_file.close()
            self._changes_file.close()
            self._metadata["stopped"] = format_timestamp(datetime.now(UTC))
            with self._lock:
                self._metadata.update(
                    frames=self._frames, dropped=self._dropped, skipped=self._skipped, bytes=self._bytes,
                    stop_reason=self._stop_reason,
                )
            self._write_metadata()
            log.info("Recording %s finished: %s, %d frames", self.name, self._stop_reason, self._frames)

    def _keep(self, number: int, frames: FrameSet) -> bool:
        """Writes one set of frames, unless nothing changed; returns False if the Recording must stop."""
        config = self._skip_unchanged
        if config is None:
            return self._write_frames(number, frames)
        images = [None if frame is None else prepare(frame.image, config) for frame in frames.frames]
        if self._reference is None or not same(self._reference, images, config):
            if not self._write_held():
                return False
            self._reference, self._run_length = images, 0
        self._run_length += 1
        if self._run_length <= UNCHANGED_KEPT or frames.at - self._written_at >= UNCHANGED_INTERVAL:
            self._skip_held(0)
            self._written_at = frames.at
            return self._write_frames(number, frames)
        self._held.append((number, frames))
        self._skip_held(UNCHANGED_HELD)
        return True

    def _write_held(self) -> bool:
        held, self._held = self._held, []
        return all(self._write_frames(number, frames) for number, frames in held)

    def _skip_held(self, keep: int) -> None:
        """Leaves out the frames held, except the latest ``keep``."""
        count = max(0, len(self._held) - keep)
        del self._held[:count]
        with self._lock:
            self._skipped += count

    def _write_frames(self, number: int, frames: FrameSet) -> bool:
        """Writes one set of frames; returns False if the Recording must stop."""
        written = 0
        captured: list[float | None] = []
        for slot, frame in enumerate(frames.frames):
            if frame is None:
                captured.append(None)
                continue
            ok, jpeg = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                raise OSError("could not encode frame as JPEG")
            frame_path(self.directory, slot, number).write_bytes(jpeg.tobytes())
            written += len(jpeg)
            captured.append(round(frame.captured_at - self._t0(), 4))
        line = {"frame": number, "t": round(frames.at - self._t0(), 4), "time": format_timestamp(frames.time),
                "cameras": captured}
        self._frames_file.write(json.dumps(line) + "\n")
        self._frames_file.flush()
        with self._lock:
            self._frames += 1
            self._bytes += written
        if self._frames % 20 == 0 and shutil.disk_usage(self.directory).free < self._min_free:
            log.warning("stopping Recording %s: the disk is almost full", self.name)
            with self._lock:
                self._stopped = True
                self._stop_reason = "disk almost full"
            return False
        return True

    def _write_change(self, change: Change) -> None:
        t0 = self._t0()
        line = {
            "kind": change.kind.value,
            "started": format_timestamp(change.started),
            "settled": format_timestamp(change.settled),
            "t_before": round(change.before.at - t0, 4),
            "t_after": round(change.after.at - t0, 4),
            "cameras": [
                None if c is None else {"changed": round(c.changed, 5), "motion": round(c.motion, 5),
                                        "box": list(c.box) if c.box else None}
                for c in change.cameras
            ],
        }
        self._changes_file.write(json.dumps(line) + "\n")
        self._changes_file.flush()

    def _t0(self) -> float:
        assert self._start_at is not None
        return self._start_at

    def _write_metadata(self) -> None:
        write_metadata(self.directory, self._metadata)


def write_metadata(directory: Path, metadata: dict[str, Any]) -> None:
    """Writes ``recording.json`` atomically, so a crash never leaves half a file."""
    path = directory / METADATA
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(metadata, indent=2) + "\n")
    tmp.replace(path)


@dataclass(frozen=True, slots=True)
class RecordingInfo:
    name: str
    metadata: dict[str, Any]
    bytes: int
    downloaded: str | None = None
    """When it was last downloaded completely."""

    @property
    def complete(self) -> bool:
        return self.metadata.get("stopped") is not None

    def to_json(self) -> dict[str, Any]:
        m = self.metadata
        return {
            "name": self.name,
            "board_number": m.get("board_number"),
            "started": m.get("started"),
            "stopped": m.get("stopped"),
            "frames": m.get("frames"),
            "bytes": self.bytes,
            "complete": self.complete,
            "stop_reason": m.get("stop_reason"),
            "compacted": m.get("compacted"),
            "skipped": m.get("skipped"),
            "downloaded": self.downloaded,
        }


def _read_metadata(directory: Path) -> dict[str, Any]:
    try:
        return json.loads((directory / METADATA).read_text())
    except (OSError, ValueError) as e:
        raise RecordingError(f"{directory.name} is not a readable Recording: {e}") from None


def read_info(directory: Path) -> RecordingInfo:
    metadata = _read_metadata(directory)
    size = metadata.get("bytes") if metadata.get("stopped") else None
    if not isinstance(size, int):
        size = sum(f.stat().st_size for f in directory.rglob("*") if f.is_file())
    try:
        downloaded = (directory / DOWNLOADED).read_text().strip() or None
    except (OSError, ValueError):
        downloaded = None
    return RecordingInfo(directory.name, metadata, size, downloaded)


def mark_downloaded(directory: Path) -> None:
    (directory / DOWNLOADED).write_text(format_timestamp(datetime.now(UTC)) + "\n")


def list_recordings(root: Path) -> list[RecordingInfo]:
    """Every Recording under ``root``, newest first."""
    if not root.is_dir():
        return []
    infos = []
    for directory in root.iterdir():
        if directory.is_dir() and is_valid_name(directory.name) and (directory / METADATA).exists():
            try:
                infos.append(read_info(directory))
            except RecordingError as e:
                log.warning("%s", e)
    return sorted(infos, key=lambda i: i.metadata.get("started") or "", reverse=True)


def find(root: Path, name: str) -> Path:
    if not is_valid_name(name) or not (root / name / METADATA).is_file():
        raise RecordingError(f"no Recording called {name!r}")
    return root / name


def delete(root: Path, name: str) -> None:
    shutil.rmtree(find(root, name))


# Recordings left behind when the engine stopped


def mark_to_compact(directory: Path) -> None:
    """Notes that a finished Recording is to be compacted, in case that's interrupted. Compacting removes the note."""
    write_metadata(directory, {**_read_metadata(directory), "to_compact": True})


def left_behind(root: Path) -> tuple[list[str], list[str]]:
    """The Recordings under ``root`` that were interrupted, and the finished
    ones that were to be compacted but weren't; each oldest first. Only for
    when nothing is being recorded: a Recording in progress looks interrupted."""
    found = []
    for directory in root.iterdir() if root.is_dir() else ():
        if is_valid_name(directory.name) and (directory / METADATA).is_file():
            try:
                metadata = _read_metadata(directory)
                found.append((metadata.get("started") or "", directory.name, metadata))
            except RecordingError as e:
                log.warning("%s", e)
    found.sort(key=lambda f: f[:2])
    return ([name for _, name, m in found if m.get("stopped") is None],
            [name for _, name, m in found if m.get("stopped") is not None and m.get("to_compact")])


def finish_interrupted(directory: Path, cancelled: Callable[[], bool] = lambda: False) -> bool:
    """Finishes a Recording that was interrupted, by a power cut say, as if it
    had been stopped after its last frame. What was only partly written is left
    out: the end of a file, and frames of which an image didn't reach the disk.

    Returns False if ``cancelled`` said to stop; then nothing has changed.
    Being interrupted itself does no harm, as ``recording.json`` is written last."""
    metadata = _read_metadata(directory)
    if metadata.get("stopped") is not None:
        return True
    with open(directory / FRAMES, "ab") as held:
        if not _lock_file(held):
            raise RecordingError(f"{directory.name} is still being recorded")
        frames: list[dict[str, Any]] = []
        size = found = 0
        for entry in _intact_lines(directory / FRAMES):
            if cancelled():
                return False
            found += 1
            try:
                number, _, _ = int(entry["frame"]), float(entry["t"]), datetime.fromisoformat(entry["time"])
                images = [_jpeg_size(frame_path(directory, slot, number))
                          for slot, captured in enumerate(entry["cameras"]) if captured is not None]
            except (KeyError, TypeError, ValueError):
                continue
            if 0 in images or (frames and number <= frames[-1]["frame"]):
                continue
            frames.append(entry)
            size += sum(images)
        # Of a change that was over after the last frame, there's no image of how it ended.
        end = frames[-1]["t"] + 1 / (metadata.get("fps") or RECORDING_FPS) if frames else float("-inf")
        changes = [c for c in _intact_lines(directory / CHANGES)
                   if isinstance(c.get("t_after"), int | float) and c["t_after"] <= end]
        write_lines(directory / FRAMES, [json.dumps(entry) + "\n" for entry in frames])
        write_lines(directory / CHANGES, [json.dumps(change) + "\n" for change in changes])
        metadata.update(stopped=frames[-1]["time"] if frames else metadata.get("started"), frames=len(frames),
                        dropped=None, skipped=None, bytes=size, stop_reason=INTERRUPTED)
        write_metadata(directory, metadata)
    log.info("finished %s, which was interrupted: %d frames, %d damaged", directory.name, len(frames),
             found - len(frames))
    return True


def _intact_lines(path: Path) -> Iterator[dict[str, Any]]:
    """The JSON objects in a file with one on each line, without those that were only partly written."""
    try:
        lines = path.read_bytes().splitlines()
    except FileNotFoundError:
        return
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict):
            yield entry


def _jpeg_size(path: Path) -> int:
    """The size of a JPEG file; 0 if it's missing or not all there."""
    try:
        with open(path, "rb") as f:
            if f.read(2) != b"\xff\xd8":
                return 0
            size = f.seek(-2, os.SEEK_END) + 2
            return size if f.read(2) == b"\xff\xd9" else 0
    except OSError:
        return 0


def _lock_file(file: IO[Any]) -> bool:
    """Locks a file until it's closed, or the process ends. False if something else has it locked."""
    try:
        import fcntl  # there's none on Windows, where Recordings can still be labeled
    except ImportError:
        return True
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    except OSError as e:  # some network file systems can't
        log.debug("can't lock files: %s", e)
    return True


def write_lines(path: Path, lines: list[str]) -> None:
    """Replaces a file at once, so a crash never leaves half of it."""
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


class RecordingTar:
    """A Recording as an uncompressed tar (JPEGs don't compress), whose size
    is known before it's written."""

    def __init__(self, directory: Path) -> None:
        self._files: list[tuple[Path, tarfile.TarInfo]] = []
        size = 2 * tarfile.BLOCKSIZE  # a tar ends with two empty blocks
        with tarfile.open(fileobj=io.BytesIO(), mode="w", format=tarfile.PAX_FORMAT, dereference=True) as tar:
            for path in sorted(directory.rglob("*")):
                if not path.is_file() or path.suffix == ".tmp" or path == directory / DOWNLOADED:
                    continue
                info = tar.gettarinfo(path, arcname=f"{directory.name}/{path.relative_to(directory)}")
                self._files.append((path, info))
                size += len(info.tobuf(tar.format, tar.encoding, tar.errors))
                size += _round_up(info.size, tarfile.BLOCKSIZE)
        self.size = _round_up(size, tarfile.RECORDSIZE)
        """In bytes."""

    def write(self, out: IO[bytes]) -> None:
        """Raises OSError if a file is gone, or shorter than it was."""
        with tarfile.open(fileobj=out, mode="w|", format=tarfile.PAX_FORMAT) as tar:
            for path, info in self._files:
                with open(path, "rb") as f:
                    tar.addfile(info, f)


def _round_up(size: int, unit: int) -> int:
    return (size + unit - 1) // unit * unit


def read_frames(directory: Path) -> Iterator[FrameSet]:
    """Replays a Recording as the FrameSets it was made from.

    Times are seconds since the start of the Recording, standing in for
    ``time.monotonic()``.
    """
    metadata = read_info(directory).metadata
    slots = len(metadata.get("cameras", [])) or None
    with open(directory / FRAMES, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            entry = json.loads(line)
            number = entry["frame"]
            frames: list[Frame | None] = []
            for slot, captured in enumerate(entry["cameras"]):
                image = _read_image(frame_path(directory, slot, number)) if captured is not None else None
                frames.append(None if image is None else Frame(image, captured, number))
            if slots is not None and len(frames) != slots:
                raise RecordingError(f"frame {number} has {len(frames)} cameras, expected {slots}")
            yield FrameSet(datetime.fromisoformat(entry["time"]), entry["t"], tuple(frames))


def _read_image(path: Path) -> np.ndarray | None:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        log.warning("missing or unreadable frame %s", path)
    return image
