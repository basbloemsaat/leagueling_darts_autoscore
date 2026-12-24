"""Recordings: continuous footage from every camera of a Board, for labeling
and evaluation. See ``docs/recording-format.md`` for what's on disk.

The Recorder is offered every FrameSet the engine processes and keeps about
``RECORDING_FPS`` of them. JPEG encoding and writing happen in a background
thread; if the disk can't keep up, frames are dropped rather than slowing
down detection.
"""

from __future__ import annotations

import io
import json
import logging
import queue
import re
import shutil
import tarfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

import cv2
import numpy as np

from leagueling_darts_autoscore._version import __version__
from leagueling_darts_autoscore.camera import Frame, FrameSet
from leagueling_darts_autoscore.change import Change
from leagueling_darts_autoscore.throw import format_timestamp

log = logging.getLogger(__name__)

FORMAT = 1
RECORDING_FPS = 4.0
JPEG_QUALITY = 90
MIN_FREE_BYTES = 1 << 30
"""A Recording stops before the disk has less than this free."""
MAX_QUEUED_FRAMES = 8

METADATA = "recording.json"
FRAMES = "frames.jsonl"
CHANGES = "changes.jsonl"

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
    ) -> None:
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
        self._frames = 0
        self._dropped = 0
        self._bytes = 0
        self._stopped = False
        self._stop_reason: str | None = None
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
        self._queue.put(("frames", frames))

    def add_change(self, change: Change) -> None:
        with self._lock:
            if self._stopped or self._start_at is None:
                return
        self._queue.put(("change", change))

    def status(self) -> RecorderStatus:
        with self._lock:
            return RecorderStatus(
                self.name, self._started, self._frames, self._dropped, self._bytes,
                self._stopped, self._stop_reason,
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
                    self._write_change(value)
                elif not self._write_frames(value):
                    break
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
                    frames=self._frames, dropped=self._dropped, bytes=self._bytes, stop_reason=self._stop_reason
                )
            self._write_metadata()
            log.info("Recording %s finished: %s, %d frames", self.name, self._stop_reason, self._frames)

    def _write_frames(self, frames: FrameSet) -> bool:
        """Writes one set of frames; returns False if the Recording must stop."""
        number = self._frames + 1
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
            self._frames = number
            self._bytes += written
        if number % 20 == 0 and shutil.disk_usage(self.directory).free < self._min_free:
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
        }


def read_info(directory: Path) -> RecordingInfo:
    try:
        metadata = json.loads((directory / METADATA).read_text())
    except (OSError, ValueError) as e:
        raise RecordingError(f"{directory.name} is not a readable Recording: {e}") from None
    size = metadata.get("bytes") if metadata.get("stopped") else None
    if not isinstance(size, int):
        size = sum(f.stat().st_size for f in directory.rglob("*") if f.is_file())
    return RecordingInfo(directory.name, metadata, size)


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


class RecordingTar:
    """A Recording as an uncompressed tar (JPEGs don't compress), whose size
    is known before it's written."""

    def __init__(self, directory: Path) -> None:
        self._files: list[tuple[Path, tarfile.TarInfo]] = []
        size = 2 * tarfile.BLOCKSIZE  # a tar ends with two empty blocks
        with tarfile.open(fileobj=io.BytesIO(), mode="w", format=tarfile.PAX_FORMAT, dereference=True) as tar:
            for path in sorted(directory.rglob("*")):
                if not path.is_file() or path.suffix == ".tmp":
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
