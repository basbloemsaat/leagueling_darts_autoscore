"""Labels: a person's record of what really happened in a Recording, made with
``leagueling_darts_autoscore label`` for training (roadmap step 5) and for measuring accuracy
(step 7). The file format is described in ``docs/labeling.md``.

For every change the engine detected while recording, and for any it missed,
the Labels say what it really was: one or more Throws, a Takeout, a change of
lighting or camera position, or nothing that matters. For each Throw they give
its true Score and where its tip is in each camera's image. For each camera
they give where the Calibration points are, from which the labeling tool
suggests a Score for a tip and guesses where the tip is in the other cameras.

Frames are identified by their number in the Recording, and pixel positions
are measured from the top-left corner of the full-resolution image, so the
centre of the top-left pixel is at (0.5, 0.5).
"""

from __future__ import annotations

import bisect
import json
import math
import os
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import cv2

from leagueling_darts_autoscore._parsing import is_int
from leagueling_darts_autoscore.calibration import CALIBRATION_POINTS, Calibration, CalibrationError, Pixel
from leagueling_darts_autoscore.change import ChangeKind
from leagueling_darts_autoscore.colours import find_board
from leagueling_darts_autoscore.geometry import POINT_DIAMETER, Position, score_at
from leagueling_darts_autoscore.recording import CHANGES, FRAMES, RecordingError, frame_path, list_recordings, read_info
from leagueling_darts_autoscore.score import Bed, Score, ScoreError

FORMAT = 1
LABELS = "labels.json"
DISAGREEMENT = 4.0
"""When cameras put the same tip more than this many mm apart, something is
wrong: a misplaced tip, or a Calibration that's off. A treble is 8 mm wide."""
BULL_TOLERANCE = 2.0
"""A Calibration that puts the middle of the bull more than this many mm from where it was clicked is off."""
HIDDEN = "hidden"
"""A tip that can't be seen in a camera's image, because something is in the way or it's out of view."""


class LabelError(ValueError):
    """Labels that don't make sense; the message is meant for a person."""


class LabelKind(StrEnum):
    """What a change on the board really was."""

    THROW = "throw"
    TAKEOUT = "takeout"
    SCENE = "scene"
    """The lighting changed or a camera moved."""
    NONE = "none"
    """Nothing that matters: someone walked past, a dart wobbled, or the engine was wrong."""


Tip = Pixel | Literal["hidden"] | None
"""Where a Throw's tip is in one camera's image: the middle of the circle where
its point enters the board (ADR 0013); ``"hidden"`` if it can't be seen there;
None if that hasn't been labeled yet or the camera has no image."""


# The labels themselves


@dataclass(frozen=True, slots=True)
class ThrowLabel:
    score: Score | None
    """None until the labeler has said what it is."""
    tips: tuple[Tip, ...]
    """Per camera slot."""

    def is_done(self, present: Sequence[bool]) -> bool:
        """Whether it has a Score and a tip, or "hidden", in every camera that has an image."""
        return self.score is not None and all(tip is not None for tip, p in zip(self.tips, present, strict=True) if p)

    def to_json(self) -> dict[str, Any]:
        return {
            "segment": None if self.score is None else self.score.segment,
            "bed": None if self.score is None else self.score.bed.value,
            "tips": [list(t) if isinstance(t, tuple) else t for t in self.tips],
        }

    @classmethod
    def from_json(cls, data: Any, slots: int) -> ThrowLabel:
        data = _object(data, "a Throw")
        segment, bed = data.get("segment"), data.get("bed")
        if segment is None and bed is None:
            score = None
        else:
            try:
                score = Score(segment, Bed(bed))
            except ValueError as e:
                if isinstance(e, ScoreError):
                    raise LabelError(str(e)) from None
                raise LabelError(f"bed must be one of {', '.join(b.value for b in Bed)}, got {bed!r}") from None
        tips = data.get("tips", [None] * slots)
        if not isinstance(tips, list) or len(tips) != slots:
            raise LabelError(f"a Throw needs a tip for each of the {slots} cameras (null if there is none)")
        return cls(score, tuple(_tip(t) for t in tips))


@dataclass(frozen=True, slots=True)
class ChangeLabel:
    """What really happened between two frames of a Recording."""

    before: int
    """The last still frame before the change."""
    after: int
    """The first still frame after it."""
    kind: LabelKind
    throws: tuple[ThrowLabel, ...] = ()
    """Each dart that landed, if ``kind`` is THROW: usually one, but two darts
    that land close together in time make a single change."""

    def __post_init__(self) -> None:
        if not (is_int(self.before) and is_int(self.after) and 1 <= self.before < self.after):
            raise LabelError(f"frames must be numbers with before < after, got {self.before!r} and {self.after!r}")
        if (self.kind == LabelKind.THROW) != bool(self.throws):
            raise LabelError("a change is a throw if and only if it has Throws")

    @property
    def key(self) -> tuple[int, int]:
        return self.before, self.after

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {"before": self.before, "after": self.after, "kind": self.kind.value}
        if self.throws:
            data["throws"] = [t.to_json() for t in self.throws]
        return data

    @classmethod
    def from_json(cls, data: Any, slots: int) -> ChangeLabel:
        data = _object(data, "a change")
        try:
            kind = LabelKind(data.get("kind"))
        except ValueError:
            raise LabelError(f"kind must be one of {', '.join(LabelKind)}, got {data.get('kind')!r}") from None
        throws = data.get("throws", [])
        if not isinstance(throws, list):
            raise LabelError("throws must be a list")
        return cls(data.get("before"), data.get("after"), kind,  # type: ignore[arg-type]
                   tuple(ThrowLabel.from_json(t, slots) for t in throws))


@dataclass(frozen=True, slots=True)
class CalibrationLabel:
    """Where the Calibration points are in one camera's image, from ``frame``
    on, until the next CalibrationLabel for that camera."""

    frame: int
    points: tuple[Pixel | None, ...]
    """One per Calibration point (see ``leagueling_darts_autoscore.calibration``); None where it can't be seen."""
    accepted: frozenset[int] = frozenset()
    """The points nobody placed: they were accepted where the tool proposed
    them. They follow from the others, so the Calibration isn't fitted to them."""
    bull: Pixel | None = None
    """The middle of the bull, if it was clicked. The Calibration isn't fitted
    to it, so it shows whether the Calibration is right in the middle of the board."""

    def __post_init__(self) -> None:
        if not is_int(self.frame) or self.frame < 1:
            raise LabelError(f"frame must be a number from 1, got {self.frame!r}")
        if len(self.points) != len(CALIBRATION_POINTS):
            raise LabelError(f"a Calibration needs {len(CALIBRATION_POINTS)} points (null where it can't be seen)")
        if not all(is_int(i) and 0 <= i < len(self.points) and self.points[i] is not None for i in self.accepted):
            raise LabelError("accepted must list numbers of Calibration points that have a position")

    @property
    def placed(self) -> tuple[Pixel | None, ...]:
        """The points a person placed, which the Calibration is fitted to; None for the others."""
        return tuple(None if i in self.accepted else p for i, p in enumerate(self.points))

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {"frame": self.frame, "points": [None if p is None else list(p) for p in self.points]}
        if self.accepted:
            data["accepted"] = sorted(self.accepted)
        if self.bull is not None:
            data["bull"] = list(self.bull)
        return data

    @classmethod
    def from_json(cls, data: Any) -> CalibrationLabel:
        data = _object(data, "a Calibration")
        points = data.get("points")
        if not isinstance(points, list):
            raise LabelError("points must be a list")
        accepted = data.get("accepted", [])
        if not isinstance(accepted, list) or not all(is_int(i) for i in accepted):
            raise LabelError("accepted must be a list of numbers")
        bull = data.get("bull")
        return cls(data.get("frame"), tuple(None if p is None else _pixel(p) for p in points),  # type: ignore[arg-type]
                   frozenset(accepted), None if bull is None else _pixel(bull))


@dataclass(frozen=True, slots=True)
class Labels:
    """Everything labeled in one Recording."""

    slots: int
    complete: bool = False
    """The labeler has been through the whole Recording, so every Throw in it
    is labeled, including any the engine missed."""
    calibrations: tuple[tuple[CalibrationLabel, ...], ...] = ()
    """Per camera slot, in order of frame."""
    changes: tuple[ChangeLabel, ...] = ()
    """In order of frame."""

    def __post_init__(self) -> None:
        calibrations = self.calibrations or ((),) * self.slots
        if len(calibrations) != self.slots:
            raise LabelError(f"expected Calibrations for {self.slots} cameras, got {len(calibrations)}")
        sorted_calibrations = []
        for slot, labels in enumerate(calibrations):
            frames = [c.frame for c in labels]
            if len(set(frames)) != len(frames):
                raise LabelError(f"camera {slot + 1} has two Calibrations for the same frame")
            sorted_calibrations.append(tuple(sorted(labels, key=lambda c: c.frame)))
        keys = [c.key for c in self.changes]
        if len(set(keys)) != len(keys):
            raise LabelError("two changes have the same frames")
        for change in self.changes:
            for throw in change.throws:
                if len(throw.tips) != self.slots:
                    raise LabelError(f"a Throw needs a tip for each of the {self.slots} cameras")
        object.__setattr__(self, "calibrations", tuple(sorted_calibrations))
        object.__setattr__(self, "changes", tuple(sorted(self.changes, key=lambda c: (c.after, c.before))))

    def change(self, before: int, after: int) -> ChangeLabel | None:
        return next((c for c in self.changes if c.key == (before, after)), None)

    def with_change(self, change: ChangeLabel) -> Labels:
        """Adds ``change``, replacing any label for the same frames."""
        return replace(self, changes=(*(c for c in self.changes if c.key != change.key), change))

    def without_change(self, before: int, after: int) -> Labels:
        return replace(self, changes=tuple(c for c in self.changes if c.key != (before, after)))

    def with_calibration(self, slot: int, calibration: CalibrationLabel) -> Labels:
        """Adds ``calibration`` for camera ``slot`` (0-based), replacing any for the same frame."""
        calibrations = list(self.calibrations)
        calibrations[slot] = (*(c for c in calibrations[slot] if c.frame != calibration.frame), calibration)
        return replace(self, calibrations=tuple(calibrations))

    def without_calibration(self, slot: int, frame: int) -> Labels:
        calibrations = list(self.calibrations)
        calibrations[slot] = tuple(c for c in calibrations[slot] if c.frame != frame)
        return replace(self, calibrations=tuple(calibrations))

    def to_json(self) -> dict[str, Any]:
        return {
            "format": FORMAT,
            "complete": self.complete,
            "calibrations": [[c.to_json() for c in slot] for slot in self.calibrations],
            "changes": [c.to_json() for c in self.changes],
        }

    @classmethod
    def from_json(cls, data: Any, slots: int) -> Labels:
        data = _object(data, "Labels")
        if data.get("format") != FORMAT:
            raise LabelError(f"unknown Labels format {data.get('format')!r}; "
                             f"this leagueling darts autoscore reads format {FORMAT}")
        complete = data.get("complete", False)
        if not isinstance(complete, bool):
            raise LabelError("complete must be true or false")
        calibrations = data.get("calibrations", [[] for _ in range(slots)])
        changes = data.get("changes", [])
        if not isinstance(calibrations, list) or not all(isinstance(c, list) for c in calibrations):
            raise LabelError("calibrations must be a list for each camera")
        if not isinstance(changes, list):
            raise LabelError("changes must be a list")
        return cls(
            slots,
            complete,
            tuple(tuple(CalibrationLabel.from_json(c) for c in slot) for slot in calibrations),
            tuple(ChangeLabel.from_json(c, slots) for c in changes),
        )


def _object(data: Any, what: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise LabelError(f"{what} must be a JSON object, got {data!r}")
    return data


def _pixel(value: Any) -> Pixel:
    if (isinstance(value, list) and len(value) == 2
            and all(isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) for v in value)):
        return float(value[0]), float(value[1])
    raise LabelError(f"a position in an image must be [x, y], got {value!r}")


def _tip(value: Any) -> Tip:
    if value is None or value == HIDDEN:
        return value
    return _pixel(value)


def load(directory: Path, slots: int) -> Labels:
    """The Labels stored with a Recording; empty ones if it has none yet."""
    path = directory / LABELS
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return Labels(slots)
    except (OSError, ValueError) as e:
        raise LabelError(f"{path} can't be read: {e}") from None
    try:
        return Labels.from_json(data, slots)
    except LabelError as e:
        raise LabelError(f"{path}: {e}") from None


def save(directory: Path, labels: Labels) -> None:
    """Writes the Labels next to the Recording atomically, so a crash never leaves half a file."""
    path = directory / LABELS
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=LABELS, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(labels.to_json(), f, indent=1)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


# What the Recording itself says


@dataclass(frozen=True, slots=True)
class FrameInfo:
    number: int
    t: float
    present: tuple[bool, ...]
    """Per camera slot: whether there's an image."""


@dataclass(frozen=True, slots=True)
class DetectedChange:
    """A change the engine detected while recording, moved onto recorded frames."""

    before: int
    after: int
    kind: ChangeKind
    settled: str
    boxes: tuple[tuple[int, int, int, int] | None, ...]
    """Per camera slot: where it changed, as x, y, width, height in pixels."""

    @property
    def key(self) -> tuple[int, int]:
        return self.before, self.after

    def to_json(self) -> dict[str, Any]:
        return {"before": self.before, "after": self.after, "kind": self.kind.value, "settled": self.settled,
                "boxes": [None if b is None else list(b) for b in self.boxes]}


def read_frame_index(directory: Path) -> list[FrameInfo]:
    frames = []
    try:
        with open(directory / FRAMES, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    entry = json.loads(line)
                    present = tuple(c is not None for c in entry["cameras"])
                    frames.append(FrameInfo(entry["frame"], entry["t"], present))
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise RecordingError(f"{directory.name}: {FRAMES} can't be read: {e}") from None
    return frames


def read_detected_changes(directory: Path, frames: Sequence[FrameInfo]) -> list[DetectedChange]:
    """The changes in ``changes.jsonl``, each from the nearest recorded frame
    at or before it started to the nearest at or after it settled."""
    if len(frames) < 2:
        return []
    times = [f.t for f in frames]
    changes = []
    try:
        with open(directory / CHANGES, encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as e:
        raise RecordingError(f"{directory.name}: {CHANGES} can't be read: {e}") from None
    for entry in lines:
        try:
            before = max(0, bisect.bisect_right(times, entry["t_before"] + 1e-6) - 1)
            after = min(len(frames) - 1, bisect.bisect_left(times, entry["t_after"] - 1e-6))
            if after <= before:
                if before == len(frames) - 1:
                    continue  # it happened as the Recording ended
                after = before + 1
            boxes = tuple(None if c is None or not c.get("box") else tuple(c["box"]) for c in entry["cameras"])
            changes.append(DetectedChange(frames[before].number, frames[after].number, ChangeKind(entry["kind"]),
                                          entry["settled"], boxes))  # type: ignore[arg-type]
        except (KeyError, TypeError, ValueError) as e:
            raise RecordingError(f"{directory.name}: {CHANGES} has an entry that can't be read: {e}") from None
    return changes


# A Recording with its Labels


@dataclass(frozen=True, slots=True)
class Progress:
    throws: int
    """Throws with a Score and every tip labeled."""
    unfinished: int
    """Throws still missing their Score or a tip."""
    to_review: int
    """Changes the engine detected that haven't been labeled yet."""
    complete: bool

    def to_json(self) -> dict[str, Any]:
        return {"throws": self.throws, "unfinished": self.unfinished, "to_review": self.to_review,
                "complete": self.complete}


class RecordingLabels:
    """A Recording and its Labels, for the labeling tool. Changes are saved straight away."""

    def __init__(self, directory: Path) -> None:
        info = read_info(directory)
        self.directory = directory
        self.name = info.name
        self.metadata = info.metadata
        self.frames = read_frame_index(directory)
        self._frames = {f.number: f for f in self.frames}
        cameras = self.metadata.get("cameras")
        self.slots = len(cameras) if cameras else len(self.frames[0].present) if self.frames else 3
        self.detected = read_detected_changes(directory, self.frames)
        self._lock = threading.Lock()
        self._sizes: dict[int, tuple[int, int] | None] = {}
        self._fits: dict[tuple[int, CalibrationLabel], Calibration] = {}
        self._labels = load(directory, self.slots)
        self._calibrations = self._fit_calibrations(self._labels)

    @property
    def labels(self) -> Labels:
        with self._lock:
            return self._labels

    def image_path(self, frame: int, slot: int) -> Path:
        info = self._frame(frame)
        if not 0 <= slot < self.slots or not info.present[slot]:
            raise LabelError(f"camera {slot + 1} has no image at frame {frame}")
        return frame_path(self.directory, slot, frame)

    # Changing the Labels

    def put_change(self, data: Any) -> None:
        change = ChangeLabel.from_json(data, self.slots)
        self._frame(change.before)
        after = self._frame(change.after)
        for throw in change.throws:
            for slot, tip in enumerate(throw.tips):
                if tip is not None and not after.present[slot]:
                    raise LabelError(f"camera {slot + 1} has no image at frame {change.after}")
        self._update(lambda labels: labels.with_change(change))

    def delete_change(self, before: int, after: int) -> None:
        self._update(lambda labels: labels.without_change(before, after))

    def put_calibration(self, slot: int, data: Any) -> None:
        calibration = CalibrationLabel.from_json(data)
        self._check_slot(slot)
        if not self._frame(calibration.frame).present[slot]:
            raise LabelError(f"camera {slot + 1} has no image at frame {calibration.frame}")
        if sum(p is not None for p in calibration.points):
            try:
                fitted = self._fit(slot, calibration)
            except CalibrationError as e:
                raise LabelError(str(e)) from None
            calibration = _move_accepted(calibration, fitted)
        self._update(lambda labels: labels.with_calibration(slot, calibration))

    def find_calibration(self, slot: int, frame: int, twenty: Pixel) -> None:
        """Calibrates camera ``slot`` at ``frame`` by the board's colours (see
        ``leagueling_darts_autoscore.colours``), given that the 20 is at pixel ``twenty``.
        Its Calibration points count as placed, so they can be corrected like any others."""
        self._check_slot(slot)
        image = cv2.imread(str(frame_path(self.directory, slot, frame))) if self._frame(frame).present[slot] else None
        if image is None:
            raise LabelError(f"camera {slot + 1} has no image at frame {frame}")
        height, width = image.shape[:2]
        try:
            calibration = find_board(image).with_twenty_at(twenty)
        except CalibrationError as e:
            raise LabelError(str(e)) from None
        points = []
        for position in CALIBRATION_POINTS:
            pixel = calibration.to_image(position)
            seen = pixel is not None and 0 <= pixel[0] <= width and 0 <= pixel[1] <= height
            points.append([round(pixel[0], 1), round(pixel[1], 1)] if seen else None)
        with self._lock:
            earlier = next((c for c in self._labels.calibrations[slot] if c.frame == frame), None)
        bull = None if earlier is None or earlier.bull is None else list(earlier.bull)
        self.put_calibration(slot, {"frame": frame, "points": points, "bull": bull})

    def delete_calibration(self, slot: int, frame: int) -> None:
        self._check_slot(slot)
        self._update(lambda labels: labels.without_calibration(slot, frame))

    def set_complete(self, complete: bool) -> None:
        self._update(lambda labels: replace(labels, complete=complete))

    def _update(self, change) -> None:
        with self._lock:
            labels = change(self._labels)
            save(self.directory, labels)
            self._labels = labels
            self._calibrations = self._fit_calibrations(labels)

    # Calibration

    def _fit_calibrations(self, labels: Labels) -> list[list[tuple[int, Calibration]]]:
        fitted: list[list[tuple[int, Calibration]]] = []
        for slot, slot_labels in enumerate(labels.calibrations):
            entries = []
            for label in slot_labels:
                try:
                    entries.append((label.frame, self._fit(slot, label)))
                except CalibrationError:
                    pass
            fitted.append(entries)
        return fitted

    def _fit(self, slot: int, label: CalibrationLabel) -> Calibration:
        """The Calibration that follows from ``label``, corrected for the lens
        if enough points were placed. Raises CalibrationError if there's none."""
        key = slot, label
        if key not in self._fits:
            self._fits[key] = Calibration.from_points(label.placed, self.image_size(slot, label.frame))
        return self._fits[key]

    def image_size(self, slot: int, frame: int) -> tuple[int, int] | None:
        """Width and height of camera ``slot``'s images, which are all the same
        size. Read from an image, as a camera may not give the resolution asked for."""
        if slot not in self._sizes:
            image = cv2.imread(str(frame_path(self.directory, slot, frame)), cv2.IMREAD_GRAYSCALE)
            if image is None:
                return None
            self._sizes[slot] = image.shape[1], image.shape[0]
        return self._sizes[slot]

    def calibration_at(self, slot: int, frame: int) -> Calibration | None:
        """Camera ``slot``'s Calibration at ``frame``: the latest one from
        before it, or the first one if there's none before it."""
        with self._lock:
            entries = self._calibrations[slot]
        if not entries:
            return None
        before = [c for f, c in entries if f <= frame]
        return before[-1] if before else entries[0][1]

    def locate(self, frame: int, slot: int, x: float, y: float) -> dict[str, Any]:
        """What a tip at pixel (x, y) in camera ``slot`` at ``frame`` would be:
        its position on the board, its Score, and where it would appear in
        each camera. Nulls for whatever has no Calibration."""
        self._check_slot(slot)
        info = self._frame(frame)
        calibration = self.calibration_at(slot, frame)
        position = calibration.to_board(x, y) if calibration else None
        cameras: list[list[float] | None] = []
        for other in range(self.slots):
            other_calibration = self.calibration_at(other, frame) if info.present[other] else None
            pixel = other_calibration.to_image(position) if other_calibration and position else None
            cameras.append(None if pixel is None else [round(pixel[0], 1), round(pixel[1], 1)])
        return {
            "position": None if position is None else [round(position.x, 1), round(position.y, 1)],
            "score": None if position is None else _score_json(score_at(*position)),
            "cameras": cameras,
        }

    # What the labeling tool shows

    def info(self) -> dict[str, Any]:
        """What doesn't change while labeling."""
        m = self.metadata
        return {
            "name": self.name,
            "board_number": m.get("board_number"),
            "started": m.get("started"),
            "resolution": m.get("resolution"),
            "slots": self.slots,
            "point_diameter": POINT_DIAMETER,
            "compacted": m.get("compacted") is not None,
            "frames": {
                "count": len(self.frames),
                "numbers": [f.number for f in self.frames],  # they only go up; compacting leaves gaps
                "t": [f.t for f in self.frames],
                "missing": [[f.number for f in self.frames if not f.present[s]] for s in range(self.slots)],
            },
            "detected": [d.to_json() for d in self.detected],
        }

    def progress(self) -> Progress:
        labels = self.labels
        labeled = {c.key for c in labels.changes}
        done = unfinished = 0
        for change in labels.changes:
            present = self.present(change.after)
            for throw in change.throws:
                if throw.is_done(present):
                    done += 1
                else:
                    unfinished += 1
        to_review = sum(d.key not in labeled for d in self.detected)
        return Progress(done, unfinished, to_review, labels.complete)

    def state(self) -> dict[str, Any]:
        """The Labels, with what follows from them: every change in order,
        what's known about each Throw from each camera's tip, and which darts
        were already in the board."""
        labels = self.labels
        detected = {d.key: d for d in self.detected}
        keys = sorted(set(detected) | {c.key for c in labels.changes}, key=lambda k: (k[1], k[0]))
        items = []
        on_board: list[dict[str, Any]] = []
        for key in keys:
            label = labels.change(*key)
            found = detected.get(key)
            kind = label.kind.value if label else found.kind.value if found else None
            item: dict[str, Any] = {
                "before": key[0],
                "after": key[1],
                "detected": None if found is None else found.to_json(),
                "label": None if label is None else self._derive(label),
                "on_board": list(on_board),
            }
            items.append(item)
            # A Takeout the engine detected counts until the labeler says otherwise;
            # a throw it detected only counts once it's labeled.
            if kind == LabelKind.TAKEOUT:
                on_board = []
            elif label is not None and label.kind == LabelKind.THROW:
                on_board.extend({"after": key[1], **t.to_json()} for t in label.throws)
        calibrations = []
        for slot, slot_labels in enumerate(labels.calibrations):
            calibrations.append([self._derive_calibration(slot, c) for c in slot_labels])
        return {
            "complete": labels.complete,
            "progress": self.progress().to_json(),
            "items": items,
            "calibrations": calibrations,
        }

    def _derive(self, change: ChangeLabel) -> dict[str, Any]:
        data = change.to_json()
        present = self.present(change.after)
        throws = []
        for throw, throw_data in zip(change.throws, data.get("throws", []), strict=True):
            positions = []
            for slot, tip in enumerate(throw.tips):
                calibration = self.calibration_at(slot, change.after) if isinstance(tip, tuple) else None
                position = calibration.to_board(*tip) if calibration and isinstance(tip, tuple) else None
                positions.append(position)
            cameras = [None if p is None else {"position": [round(p.x, 1), round(p.y, 1)],
                                               "score": _score_json(score_at(*p))} for p in positions]
            known = [p for p in positions if p is not None]
            suggested = spread = None
            expected: list[list[float] | None] = [None] * self.slots
            if known:
                mean = (sum(p.x for p in known) / len(known), sum(p.y for p in known) / len(known))
                suggested = _score_json(score_at(*mean))
                spread = round(_spread(known), 1)
                for slot in range(self.slots):
                    calibration = self.calibration_at(slot, change.after) if present[slot] else None
                    pixel = calibration.to_image(mean) if calibration else None
                    expected[slot] = None if pixel is None else [round(pixel[0], 1), round(pixel[1], 1)]
            throws.append({
                **throw_data,
                "done": throw.is_done(present),
                "cameras": cameras,
                "suggested": suggested,
                "spread": spread,
                "disagree": spread is not None and spread > DISAGREEMENT,
                "suspect": _suspect(positions),
                "expected": expected,
            })
        if throws:
            data["throws"] = throws
        return data

    def _derive_calibration(self, slot: int, label: CalibrationLabel) -> dict[str, Any]:
        data: dict[str, Any] = {"accepted": [], "bull": None, **label.to_json()}
        try:
            calibration = self._fit(slot, label)
        except CalibrationError as e:
            data.update(matrix=None, lens=None, residuals=None, bull_off=None, bull_wrong=False, problem=str(e))
            return data
        residuals = calibration.residuals(label.placed)
        bull = calibration.to_board(*label.bull) if label.bull is not None else None
        bull_off = None if bull is None else math.hypot(*bull)
        data.update(
            matrix=calibration.to_json(),
            lens=None if calibration.lens is None else calibration.lens.to_json(),
            bull_off=None if bull_off is None else round(bull_off, 1),
            bull_wrong=label.bull is not None and (bull_off is None or bull_off > BULL_TOLERANCE),
            residuals=[None if r is None else round(r, 2) for r in residuals],
            problem=None,
        )
        return data

    def _frame(self, number: int) -> FrameInfo:
        info = self._frames.get(number) if is_int(number) else None
        if info is None:
            raise LabelError(f"there's no frame {number!r} in this Recording")
        return info

    def present(self, frame: int) -> tuple[bool, ...]:
        """Which cameras have an image at ``frame``. Labels edited by hand may
        name a frame that doesn't exist; that's treated as every camera."""
        info = self._frames.get(frame)
        return info.present if info else (True,) * self.slots

    def _check_slot(self, slot: int) -> None:
        if not 0 <= slot < self.slots:
            raise LabelError(f"cameras are numbered 1 to {self.slots}")


def _score_json(score: Score) -> dict[str, Any]:
    return {"segment": score.segment, "bed": score.bed.value}


def _move_accepted(label: CalibrationLabel, calibration: Calibration) -> CalibrationLabel:
    """``label`` with the points nobody placed moved to where ``calibration``
    puts them, so they keep up when the other points are corrected."""
    points = list(label.points)
    for i in label.accepted:
        pixel = calibration.to_image(CALIBRATION_POINTS[i])
        points[i] = None if pixel is None else (round(pixel[0], 1), round(pixel[1], 1))
    accepted = frozenset(i for i in label.accepted if points[i] is not None)
    return replace(label, points=tuple(points), accepted=accepted)


def _spread(positions: Sequence[Position]) -> float:
    """The largest distance, in mm, between any two of ``positions``."""
    return max((math.dist(a, b) for a in positions for b in positions), default=0.0)


def _suspect(positions: Sequence[Position | None]) -> int | None:
    """The camera slot to look at first when cameras disagree about a tip: the
    one without which the others agree at least three times as well. None if they
    don't disagree, or no camera stands out."""
    known = {slot: p for slot, p in enumerate(positions) if p is not None}
    spread = _spread(list(known.values()))
    if len(known) < 3 or spread <= DISAGREEMENT:
        return None
    without = {slot: _spread([p for s, p in known.items() if s != slot]) for slot in known}
    best = min(without, key=without.__getitem__)
    return best if without[best] <= spread / 3 else None


def summary(root: Path) -> list[tuple[str, Progress]]:
    """Labeling progress of ``root``, a Recording, or of every Recording in it."""
    if (root / "recording.json").is_file():
        directories = [root]
    else:
        directories = [root / info.name for info in reversed(list_recordings(root))]
    return [(d.name, RecordingLabels(d).progress()) for d in directories]
