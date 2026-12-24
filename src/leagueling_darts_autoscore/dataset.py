"""Training data for the keypoint model, from labeled Recordings (roadmap
step 5). ``leagueling_darts_autoscore dataset`` writes it in the form Ultralytics trains YOLO
pose models from; see ``docs/model.md``.

Each image is one camera's frame just after a labeled Throw or Takeout, with
every dart tip in the board and every Calibration point that can be seen.
Everything visible must be labeled, or the model is taught that it isn't
there, so an image is only used when that's known:

- the darts in the board are the Throws since the last Takeout, so frames
  are skipped from the start of the Recording until its first labeled
  Takeout, and from any change that hasn't been labeled until the next;
- after a change of lighting or camera position the earlier darts' tips may
  have moved in the image, so frames are skipped from there until the next
  Takeout;
- a camera's image is skipped if a dart's tip hasn't been labeled in it, or
  if the camera has no Calibration that applies to it. A Calibration applies
  as in the labeling tool, but not across a change of lighting or camera
  position.

A tip labeled ``"hidden"`` is left out. A dart's tip is taken to stay where it
was labeled until the next Takeout.
"""

from __future__ import annotations

import fnmatch
import json
import os
import shutil
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from leagueling_darts_autoscore._version import __version__
from leagueling_darts_autoscore.calibration import Pixel
from leagueling_darts_autoscore.keypoints import BOX_SIZE, CLASSES, TIP
from leagueling_darts_autoscore.labels import ChangeLabel, LabelKind, RecordingLabels, ThrowLabel
from leagueling_darts_autoscore.recording import METADATA, frame_path, list_recordings
from leagueling_darts_autoscore.throw import format_timestamp

FORMAT = 1
VAL_FRACTION = 0.2
"""Without ``--val``, the last this much of each Recording is kept for validation."""


class DatasetError(Exception):
    """A dataset can't be made; the message is meant for a person."""


@dataclass(frozen=True, slots=True)
class Annotation:
    """Everything known to be in one camera's image at one frame."""

    frame: int
    slot: int
    tips: tuple[Pixel, ...]
    """Every dart tip that can be seen."""
    calibration_points: tuple[Pixel | None, ...]
    """Per Calibration point; None where it can't be seen."""


def annotations(recording: RecordingLabels) -> Iterator[Annotation]:
    """Every image of ``recording`` whose tips and Calibration points are all known, in order of frame."""
    labels = recording.labels
    labeled = {c.key: c for c in labels.changes}
    keys = sorted(set(labeled) | {d.key for d in recording.detected}, key=lambda k: (k[1], k[0]))
    scenes = [c.after for c in labels.changes if c.kind == LabelKind.SCENE]
    board: list[ThrowLabel] | None = None  # the darts in the board; None when that isn't known
    for key in keys:
        label = labeled.get(key)
        if label is None:  # detected but not labeled yet: could have been anything
            board = None
            continue
        if label.kind == LabelKind.TAKEOUT:
            board = []
        elif label.kind == LabelKind.SCENE:
            board = [] if board == [] else None
            continue
        elif label.kind == LabelKind.THROW and board is not None:
            board = [*board, *label.throws]
        else:
            continue
        if board is not None:
            yield from _images(recording, label, board, scenes)


def _images(recording: RecordingLabels, change: ChangeLabel, board: Sequence[ThrowLabel],
            scenes: Sequence[int]) -> Iterator[Annotation]:
    frame = change.after
    present = recording.present(frame)
    for slot in range(recording.slots):
        if not present[slot]:
            continue
        points = calibration_points(recording, slot, frame, scenes)
        if points is None:
            continue
        tips = [throw.tips[slot] for throw in board]
        if any(tip is None for tip in tips):
            continue
        yield Annotation(frame, slot, tuple(t for t in tips if isinstance(t, tuple)), points)


def calibration_points(recording: RecordingLabels, slot: int, frame: int,
                       scenes: Sequence[int] = ()) -> tuple[Pixel | None, ...] | None:
    """The labeled Calibration points of camera ``slot`` that apply at
    ``frame``: those of its latest Calibration at or before it, else of its
    first one after it, as long as no change of lighting or camera position
    (labeled at the ``scenes`` frames) lies in between. None if there's none."""
    entries = recording.labels.calibrations[slot]
    before = [c for c in entries if c.frame <= frame]
    after = [c for c in entries if c.frame > frame]
    if before and not any(before[-1].frame < s <= frame for s in scenes):
        return before[-1].points
    if after and not any(frame < s <= after[0].frame for s in scenes):
        return after[0].points
    return None


# Writing it out


@dataclass
class RecordingSummary:
    name: str
    images: dict[str, int] = field(default_factory=lambda: {"train": 0, "val": 0})
    tips: int = 0
    points: int = 0

    def to_json(self) -> dict:
        return {"name": self.name, "images": self.images, "tips": self.tips, "points": self.points}


def find_recordings(paths: Sequence[Path]) -> list[Path]:
    """The Recordings named, each a Recording or a directory of them, oldest first."""
    found: list[Path] = []
    for path in paths:
        if (path / METADATA).is_file():
            found.append(path)
        elif path.is_dir():
            found.extend(path / info.name for info in reversed(list_recordings(path)))
        else:
            raise DatasetError(f"{path} is not a Recording or a directory of Recordings")
    return found


def validation_split(patterns: Sequence[str]) -> Callable[[RecordingLabels, int], bool]:
    """Which images are for validation: those of the Recordings whose name
    matches one of ``patterns``, or without patterns, those in the last
    ``VAL_FRACTION`` of each Recording's frames."""
    if patterns:
        def by_name(recording: RecordingLabels, frame: int) -> bool:
            return any(fnmatch.fnmatchcase(recording.name, p) for p in patterns)
        return by_name

    cutoffs: dict[str, int] = {}

    def by_time(recording: RecordingLabels, frame: int) -> bool:
        if recording.name not in cutoffs:
            numbers = [f.number for f in recording.frames] or [0]
            cutoffs[recording.name] = numbers[min(len(numbers) - 1, int(len(numbers) * (1 - VAL_FRACTION)))]
        return frame >= cutoffs[recording.name]
    return by_time


def write_dataset(recordings: Sequence[Path], out: Path, is_val: Callable[[RecordingLabels, int], bool],
                  progress: Callable[[RecordingSummary], None] = lambda s: None) -> list[RecordingSummary]:
    """Writes the training data from ``recordings`` into ``out``, a new or empty directory."""
    if out.exists() and any(out.iterdir()):
        raise DatasetError(f"{out} isn't empty")
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    summaries = []
    for directory in recordings:
        recording = RecordingLabels(directory)
        summary = RecordingSummary(recording.name)
        width, height = _resolution(recording)
        for a in annotations(recording):
            split = "val" if is_val(recording, a.frame) else "train"
            stem = f"{recording.name}_cam{a.slot + 1}_{a.frame:06d}"
            lines = label_lines(a, width, height)
            _link(frame_path(directory, a.slot, a.frame), out / "images" / split / f"{stem}.jpg")
            (out / "labels" / split / f"{stem}.txt").write_text("".join(line + "\n" for line in lines))
            summary.images[split] += 1
            summary.tips += len(a.tips)
            summary.points += sum(p is not None for p in a.calibration_points)
        summaries.append(summary)
        progress(summary)
    if not sum(s.images["train"] for s in summaries):
        raise DatasetError("none of the labeled images can be used for training (see docs/model.md for why)")
    if not sum(s.images["val"] for s in summaries):
        raise DatasetError("no images are left for validation: --val must match some Recordings, but not all")
    (out / "data.yaml").write_text(data_yaml(out))
    (out / "dataset.json").write_text(json.dumps({
        "format": FORMAT,
        "leagueling_darts_autoscore_version": __version__,
        "made": format_timestamp(datetime.now(UTC)),
        "box_size": BOX_SIZE,
        "recordings": [s.to_json() for s in summaries],
    }, indent=1) + "\n")
    return summaries


def label_lines(annotation: Annotation, width: int, height: int) -> list[str]:
    """One line per object, as Ultralytics reads pose labels: class, then the
    box's centre and size, then the keypoint and its visibility (2: visible),
    all as fractions of the image's width and height."""
    objects = [(TIP, tip) for tip in annotation.tips]
    objects += [(1 + i, p) for i, p in enumerate(annotation.calibration_points) if p is not None]
    half = BOX_SIZE * width / 2
    lines = []
    for cls, (x, y) in objects:
        if not (0 <= x <= width and 0 <= y <= height):
            continue
        # Near the edge of the image, the part of the box that's outside is cut off.
        x1, x2 = max(0.0, x - half), min(float(width), x + half)
        y1, y2 = max(0.0, y - half), min(float(height), y + half)
        values = ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height,
                  x / width, y / height)
        lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in values) + " 2")
    return lines


def data_yaml(out: Path) -> str:
    names = "".join(f'  {i}: "{name}"\n' for i, name in enumerate(CLASSES))
    return (
        "# Written by leagueling_darts_autoscore dataset; see docs/model.md.\n"
        f"path: {json.dumps(str(out.resolve()))}\n"
        "train: images/train\n"
        "val: images/val\n"
        "kpt_shape: [1, 3]\n"
        "flip_idx: [0]\n"
        f"names:\n{names}"
    )


def _resolution(recording: RecordingLabels) -> tuple[int, int]:
    text = str(recording.metadata.get("resolution", ""))
    width, _, height = text.partition("x")
    if not (width.isdigit() and height.isdigit()):
        raise DatasetError(f"{recording.name}: recording.json doesn't say the resolution")
    return int(width), int(height)


def _link(source: Path, target: Path) -> None:
    """Hard-links ``source`` to ``target`` if they're on the same disk, else copies it."""
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)
