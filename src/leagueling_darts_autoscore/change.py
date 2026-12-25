"""Change detection: notices that something on the board changed, waits until
it's still again, and says what kind of change it was (ADR 0007).

Frames are compared at full resolution, in grey (ADR 0012). While the board is still, each
new frame becomes the reference. When consecutive frames differ in any camera,
the board is *moving*. Once every camera has been still for ``settle_time``,
the still frames are compared with the reference from before the change:

- a large part of a camera's view differs: something, probably a person, is
  in front of the board. Keep waiting; if it stays like that for
  ``scene_time``, the lighting changed or a camera moved;
- nothing differs (someone walked past): no Change;
- the board differs, and during the change something large moved in front of
  it, such as a hand: a Takeout;
- the board differs and nothing large moved: a Throw.

All timing uses the frames' capture times, never the number of frames, so the
detector behaves the same live at 10 frames per second as on a Recording at 4.
A camera that hasn't delivered a new frame is simply skipped.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

import cv2
import numpy as np

from leagueling_darts_autoscore.camera import FrameSet

_EPSILON = 1e-6


@dataclass(frozen=True, slots=True)
class DetectorConfig:
    """Tuning. The thresholds are fractions of a camera's view, so they don't
    depend on the resolution. The defaults are first guesses, to be tuned on
    Recordings of real play."""

    blur: int = 9
    """Size, in pixels, of the Gaussian blur that hides sensor noise and JPEG artefacts."""
    speck: int = 5
    """Differences narrower than this many pixels are noise, not something on the board."""
    pixel_threshold: int = 25
    """Grey levels a pixel must change by to count as different."""
    motion: float = 0.0002
    """Consecutive frames that differ in more than this much of the view mean
    something is moving. A dart covers roughly 0.1-0.5%."""
    settle_time: float = 0.3
    """Seconds every camera must be still before a change is over."""
    min_change: float = 0.0002
    """A change smaller than this, in every camera, is no change at all."""
    takeout_motion: float = 0.05
    """If something this large moved during a change, it was a Takeout."""
    obstructed: float = 0.03
    """If this much of a camera's view still differs from before the change,
    something is in front of the board and the change isn't over."""
    scene_time: float = 3.0
    """Seconds an obstruction may stay still before it's taken to be a change
    of lighting or a moved camera."""


class ChangeKind(StrEnum):
    THROW = "throw"
    """A dart landed, as far as the cameras can tell; its Score is still to be found."""
    TAKEOUT = "takeout"
    SCENE = "scene"
    """A large part of a camera's view changed and stayed that way: the lighting
    changed or a camera moved."""


@dataclass(frozen=True, slots=True)
class CameraChange:
    """What one camera saw of a change."""

    changed: float
    """Fraction of the view that differs between before and after."""
    motion: float
    """Largest fraction of the view that moved from one frame to the next."""
    box: tuple[int, int, int, int] | None
    """Where it changed: x, y, width, height in the camera's pixels."""


@dataclass(frozen=True, slots=True, eq=False)
class Change:
    kind: ChangeKind
    started: datetime
    settled: datetime
    before: FrameSet
    """The last still frames before the change."""
    after: FrameSet
    """The first frames in which the board was still again."""
    cameras: tuple[CameraChange | None, ...]
    """Per camera slot; None for a camera that didn't have frames from both before and after."""


class DetectorState(StrEnum):
    STILL = "still"
    MOVING = "moving"


class _Track:
    """One camera's frames, as seen by the detector."""

    __slots__ = ("previous", "previous_at", "previous_number", "reference", "still_since", "motion")

    def __init__(self) -> None:
        self.previous: np.ndarray | None = None
        self.previous_at = 0.0
        self.previous_number = 0
        self.reference: np.ndarray | None = None
        self.still_since: float | None = None
        self.motion = 0.0

    def is_settled(self, settle_time: float) -> bool:
        return self.still_since is not None and self.previous_at - self.still_since >= settle_time - _EPSILON


class ChangeDetector:
    """Feed it every FrameSet; it returns a Change when one is over."""

    def __init__(self, slots: int, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()
        self.slots = slots
        self.reset()

    @property
    def state(self) -> DetectorState:
        return self._state

    def reset(self) -> None:
        """Forgets everything, as if the detector had just started."""
        self._tracks = [_Track() for _ in range(self.slots)]
        self._state = DetectorState.STILL
        self._before: FrameSet | None = None
        self._started: datetime | None = None

    def feed(self, frames: FrameSet) -> Change | None:
        moved = False
        present = []
        for track, frame in zip(self._tracks, frames.frames, strict=True):
            if frame is None:
                if track.previous is not None:  # the camera went away: start over when it's back
                    track.__init__()
                continue
            present.append(track)
            if frame.number == track.previous_number:
                continue
            image = self._prepare(frame.image)
            if track.previous is None or track.previous.shape != image.shape:
                track.__init__()
            else:
                motion = self._fraction(track.previous, image)[0]
                if motion > self.config.motion:
                    moved = True
                    track.still_since = None
                    track.motion = motion if self._state == DetectorState.STILL else max(track.motion, motion)
                elif track.still_since is None:
                    track.still_since = track.previous_at
            track.previous, track.previous_at, track.previous_number = image, frame.captured_at, frame.number

        if self._state == DetectorState.STILL:
            if moved:
                self._state = DetectorState.MOVING
                self._started = frames.time
            else:
                self._settle(frames)
            return None

        if not present or not all(t.is_settled(self.config.settle_time) for t in present):
            return None
        cameras = self._compare(frames)
        seen = [c for c in cameras if c is not None]
        if any(c.changed >= self.config.obstructed for c in seen):
            still_for = min(t.previous_at - t.still_since for t in present)  # type: ignore[operator]
            if still_for < self.config.scene_time - _EPSILON:
                return None
            kind: ChangeKind | None = ChangeKind.SCENE
        elif not seen or max(c.changed for c in seen) < self.config.min_change:
            kind = None
        elif max(c.motion for c in seen) >= self.config.takeout_motion:
            kind = ChangeKind.TAKEOUT
        else:
            kind = ChangeKind.THROW
        assert self._before is not None and self._started is not None
        change = Change(kind, self._started, frames.time, self._before, frames, cameras) if kind else None
        self._state = DetectorState.STILL
        self._settle(frames)
        return change

    def _settle(self, frames: FrameSet) -> None:
        self._before = frames
        for track in self._tracks:
            track.reference = track.previous
            track.motion = 0.0

    def _compare(self, after: FrameSet) -> tuple[CameraChange | None, ...]:
        """Each camera's latest frame against its reference from before the change."""
        cameras: list[CameraChange | None] = []
        for track, frame in zip(self._tracks, after.frames, strict=True):
            if frame is None or track.reference is None or track.previous is None:
                cameras.append(None)
                continue
            changed, box = self._fraction(track.reference, track.previous)
            cameras.append(CameraChange(changed, track.motion, box))
        return tuple(cameras)

    def _prepare(self, image: np.ndarray) -> np.ndarray:
        return prepare(image, self.config)

    def _fraction(self, a: np.ndarray, b: np.ndarray) -> tuple[float, tuple[int, int, int, int] | None]:
        return difference(a, b, self.config)


def prepare(image: np.ndarray, config: DetectorConfig) -> np.ndarray:
    """A BGR or grey image in grey, blurred: the form in which images are compared."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    k = config.blur | 1
    return cv2.GaussianBlur(grey, (k, k), 0)


def difference(a: np.ndarray, b: np.ndarray, config: DetectorConfig) -> tuple[float, tuple[int, int, int, int] | None]:
    """How much of the view differs between two prepared images, and where."""
    diff = cv2.absdiff(a, b)
    _, mask = cv2.threshold(diff, config.pixel_threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((config.speck, config.speck), np.uint8))
    points = cv2.findNonZero(mask)
    if points is None:
        return 0.0, None
    x, y, w, h = cv2.boundingRect(points)
    return len(points) / mask.size, (x, y, w, h)


def same(a: Sequence[np.ndarray | None], b: Sequence[np.ndarray | None], config: DetectorConfig) -> bool:
    """Whether every camera's prepared image shows the same: less than ``min_change`` of the view differs."""
    for x, y in zip(a, b, strict=True):
        if (x is None) != (y is None):
            return False
        if x is None or y is None:
            continue
        if x.shape != y.shape or difference(x, y, config)[0] >= config.min_change:
            return False
    return True
