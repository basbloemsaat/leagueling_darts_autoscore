"""The engine's Calibrations: automatic, with clicking the Calibration points
by hand as the fallback (ADR 0007).

Automatic Calibration runs the keypoint model on a still frame of a camera and
fits a Calibration to the Calibration points it finds, leaving out any that
don't agree with the rest. It's done when a camera starts, after every Takeout
(the board is empty then, so no dart hides a Calibration point), after a
change of lighting or camera position, and when someone asks for it in the
web interface. It runs in a background thread, so change detection isn't held
up. If it fails, the camera keeps the Calibration it had, and it's tried again
a minute later.

A Calibration made by hand is used until an automatic one succeeds, so
automatic Calibration can be switched off in the settings to keep it.

Calibrations are kept in ``calibration.json`` in the data directory, so they
survive a restart. Each is for the camera device it was made with and the size
of its images; a camera that's replaced or changes resolution is calibrated
afresh.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from leagueling_darts_autoscore.calibration import CALIBRATION_POINTS, Calibration, CalibrationError, Fit, Pixel, fit
from leagueling_darts_autoscore.camera import FrameSet
from leagueling_darts_autoscore.keypoints import KeypointModel, ModelError
from leagueling_darts_autoscore.throw import format_timestamp

log = logging.getLogger(__name__)

FORMAT = 1
POINT_CONFIDENCE = 0.5
"""Calibration points the model is less sure of than this aren't used."""
MIN_POINTS = 8
"""An automatic Calibration needs at least this many Calibration points that agree."""
RETRY_INTERVAL = 60.0
"""Seconds before a failed automatic Calibration is tried again."""


def tolerance(width: int) -> float:
    """How far, in pixels, a Calibration point found automatically may be from
    where the others put it: about 5 pixels at 1280 wide."""
    return max(2.0, 0.004 * width)


def calibrate_image(model: KeypointModel, image: np.ndarray) -> tuple[list[Pixel | None], Fit]:
    """An automatic Calibration of one camera from one image: the Calibration
    points found, and the Calibration fitted to those that agree. Raises
    CalibrationError, with a message meant for a person, if it can't be done."""
    points = model.find(image).calibration_pixels(POINT_CONFIDENCE)
    height, width = image.shape[:2]
    return points, fit(points, tolerance(width), MIN_POINTS, (width, height))


class Source:
    AUTOMATIC = "automatic"
    MANUAL = "manual"


@dataclass(frozen=True, slots=True)
class CameraCalibration:
    """The Calibration a camera uses, and where it came from."""

    calibration: Calibration
    source: str
    """``automatic`` or ``manual``."""
    time: datetime
    points: tuple[Pixel | None, ...]
    """The Calibration points it was fitted to: found by the model, or clicked."""
    used: tuple[bool, ...]
    """Per Calibration point: whether it was used; automatic Calibration leaves out those that don't agree."""
    residual: float
    """Root mean square distance, in pixels, of the points used from where the Calibration puts them."""
    device: str
    size: tuple[int, int]
    """Width and height of the images it was made for."""

    @classmethod
    def from_points(cls, source: str, points: Sequence[Pixel | None], used: Sequence[bool], device: str,
                    size: tuple[int, int], when: datetime | None = None) -> CameraCalibration:
        """Raises CalibrationError if the points used don't make a Calibration."""
        chosen = [p if u else None for p, u in zip(points, used, strict=True)]
        calibration = Calibration.from_points(chosen, size)
        errors = [r for r in calibration.residuals(chosen) if r is not None]
        residual = float(np.sqrt(np.mean(np.square(errors)))) if errors else 0.0
        return cls(calibration, source, when or datetime.now(UTC), tuple(points), tuple(used), residual, device,
                   size)

    def to_json(self) -> dict[str, Any]:
        """What's stored, and what the web interface shows."""
        return {
            "source": self.source,
            "time": format_timestamp(self.time),
            "device": self.device,
            "size": list(self.size),
            "points": [None if p is None else [round(p[0], 2), round(p[1], 2)] for p in self.points],
            "used": list(self.used),
            "residual": round(self.residual, 2),
            "matrix": self.calibration.to_json(),
            "lens": None if self.calibration.lens is None else self.calibration.lens.to_json(),
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> CameraCalibration:
        points = [None if p is None else (float(p[0]), float(p[1])) for p in data["points"]]
        return cls.from_points(data["source"], points, [bool(u) for u in data["used"]], str(data["device"]),
                               (int(data["size"][0]), int(data["size"][1])),
                               datetime.fromisoformat(data["time"]))


@dataclass(frozen=True, slots=True)
class Attempt:
    """The latest automatic Calibration of a camera that failed."""

    time: datetime
    problem: str


@dataclass(slots=True)
class _Request:
    frames: FrameSet
    slots: list[int]
    devices: list[str]
    versions: list[int]
    """Per slot, as they were when this was asked for."""


ModelLoader = Callable[[], KeypointModel]


class Calibrator:
    """Holds every camera's Calibration, and calibrates them automatically in
    a background thread when the engine offers it a still moment."""

    def __init__(self, slots: int, path: Path | None = None, model_loader: ModelLoader | None = None) -> None:
        self.slots = slots
        self._path = path
        self._model_loader = model_loader
        self._model: KeypointModel | None = None
        self._model_problem: str | None = None if model_loader else "there's no keypoint model"
        self._lock = threading.Condition()
        self._calibrations: list[CameraCalibration | None] = [None] * slots
        self._attempts: list[Attempt | None] = [None] * slots
        self._due: list[float | None] = [0.0] * slots
        """Per slot: from when (``time.monotonic()``) it should be calibrated automatically; None if not."""
        self._versions = [0] * slots
        """Per slot: goes up when an automatic Calibration that is still running
        no longer applies, because the camera was replaced, say."""
        self._request: _Request | None = None
        self._busy = False
        self._stop = False
        self._thread: threading.Thread | None = None
        self._load()

    # Lifecycle

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="calibrator", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._stop = True
            self._lock.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=10)

    # What's known

    def get(self, slot: int) -> CameraCalibration | None:
        with self._lock:
            return self._calibrations[slot]

    @property
    def can_calibrate(self) -> bool:
        """Whether there's a keypoint model to calibrate automatically with, as far as is known."""
        with self._lock:
            return self._model_loader is not None and self._model_problem is None

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "model": self._model.name if self._model else None,
                "model_problem": self._model_problem,
                "busy": self._busy or self._request is not None,
            }

    def camera_status(self, slot: int) -> dict[str, Any]:
        with self._lock:
            calibration, attempt = self._calibrations[slot], self._attempts[slot]
        return {
            "current": None if calibration is None else calibration.to_json(),
            "failed": None if attempt is None else {"time": format_timestamp(attempt.time),
                                                    "problem": attempt.problem},
        }

    # Changes

    def camera_opened(self, slot: int, device: str) -> None:
        """A camera was (re)opened in ``slot``: forget a Calibration made with
        another device, and calibrate it afresh."""
        with self._lock:
            current = self._calibrations[slot]
            if current is not None and current.device != device:
                self._calibrations[slot] = None
                self._save()
            self._attempts[slot] = None
            self._due[slot] = 0.0
            self._versions[slot] += 1

    def need(self, slots: Sequence[int]) -> None:
        """Calibrate ``slots`` automatically at the next still moment."""
        with self._lock:
            for slot in slots:
                self._due[slot] = 0.0

    def set_manual(self, slot: int, points: Sequence[Pixel | None], device: str,
                   size: tuple[int, int]) -> CameraCalibration:
        """Uses the Calibration points a person clicked. Raises CalibrationError if they don't make a Calibration."""
        if len(points) != len(CALIBRATION_POINTS):
            raise CalibrationError(f"expected {len(CALIBRATION_POINTS)} Calibration points, got {len(points)}")
        width, height = size
        if any(p is not None and not (0 <= p[0] <= width and 0 <= p[1] <= height) for p in points):
            raise CalibrationError(f"the Calibration points must be in the camera's {width}x{height} image")
        calibration = CameraCalibration.from_points(Source.MANUAL, points, [p is not None for p in points],
                                                    device, size)
        with self._lock:
            self._calibrations[slot] = calibration
            self._attempts[slot] = None
            self._due[slot] = None
            self._versions[slot] += 1
            self._save()
        log.info("camera %d calibrated by hand from %d points (%.1f px)", slot + 1,
                 sum(calibration.used), calibration.residual)
        return calibration

    def forget(self, slot: int) -> None:
        with self._lock:
            self._calibrations[slot] = None
            self._attempts[slot] = None
            self._versions[slot] += 1
            self._save()

    def offer(self, frames: FrameSet, devices: Sequence[str], automatic: bool, still: bool) -> None:
        """Called by the engine with every FrameSet. Forgets Calibrations for
        images of another size, and if the board is ``still``, calibrates
        the cameras that are due."""
        now = time.monotonic()
        with self._lock:
            for slot, frame in enumerate(frames.frames):
                current = self._calibrations[slot]
                if frame is not None and current is not None:
                    height, width = frame.image.shape[:2]
                    if current.size != (width, height):
                        log.info("camera %d now gives %dx%d images: its Calibration was for %dx%d", slot + 1,
                                 width, height, *current.size)
                        self._calibrations[slot] = None
                        self._due[slot] = 0.0
                        self._versions[slot] += 1
                        self._save()
            if not (automatic and still) or not self._model_loader or self._model_problem:
                return
            if self._busy or self._request:
                return
            due = [s for s, at in enumerate(self._due) if at is not None and at <= now and frames.frames[s] is not None]
            if not due:
                return
            for slot in due:
                self._due[slot] = None
            self._request = _Request(frames, due, list(devices), list(self._versions))
            self._lock.notify_all()

    # The background thread

    def _run(self) -> None:
        while True:
            with self._lock:
                while self._request is None and not self._stop:
                    self._lock.wait()
                if self._stop:
                    return
                request, self._request = self._request, None
                self._busy = True
            try:
                self._calibrate(request)
            except Exception:
                log.exception("automatic Calibration failed")
            finally:
                with self._lock:
                    self._busy = False

    def _calibrate(self, request: _Request) -> None:
        model = self._load_model()
        for slot in request.slots:
            frame = request.frames.frames[slot]
            assert frame is not None
            problem = None
            try:
                if model is None:
                    raise CalibrationError(self._model_problem or "there's no keypoint model")
                points, found = calibrate_image(model, frame.image)
                height, width = frame.image.shape[:2]
                calibration = CameraCalibration.from_points(
                    Source.AUTOMATIC, points, found.used, request.devices[slot], (width, height),
                    request.frames.time)
            except CalibrationError as e:
                problem = str(e)
            with self._lock:
                if self._versions[slot] != request.versions[slot]:
                    log.info("camera %d changed while it was being calibrated: ignoring the result", slot + 1)
                    continue
                if problem is None:
                    previous = self._calibrations[slot]
                    self._calibrations[slot] = calibration
                    self._attempts[slot] = None
                    self._save()
                else:
                    self._attempts[slot] = Attempt(request.frames.time, problem)
                    if self._due[slot] is None:  # else it's already needed again, sooner
                        self._due[slot] = time.monotonic() + RETRY_INTERVAL
            if problem is None:
                moved = _shift(previous, calibration)
                log.info("camera %d calibrated automatically from %d points (%.1f px)%s", slot + 1,
                         sum(calibration.used), calibration.residual,
                         "" if moved is None else f", {moved:.1f} px from before")
            else:
                log.warning("camera %d: automatic Calibration failed: %s", slot + 1, problem)

    def _load_model(self) -> KeypointModel | None:
        with self._lock:
            if self._model is not None or self._model_loader is None or self._model_problem:
                return self._model
            loader = self._model_loader
        try:
            model = loader()
        except ModelError as e:
            log.error("keypoint model: %s", e)
            with self._lock:
                self._model_problem = str(e)
            return None
        log.info("keypoint model %s loaded", model.name)
        with self._lock:
            self._model = model
        return model

    # Storage

    def _load(self) -> None:
        if self._path is None or not self._path.exists():
            return
        try:
            data = json.loads(self._path.read_text())
            if data.get("format") != FORMAT:
                raise ValueError(f"unknown format {data.get('format')!r}")
            for slot, entry in enumerate(data["cameras"][:self.slots]):
                if entry is not None:
                    self._calibrations[slot] = CameraCalibration.from_json(entry)
        except (OSError, ValueError, KeyError, TypeError, IndexError, CalibrationError) as e:
            log.warning("%s can't be read, so every camera is calibrated afresh: %s", self._path, e)
            self._calibrations = [None] * self.slots

    def _save(self) -> None:
        """Writes every Calibration to disk atomically. Called with the lock held."""
        if self._path is None:
            return
        data = {"format": FORMAT, "cameras": [None if c is None else c.to_json() for c in self._calibrations]}
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self._path.parent, prefix=self._path.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, indent=1)
                f.write("\n")
            os.replace(tmp, self._path)
        except BaseException:
            os.unlink(tmp)
            raise


def _shift(previous: CameraCalibration | None, current: CameraCalibration) -> float | None:
    """How far, in pixels, the Calibration points moved in the image; None if there was nothing to compare with."""
    if previous is None or previous.size != current.size:
        return None
    before = [previous.calibration.to_image(p) for p in CALIBRATION_POINTS]
    after = [current.calibration.to_image(p) for p in CALIBRATION_POINTS]
    distances = [float(np.hypot(a[0] - b[0], a[1] - b[1])) for a, b in zip(before, after, strict=True) if a and b]
    return max(distances) if distances else None
