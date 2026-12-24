"""The engine for one Board: cameras, change detection, Calibration and Recording.

A processing thread takes a FrameSet from the cameras ``PROCESSING_FPS``
times a second, runs change detection on it and offers it to the Calibrator
and the current Recording. Settings can be changed while it runs; cameras are
only reopened if their own settings changed. When a Recording stops, it's
compacted in the background, unless that's switched off in the settings.
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from leagueling_darts_autoscore._version import __version__
from leagueling_darts_autoscore.calibration import Pixel
from leagueling_darts_autoscore.calibrator import Calibrator, CameraCalibration, ModelLoader
from leagueling_darts_autoscore.camera import Camera, CameraState, Frame, FrameSet, open_camera
from leagueling_darts_autoscore.change import (
    CameraChange,
    Change,
    ChangeDetector,
    ChangeKind,
    DetectorConfig,
    DetectorState,
)
from leagueling_darts_autoscore.compaction import Compactor
from leagueling_darts_autoscore.controls import Control
from leagueling_darts_autoscore.keypoints import find_model, load_model
from leagueling_darts_autoscore.recording import (
    Recorder,
    RecordingError,
    RecordingInfo,
    delete,
    find,
    list_recordings,
)
from leagueling_darts_autoscore.settings import (
    CAMERA_SLOTS,
    Settings,
    SettingsError,
    check_adjustments,
    format_resolution,
    save,
)
from leagueling_darts_autoscore.throw import format_timestamp

log = logging.getLogger(__name__)

PROCESSING_FPS = 10.0
STALE_FRAME = 1.0
"""A camera whose latest frame is older than this many seconds counts as having none."""
RECENT_CHANGES = 20
ADJUST_TIME = 1.5
"""Seconds an image may take to settle after a camera was adjusted. Changes aren't detected meanwhile."""

CameraFactory = Callable[[str, tuple[int, int]], Camera | None]


class EngineError(Exception):
    """A request the engine can't carry out right now; the message is meant for a person."""


class NotFound(EngineError):
    """There's no such Recording."""


@dataclass(frozen=True, slots=True)
class ChangeSummary:
    """What the web interface shows of a Change. Doesn't hold on to its images,
    which would take hundreds of megabytes for the recent ones together."""

    id: int
    kind: ChangeKind
    started: datetime
    settled: datetime
    cameras: tuple[CameraChange | None, ...]

    @classmethod
    def of(cls, id: int, change: Change) -> ChangeSummary:
        return cls(id, change.kind, change.started, change.settled, change.cameras)

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind.value,
            "started": format_timestamp(self.started),
            "settled": format_timestamp(self.settled),
            "cameras": [
                None if cam is None else {"changed": cam.changed, "motion": cam.motion,
                                          "box": list(cam.box) if cam.box else None}
                for cam in self.cameras
            ],
        }


class Engine:
    def __init__(
        self,
        settings: Settings,
        data_dir: Path,
        settings_path: Path | None = None,
        camera_factory: CameraFactory = open_camera,
        detector_config: DetectorConfig | None = None,
        model_path: Path | None = None,
        model_loader: ModelLoader | None = None,
    ) -> None:
        """``model_path`` is the keypoint model to use, instead of looking for
        one (see ``leagueling_darts_autoscore.keypoints.find_model``); ``model_loader`` loads
        one, for tests."""
        self.data_dir = data_dir
        self.recordings_dir = data_dir / "recordings"
        self._settings_path = settings_path
        self._camera_factory = camera_factory
        self._lock = threading.Lock()
        self._update_lock = threading.Lock()
        """Held while settings are changed and cameras reopened, so that happens once at a time."""
        self._settings = settings
        self._cameras: list[Camera | None] = [None] * CAMERA_SLOTS
        self._detector = ChangeDetector(CAMERA_SLOTS, detector_config)
        self._detector_reset = False
        """Set when cameras change, so the processing thread starts detection afresh."""
        self._adjusted_at: float | None = None
        """When a camera was last adjusted, until its image has settled."""
        self._recorder: Recorder | None = None
        self._changes: deque[ChangeSummary] = deque(maxlen=RECENT_CHANGES)
        self._change_count = 0
        self._listeners: list[Callable[[Change], None]] = []
        self._processing_fps: float | None = None
        self._started_at = time.monotonic()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._compactor: Compactor | None = None
        self._files_lock = threading.Lock()
        """Held while a Recording is deleted, or while starting to download or
        compact one, so those never get in each other's way."""
        self._downloads: Counter[str] = Counter()
        """How many downloads of each Recording are under way."""
        if model_loader is None:
            found = find_model(data_dir, model_path)
            if found is not None:
                def model_loader():
                    return load_model(found)
        self._calibrator = Calibrator(CAMERA_SLOTS, data_dir / "calibration.json", model_loader)

    # Lifecycle

    def start(self) -> None:
        self._calibrator.start()
        self._open_cameras(range(CAMERA_SLOTS))
        self._compactor = Compactor(self.recordings_dir, config=self._detector.config)
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if self._compactor is not None:
            self._compactor.stop()
        self._calibrator.stop()
        with self._lock:
            recorder, self._recorder = self._recorder, None
            cameras, self._cameras = self._cameras, [None] * CAMERA_SLOTS
        if recorder is not None:
            recorder.stop("leagueling darts autoscore stopped")
        for camera in cameras:
            if camera is not None:
                camera.close()

    def on_change(self, listener: Callable[[Change], None]) -> None:
        """Calls ``listener`` from the processing thread for every Change."""
        self._listeners.append(listener)

    # Settings

    @property
    def settings(self) -> Settings:
        with self._lock:
            return self._settings

    def update_settings(self, settings: Settings) -> None:
        """Saves ``settings`` and puts them into effect."""
        with self._update_lock:
            self._update_settings(settings)

    def _update_settings(self, settings: Settings, reset: Mapping[str, Collection[str]] | None = None) -> None:
        """``reset`` says, per device, what to give back to the camera even if it wasn't fixed by the settings."""
        reset = reset or {}
        with self._lock:
            old = self._settings
            cameras_changed = old.resolution != settings.resolution or old.cameras != settings.cameras
            if cameras_changed and self._recorder is not None:
                raise EngineError("stop the Recording before changing cameras")
            if settings.board_number != old.board_number and self._recorder is not None:
                raise EngineError("stop the Recording before changing the Board number")
            adjusted = {d for d in settings.cameras if d and (
                reset.get(d) or settings.adjustments.get(d) != old.adjustments.get(d))}
            if adjusted and self._recorder is not None:
                raise EngineError("stop the Recording before adjusting cameras")
            if self._settings_path is not None:
                save(self._settings_path, settings)
            self._settings = settings
        log.info("settings changed: %s", settings.to_dict())
        if cameras_changed:
            slots = [
                i for i in range(CAMERA_SLOTS)
                if old.resolution != settings.resolution or old.cameras[i] != settings.cameras[i]
            ]
            self._open_cameras(slots)
        if adjusted:
            with self._lock:
                cameras = list(self._cameras)
                self._adjusted_at = time.monotonic()
            for camera in cameras:
                if camera is not None and camera.device in adjusted:
                    camera.adjust(settings.adjustments.get(camera.device, {}), reset.get(camera.device, ()))
            with self._lock:  # the time to settle counts from when it's done
                self._adjusted_at = time.monotonic()

    def camera_controls(self, slot: int) -> list[Control]:
        """What can be adjusted about the image of camera ``slot`` (0-based), as it is now."""
        with self._lock:
            camera = self._cameras[slot]
        if camera is None:
            raise EngineError(f"there's no camera {slot + 1}")
        try:
            return camera.controls()
        except OSError as e:
            raise EngineError(f"camera {slot + 1} can't be adjusted: {e}") from None

    def adjust_camera(self, slot: int, changes: Mapping[str, int | None]) -> list[Control]:
        """Fixes adjustments of camera ``slot`` (0-based) at a value, or gives
        them back to the camera if that's None; the others stay as they are."""
        with self._update_lock:
            settings = self.settings
            device = settings.cameras[slot]
            controls = {c.name: c for c in self.camera_controls(slot)}
            fixed = {name: value for name, value in changes.items() if value is not None}
            check_adjustments(device, fixed)
            for name in changes:
                label = name.replace("_", " ")
                if name not in controls:
                    raise SettingsError(f"camera {slot + 1} has no adjustable {label}")
                control = controls[name]
                if name in fixed and not control.minimum <= fixed[name] <= control.maximum:
                    raise SettingsError(f"{label} must be from {control.minimum} to {control.maximum}")
            values = {n: v for n, v in settings.adjustments.get(device, {}).items() if n not in changes} | fixed
            self._update_settings(replace(settings, adjustments={**settings.adjustments, device: values}),
                                  reset={device: changes.keys() - fixed.keys()})
            return self.camera_controls(slot)

    def _open_cameras(self, slots) -> None:
        with self._lock:
            settings = self._settings
            replaced = [self._cameras[slot] for slot in slots]
        # Close all of them before opening any: a device can only be used
        # once, and may be moving from one slot to another.
        for camera in replaced:
            if camera is not None:
                camera.close()
        for slot in slots:
            device = settings.cameras[slot]
            camera = self._camera_factory(device, settings.resolution)
            if camera is not None and device in settings.adjustments:
                camera.adjust(settings.adjustments[device])
            with self._lock:
                self._cameras[slot] = camera
                self._detector_reset = True
            if camera is not None:
                self._calibrator.camera_opened(slot, settings.cameras[slot])

    # Frames

    def latest_frame(self, slot: int) -> Frame | None:
        with self._lock:
            camera = self._cameras[slot]
        return camera.latest() if camera is not None else None

    def _frame_set(self) -> FrameSet:
        now = time.monotonic()
        with self._lock:
            cameras = list(self._cameras)
        frames = []
        for camera in cameras:
            frame = camera.latest() if camera is not None else None
            frames.append(frame if frame is not None and now - frame.captured_at <= STALE_FRAME else None)
        return FrameSet(datetime.now(UTC), now, tuple(frames))

    def _run(self) -> None:
        interval = 1 / PROCESSING_FPS
        next_tick = time.monotonic()
        last = None
        while not self._stop.wait(max(0.0, next_tick - time.monotonic())):
            now = time.monotonic()
            next_tick = max(next_tick + interval, now - interval)
            if last is not None:
                fps = 1 / max(now - last, 1e-6)
                self._processing_fps = fps if self._processing_fps is None else 0.9 * self._processing_fps + 0.1 * fps
            last = now
            try:
                self._process(self._frame_set())
            except Exception:
                log.exception("processing failed")

    def _process(self, frames: FrameSet) -> None:
        with self._lock:
            if self._detector_reset:
                self._detector.reset()
                self._detector_reset = False
            settled = False
            if self._adjusted_at is not None:
                # What changes now is the image, not the board.
                self._detector.reset()
                if settled := frames.at - self._adjusted_at > ADJUST_TIME:
                    self._adjusted_at = None
            recorder = self._recorder
            settings = self._settings
        if settled:  # focusing moves the image a little
            self._calibrator.need(range(CAMERA_SLOTS))
        change = self._detector.feed(frames)
        if change is not None and change.kind in (ChangeKind.TAKEOUT, ChangeKind.SCENE):
            # The board is empty after a Takeout, so no dart hides a Calibration
            # point; after a change of scene, a camera may have moved.
            self._calibrator.need(range(CAMERA_SLOTS))
        self._calibrator.offer(frames, settings.cameras, settings.calibrate_automatically,
                               still=self._detector.state == DetectorState.STILL)
        if recorder is not None:
            if recorder.status().stopped:
                self._finish_recording(recorder)
            else:
                recorder.offer(frames)
                if change is not None:
                    recorder.add_change(change)
        if change is not None:
            with self._lock:
                self._change_count += 1
                self._changes.appendleft(ChangeSummary.of(self._change_count, change))
            log.info("%s (%s)", change.kind.value, ", ".join(
                "-" if c is None else f"{c.changed:.2%}" for c in change.cameras))
            for listener in self._listeners:
                try:
                    listener(change)
                except Exception:
                    log.exception("change listener failed")

    # Calibration

    def calibration(self, slot: int) -> CameraCalibration | None:
        """The Calibration camera ``slot`` (0-based) uses now, if it has one."""
        return self._calibrator.get(slot)

    def calibrate_now(self) -> None:
        """Calibrates every camera automatically, at the next moment the board is still."""
        if not self.settings.calibrate_automatically:
            raise EngineError("automatic Calibration is switched off in the settings")
        if not self._calibrator.can_calibrate:
            problem = self._calibrator.status()["model_problem"]
            raise EngineError(f"can't calibrate automatically: {problem}")
        self._calibrator.need(range(CAMERA_SLOTS))

    def calibrate_by_hand(self, slot: int, points: list[Pixel | None]) -> CameraCalibration:
        """Calibrates camera ``slot`` (0-based) from Calibration points a person
        clicked in its latest image. Raises CalibrationError if they don't make a Calibration."""
        frame = self.latest_frame(slot)
        if frame is None:
            raise EngineError(f"camera {slot + 1} has no image to calibrate")
        height, width = frame.image.shape[:2]
        return self._calibrator.set_manual(slot, points, self.settings.cameras[slot], (width, height))

    def forget_calibration(self, slot: int) -> None:
        self._calibrator.forget(slot)

    # Recordings

    def start_recording(self) -> str:
        settings = self.settings
        with self._lock:
            if self._recorder is not None:
                raise EngineError(f"already recording ({self._recorder.name})")
            if not any(self._cameras):
                raise EngineError("there are no cameras to record")
            started = datetime.now(UTC).astimezone()
            name = f"board{settings.board_number}-{started:%Y%m%d-%H%M%S}"
            try:
                self._recorder = Recorder(
                    self.recordings_dir,
                    name,
                    {
                        "board_number": settings.board_number,
                        "resolution": format_resolution(settings.resolution),
                        "cameras": list(settings.cameras),
                    },
                    CAMERA_SLOTS,
                )
            except RecordingError as e:
                raise EngineError(str(e)) from None
        return name

    def stop_recording(self) -> RecordingInfo:
        with self._lock:
            recorder = self._recorder
        if recorder is None:
            raise EngineError("not recording")
        self._finish_recording(recorder)
        return next(i for i in self.recordings() if i.name == recorder.name)

    def _finish_recording(self, recorder: Recorder) -> None:
        recorder.stop()
        with self._lock:
            if self._recorder is not recorder:
                return  # another thread finished it
            # Before letting go of it, so it can't be downloaded or deleted in between.
            if self._settings.compact_recordings and self._compactor is not None:
                self._compactor.submit(recorder.name)
            self._recorder = None

    def compact_recording(self, name: str) -> None:
        """Compacts a Recording in the background, also one that was interrupted."""
        with self._files_lock:
            with self._lock:
                if self._recorder is not None and self._recorder.name == name:
                    raise EngineError("stop the Recording before compacting it")
            if self._downloads[name]:
                raise EngineError("the Recording is being downloaded; compact it once that's done")
            try:
                find(self.recordings_dir, name)
            except RecordingError as e:
                raise NotFound(str(e)) from None
            if self._compactor is None:
                raise EngineError("the engine isn't running")
            # Only the Recording being made can be unfinished on purpose, so any
            # other one without a proper end was interrupted.
            self._compactor.submit(name, force=True)

    def compacting(self) -> list[str]:
        """Recordings being compacted, or waiting for it."""
        return self._compactor.busy() if self._compactor is not None else []

    def recordings(self) -> list[RecordingInfo]:
        return list_recordings(self.recordings_dir)

    def recording_path(self, name: str) -> Path:
        with self._lock:
            if self._recorder is not None and self._recorder.name == name:
                raise EngineError("stop the Recording before downloading it")
        if name in self.compacting():
            raise EngineError("the Recording is being compacted; download it once that's done")
        try:
            return find(self.recordings_dir, name)
        except RecordingError as e:
            raise NotFound(str(e)) from None

    @contextmanager
    def downloading(self, name: str) -> Iterator[Path]:
        """Gives the Recording's directory, and keeps it from being deleted or compacted meanwhile."""
        with self._files_lock:
            path = self.recording_path(name)
            self._downloads[name] += 1
        try:
            yield path
        finally:
            with self._files_lock:
                self._downloads[name] -= 1
                if not self._downloads[name]:
                    del self._downloads[name]

    def delete_recording(self, name: str) -> None:
        with self._files_lock:
            with self._lock:
                if self._recorder is not None and self._recorder.name == name:
                    raise EngineError("stop the Recording before deleting it")
            if name in self.compacting():
                raise EngineError("the Recording is being compacted; delete it once that's done")
            if self._downloads[name]:
                raise EngineError("the Recording is being downloaded; delete it once that's done")
            try:
                delete(self.recordings_dir, name)
            except RecordingError as e:
                raise NotFound(str(e)) from None
        log.info("deleted Recording %s", name)

    # Status

    def status(self) -> dict[str, Any]:
        with self._lock:
            settings = self._settings
            cameras = list(self._cameras)
            changes = list(self._changes)
            recorder = self._recorder
        camera_status = []
        for slot, camera in enumerate(cameras):
            entry: dict[str, Any] = {"slot": slot + 1, "device": settings.cameras[slot]}
            if camera is None:
                entry["state"] = "unassigned"
            else:
                s = camera.status()
                entry.update(
                    state=s.state.value, width=s.width, height=s.height,
                    fps=None if s.fps is None else round(s.fps, 1), error=s.error,
                )
            entry["calibration"] = self._calibrator.camera_status(slot)
            camera_status.append(entry)
        recording = None
        if recorder is not None:
            r = recorder.status()
            recording = {
                "name": r.name, "started": format_timestamp(r.started), "frames": r.frames,
                "dropped": r.dropped, "bytes": r.bytes,
            }
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        fps = self._processing_fps
        return {
            "version": __version__,
            "board_number": settings.board_number,
            "uptime": round(time.monotonic() - self._started_at),
            "cameras": camera_status,
            "cameras_running": sum(c["state"] == CameraState.RUNNING for c in camera_status),
            "detector": {
                "state": self._detector.state.value,
                "processing_fps": None if fps is None else round(fps, 1),
            },
            "calibration": {"automatic": settings.calibrate_automatically, **self._calibrator.status()},
            "changes": [c.to_json() for c in changes],
            "recording": recording,
            "compacting": self.compacting(),
            "disk_free": shutil.disk_usage(self.recordings_dir).free,
        }
