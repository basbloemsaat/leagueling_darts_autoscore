"""The engine for one Board: cameras, change detection, Calibration and Recording.

A processing thread takes a FrameSet from the cameras ``PROCESSING_FPS``
times a second, runs change detection on it and offers it to the Calibrator
and the current Recording. Settings can be changed while it runs; cameras are
only reopened if their own settings changed.

Recording starts by itself with the engine, unless that's switched off in the
settings, so a Board nobody looks after still collects footage. Once a
Recording is ``MAX_RECORDING`` long, a new one takes over without missing a
frame. When a Recording stops, it's finished and compacted in the background,
unless compacting is switched off. What was left behind when the engine last
stopped, by a power cut say, is finished and compacted when it starts.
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

from leagueling_darts_autoscore._commit import latest_commit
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
from leagueling_darts_autoscore.compaction import Compactor, lower_priority
from leagueling_darts_autoscore.controls import Control
from leagueling_darts_autoscore.keypoints import find_model, load_model
from leagueling_darts_autoscore.recording import (
    MAXIMUM_LENGTH,
    Recorder,
    RecordingError,
    RecordingInfo,
    delete,
    find,
    finish_interrupted,
    left_behind,
    list_recordings,
    mark_downloaded,
    mark_to_compact,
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

MAX_RECORDING = 30 * 60.0
"""Seconds after which a new Recording takes over."""
EMPTY_BOARD_WINDOW = 2 * 60.0
"""In this many seconds before that, it already does when the board is empty.
Otherwise the new Recording starts with darts in the board that it doesn't
show landing, and nothing in it can be used for training until they're out."""
EMPTY_BOARD_TIME = 1.0
"""Seconds since a Takeout before a new Recording takes over, so the frames after it are in the same Recording."""
AUTOMATIC_RETRY = 60.0
"""Seconds before trying again to start recording automatically, if it failed or stopped by itself."""
AUTOMATIC_FREE_BYTES = 3 << 30
"""Recording only starts automatically with this much disk space free: enough
for a full Recording before it's compacted, and what must stay free."""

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
        self._recording_since = 0.0
        """When the current Recording started; this and the next three are ``time.monotonic()``."""
        self._start_recording_at: float | None = None
        """From when to start recording automatically; None if it isn't needed."""
        self._split_again_at = 0.0
        """From when to try again to let a new Recording take over, after that failed."""
        self._last_change: tuple[ChangeKind, float] | None = None
        """The latest Change, and when it was over."""
        self._finishing: list[Recorder] = []
        """Recordings that have stopped, but are still being written."""
        self._finished = threading.Condition(self._lock)
        """Notified when one is gone from ``_finishing``."""
        self._interrupted: list[str] = []
        """Recordings that were interrupted before the engine started, and are yet to be finished."""
        self._cleaner: threading.Thread | None = None
        self._changes: deque[ChangeSummary] = deque(maxlen=RECENT_CHANGES)
        self._change_count = 0
        self._listeners: list[Callable[[Change], None]] = []
        self._processing_fps: float | None = None
        self._started_at = time.monotonic()
        self._commit = latest_commit()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._compactor: Compactor | None = None
        self._files_lock = threading.Lock()
        """Held while a Recording is deleted, or while starting to download or
        compact one, so those never get in each other's way."""
        self._downloads: Counter[str] = Counter()
        """How many downloads of each Recording are under way."""
        self._recordings_revision = 0
        """Goes up when a Recording is deleted or was downloaded, so the web interface knows to look again."""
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
        self._clean_up()
        if self.settings.record_automatically and any(self.settings.cameras):
            self._start_recording_at = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if self._cleaner is not None:
            self._cleaner.join()
        with self._finished:
            self._finished.wait_for(lambda: not self._finishing)
        if self._compactor is not None:
            self._compactor.stop()
        self._calibrator.stop()
        with self._lock:
            recorder, self._recorder = self._recorder, None
            cameras, self._cameras = self._cameras, [None] * CAMERA_SLOTS
        if recorder is not None:
            recorder.stop("leagueling darts autoscore stopped")
            self._mark_to_compact(recorder.name)  # when the engine starts again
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
        if recorder is None:
            recorder = self._start_recording_automatically(frames, settings)
        elif recorder.status().stopped:  # by itself: the disk is full, say
            self._recording_stopped(recorder)
            recorder = None
        if recorder is not None:
            recorder.offer(frames)
            if change is not None:
                recorder.add_change(change)
        if change is not None:
            self._last_change = change.kind, frames.at
        if recorder is not None and self._time_to_split(frames.at):
            self._split_recording(recorder)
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
        self._calibrator.need(range(CAMERA_SLOTS))

    def calibrate_by_hand(self, slot: int, points: list[Pixel | None]) -> CameraCalibration:
        """Calibrates camera ``slot`` (0-based) from Calibration points a person
        clicked in its latest image. Raises CalibrationError if they don't make a Calibration."""
        frame = self.latest_frame(slot)
        if frame is None:
            raise EngineError(f"camera {slot + 1} has no image to calibrate")
        height, width = frame.image.shape[:2]
        return self._calibrator.set_manual(slot, points, self.settings.cameras[slot], (width, height))

    def calibrate_with_twenty(self, slot: int, pixel: Pixel) -> CameraCalibration:
        """Calibrates camera ``slot`` (0-based) by the board's colours, now that a
        person clicked the 20 in its latest image. Raises CalibrationError if it can't be done."""
        frame = self.latest_frame(slot)
        if frame is None:
            raise EngineError(f"camera {slot + 1} has no image to calibrate")
        return self._calibrator.set_twenty(slot, pixel, frame.image, self.settings.cameras[slot])

    def forget_calibration(self, slot: int) -> None:
        self._calibrator.forget(slot)

    # Recordings

    def start_recording(self) -> str:
        with self._lock:
            if self._recorder is not None:
                raise EngineError(f"already recording ({self._recorder.name})")
            if not any(self._cameras):
                raise EngineError("there are no cameras to record")
            self._recorder = self._new_recorder()
            return self._recorder.name

    def _new_recorder(self, first_frame: int = 1) -> Recorder:
        """Starts a Recording. Called with the lock held."""
        settings = self._settings
        started = datetime.now(UTC).astimezone()
        try:
            recorder = Recorder(
                self.recordings_dir,
                f"board{settings.board_number}-{started:%Y%m%d-%H%M%S}",
                {
                    "board_number": settings.board_number,
                    "resolution": format_resolution(settings.resolution),
                    "cameras": list(settings.cameras),
                },
                CAMERA_SLOTS,
                first_frame=first_frame,
                skip_unchanged=self._detector.config if settings.compact_recordings else None,
            )
        except (RecordingError, OSError) as e:
            raise EngineError(str(e)) from None
        self._recording_since = time.monotonic()
        self._start_recording_at = None
        return recorder

    def stop_recording(self) -> RecordingInfo:
        """Stops recording, until someone starts it or the engine is restarted."""
        with self._lock:
            self._start_recording_at = None
            recorder, self._recorder = self._recorder, None
            if recorder is None:
                raise EngineError("not recording")
            self._finishing.append(recorder)
        self._finish_recording(recorder)
        return next(i for i in self.recordings() if i.name == recorder.name)

    def _finish_recording(self, recorder: Recorder, reason: str = "stopped") -> None:
        """Waits until a Recording in ``_finishing`` is written, and has it compacted."""
        recorder.stop(reason)
        # Before letting go of it, so it can't be downloaded or deleted in between.
        if self._mark_to_compact(recorder.name) and self._compactor is not None:
            self._compactor.submit(recorder.name)
        with self._finished:
            self._finishing.remove(recorder)
            self._finished.notify_all()

    def _mark_to_compact(self, name: str) -> bool:
        """Whether a Recording that was just finished is to be compacted. If
        so, that's noted, so it still happens if the engine stops first."""
        if not self.settings.compact_recordings:
            return False
        try:
            mark_to_compact(self.recordings_dir / name)
        except (RecordingError, OSError) as e:
            log.warning("can't note that %s is to be compacted: %s", name, e)
        return True

    def _clean_up(self) -> None:
        """Finishes and compacts, in the background, what was left behind when
        the engine last stopped. Called before anything is recorded."""
        self._interrupted, to_compact = left_behind(self.recordings_dir)
        if self.settings.compact_recordings and self._compactor is not None:
            for name in to_compact:
                self._compactor.submit(name)
        if self._interrupted:
            self._cleaner = threading.Thread(target=self._finish_interrupted, name="cleaner", daemon=True)
            self._cleaner.start()

    def _finish_interrupted(self) -> None:
        lower_priority()
        for name in list(self._interrupted):
            try:
                finished = finish_interrupted(self.recordings_dir / name, self._stop.is_set)
            except Exception:  # noqa: BLE001 - one bad Recording mustn't stop the others being finished
                log.exception("could not finish %s, which was interrupted", name)
                finished = False
            if finished and self._mark_to_compact(name) and self._compactor is not None:
                self._compactor.submit(name)
            with self._lock:
                self._interrupted.remove(name)

    def _finish_in_background(self, recorder: Recorder, reason: str = "stopped") -> None:
        """So detecting changes and the next Recording aren't held up."""
        threading.Thread(target=self._finish_recording, args=(recorder, reason),
                         name=f"finish {recorder.name}", daemon=True).start()

    def _start_recording_automatically(self, frames: FrameSet, settings: Settings) -> Recorder | None:
        """Starts recording if that's due and there's something to record."""
        with self._lock:
            due = self._start_recording_at
            if (due is None or frames.at < due or not settings.record_automatically or self._recorder is not None
                    or not any(frames.frames)):
                return None
            try:
                self.recordings_dir.mkdir(parents=True, exist_ok=True)
                free = shutil.disk_usage(self.recordings_dir).free
                if free < AUTOMATIC_FREE_BYTES:
                    raise EngineError(f"not enough disk space: {free / 1e9:.1f} GB free")
                self._recorder = self._new_recorder()
            except (EngineError, OSError) as e:
                log.warning("can't start recording automatically, trying again in %d seconds: %s", AUTOMATIC_RETRY, e)
                self._start_recording_at = frames.at + AUTOMATIC_RETRY
            return self._recorder

    def _recording_stopped(self, recorder: Recorder) -> None:
        """Finishes a Recording that stopped by itself. If recording is automatic, it starts again when it can."""
        with self._lock:
            if self._recorder is not recorder:
                return  # someone stopped it
            self._recorder = None
            self._finishing.append(recorder)
            if self._settings.record_automatically:
                self._start_recording_at = time.monotonic() + AUTOMATIC_RETRY
        self._finish_in_background(recorder)

    def _time_to_split(self, now: float) -> bool:
        length = now - self._recording_since
        if length < MAX_RECORDING - EMPTY_BOARD_WINDOW or now < self._split_again_at:
            return False
        if length >= MAX_RECORDING:
            return True
        if self._last_change is None or self._detector.state != DetectorState.STILL:
            return False
        kind, at = self._last_change
        return kind == ChangeKind.TAKEOUT and now - at >= EMPTY_BOARD_TIME

    def _split_recording(self, recorder: Recorder) -> None:
        """Lets a new Recording take over from ``recorder``, starting with the next frame."""
        with self._lock:
            if self._recorder is not recorder:
                return  # someone stopped it
            try:
                self._recorder = self._new_recorder(recorder.next_frame)
            except EngineError as e:  # better too long than missing frames
                log.warning("can't start a new Recording, so %s goes on: %s", recorder.name, e)
                self._split_again_at = time.monotonic() + 10
                return
            self._finishing.append(recorder)
        self._finish_in_background(recorder, MAXIMUM_LENGTH)

    def _check_not_recording(self, name: str, action: str) -> None:
        with self._lock:
            if self._recorder is not None and self._recorder.name == name:
                raise EngineError(f"stop the Recording before {action} it")
            if name in self._interrupted or any(r.name == name for r in self._finishing):
                raise EngineError("the Recording is still being saved, try again in a moment")

    def saving(self) -> list[str]:
        """Recordings that have stopped, but aren't finished yet."""
        with self._lock:
            return [*self._interrupted, *(r.name for r in self._finishing)]

    def compact_recording(self, name: str) -> None:
        """Compacts a Recording in the background, also one that was interrupted."""
        with self._files_lock:
            self._check_not_recording(name, "compacting")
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
        self._check_not_recording(name, "downloading")
        if name in self.compacting():
            raise EngineError("the Recording is being compacted; download it once that's done")
        try:
            return find(self.recordings_dir, name)
        except RecordingError as e:
            raise NotFound(str(e)) from None

    @contextmanager
    def downloading(self, name: str) -> Iterator[Path]:
        """Gives the Recording's directory, and keeps it from being deleted or
        compacted meanwhile. Unless that raises an exception, it's then marked as downloaded."""
        with self._files_lock:
            path = self.recording_path(name)
            self._downloads[name] += 1
        try:
            yield path
            try:
                mark_downloaded(path)
            except OSError as e:
                log.warning("can't note that %s was downloaded: %s", name, e)
        finally:
            with self._files_lock:
                self._recordings_revision += 1
                self._downloads[name] -= 1
                if not self._downloads[name]:
                    del self._downloads[name]

    def downloads(self) -> list[str]:
        """Recordings that are being downloaded."""
        return list(self._downloads)

    def delete_recording(self, name: str) -> None:
        with self._files_lock:
            self._check_not_recording(name, "deleting")
            if name in self.compacting():
                raise EngineError("the Recording is being compacted; delete it once that's done")
            if self._downloads[name]:
                raise EngineError("the Recording is being downloaded; delete it once that's done")
            try:
                delete(self.recordings_dir, name)
            except RecordingError as e:
                raise NotFound(str(e)) from None
            self._recordings_revision += 1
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
                "dropped": r.dropped, "skipped": r.skipped, "bytes": r.bytes,
            }
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        fps = self._processing_fps
        return {
            "version": __version__,
            "commit": self._commit,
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
            "saving": self.saving(),
            "compacting": self.compacting(),
            "downloading": self.downloads(),
            "recordings_revision": self._recordings_revision,
            "disk_free": shutil.disk_usage(self.recordings_dir).free,
        }
