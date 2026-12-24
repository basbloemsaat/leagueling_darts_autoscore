"""Camera capture: each camera reads frames in its own thread and keeps only
the latest one, so whoever processes frames always gets a current image and
never a backlog.

A camera device is one of:

- a V4L2 device such as ``/dev/v4l/by-path/...-video-index0`` or ``/dev/video0``;
- a video file, played in a loop at its own frame rate (for trying out footage);
- ``synthetic``: a made-up board with darts landing on it, for development
  without cameras (see ``leagueling_darts_autoscore.synthetic``).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple, Protocol

import cv2
import numpy as np

from leagueling_darts_autoscore.controls import Control, V4L2Controls
from leagueling_darts_autoscore.settings import SYNTHETIC_DEVICE

log = logging.getLogger(__name__)

RETRY_DELAY = 2.0
"""Seconds between attempts to (re)open a camera that failed."""

CAPTURE_FPS = 10.0
"""Frames per second taken from a camera device: as many as the engine looks
at. More would only take USB bandwidth and time to decode, which are better
spent on using every image at full resolution (ADR 0012)."""


@dataclass(frozen=True, slots=True, eq=False)
class Frame:
    """One image from one camera."""

    image: np.ndarray
    """BGR, uint8, height x width x 3."""
    captured_at: float
    """``time.monotonic()`` when the frame was read."""
    number: int
    """Counts up from 1 for every frame the camera delivers."""


class FrameSet(NamedTuple):
    """The latest frame from every camera slot at one moment."""

    time: datetime
    """Wall-clock time (UTC) the set was taken."""
    at: float
    """``time.monotonic()`` the set was taken."""
    frames: tuple[Frame | None, ...]
    """One per camera slot; None if the slot has no current frame."""


class CameraState(StrEnum):
    CONNECTING = "connecting"
    RUNNING = "running"
    ERROR = "error"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class CameraStatus:
    device: str
    state: CameraState
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    error: str | None = None


class Camera(Protocol):
    device: str

    def latest(self) -> Frame | None: ...

    def status(self) -> CameraStatus: ...

    def controls(self) -> list[Control]:
        """What can be adjusted about its image, as it is now. Raises OSError if the camera can't say."""
        ...

    def adjust(self, values: Mapping[str, int], reset: Iterable[str] = ()) -> None:
        """Fixes these adjustments, also when the camera is reopened. Those in
        ``reset``, and those fixed before but not now, go back to the camera."""
        ...

    def close(self) -> None: ...


class ThreadedCamera:
    """Base class: reads frames in a background thread, reopening the source
    after failures. Subclasses implement ``_open``, ``_read`` and ``_release``,
    and ``controls`` and ``_apply`` if the image can be adjusted."""

    def __init__(self, device: str, resolution: tuple[int, int]) -> None:
        self.device = device
        self.resolution = resolution
        self._lock = threading.Lock()
        self._latest: Frame | None = None
        self._state = CameraState.CONNECTING
        self._error: str | None = None
        self._fps: float | None = None
        self._count = 0
        self._adjustments: dict[str, int] = {}
        self._adjust_lock = threading.Lock()
        """Held while adjusting, so the latest adjustments are also the last ones applied."""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"camera {device}", daemon=True)
        self._thread.start()

    def latest(self) -> Frame | None:
        with self._lock:
            return self._latest

    def status(self) -> CameraStatus:
        with self._lock:
            frame = self._latest
            height, width = frame.image.shape[:2] if frame is not None else (None, None)
            return CameraStatus(self.device, self._state, width, height, self._fps, self._error)

    def controls(self) -> list[Control]:
        return []

    def adjust(self, values: Mapping[str, int], reset: Iterable[str] = ()) -> None:
        with self._adjust_lock:
            removed = (self._adjustments.keys() | set(reset)) - values.keys()
            self._adjustments = dict(values)
            self._try_apply(removed)

    def _try_apply(self, reset: Iterable[str] = ()) -> None:
        if not self._adjustments and not reset:
            return  # never touch a camera nobody adjusted
        try:
            self._apply(self._adjustments, reset)
        except OSError as e:  # not connected, say: it's done when the camera is opened
            log.warning("camera %s: can't be adjusted now: %s", self.device, e)

    def _apply(self, values: Mapping[str, int], reset: Iterable[str]) -> None:
        pass

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        with self._lock:
            self._state = CameraState.STOPPED
            self._latest = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._open()
                with self._adjust_lock:
                    self._try_apply()
                while not self._stop.is_set():
                    self._publish(self._read())
            except Exception as e:  # noqa: BLE001 - any failure means: try again later
                message = str(e) or type(e).__name__
                with self._lock:
                    was = self._error
                    self._state, self._error, self._latest, self._fps = CameraState.ERROR, message, None, None
                if message != was:
                    log.warning("camera %s: %s", self.device, message)
            finally:
                try:
                    self._release()
                except Exception:  # noqa: BLE001
                    log.exception("camera %s: error while closing", self.device)
            self._stop.wait(RETRY_DELAY)

    def _publish(self, image: np.ndarray) -> None:
        now = time.monotonic()
        with self._lock:
            previous = self._latest
            self._count += 1
            self._latest = Frame(image, now, self._count)
            if self._state != CameraState.RUNNING:
                log.info("camera %s: running at %dx%d", self.device, image.shape[1], image.shape[0])
            self._state, self._error = CameraState.RUNNING, None
            if previous is not None and now > previous.captured_at:
                fps = 1 / (now - previous.captured_at)
                self._fps = fps if self._fps is None else 0.9 * self._fps + 0.1 * fps

    def _open(self) -> None:
        raise NotImplementedError

    def _read(self) -> np.ndarray:
        raise NotImplementedError

    def _release(self) -> None:
        pass


class OpenCVCamera(ThreadedCamera):
    """A V4L2 device, or a video file played in a loop."""

    def __init__(self, device: str, resolution: tuple[int, int]) -> None:
        self._capture: cv2.VideoCapture | None = None
        self._is_file = not device.startswith("/dev/") and not device.isdigit()
        self._frame_interval = 1 / CAPTURE_FPS
        self._next_frame = 0.0
        super().__init__(device, resolution)

    @property
    def _path(self) -> str:
        return f"/dev/video{self.device}" if self.device.isdigit() else self.device

    def controls(self) -> list[Control]:
        return [] if self._is_file else V4L2Controls(self._path).read()

    def _apply(self, values: Mapping[str, int], reset: Iterable[str]) -> None:
        if not self._is_file:
            V4L2Controls(self._path).apply(values, reset)

    def _open(self) -> None:
        if self._is_file:
            if not os.path.isfile(self.device):
                raise OSError(f"no such device or video file: {self.device}")
            capture = cv2.VideoCapture(self.device)
        else:
            check_device(self._path)
            capture = cv2.VideoCapture(int(self.device) if self.device.isdigit() else self.device, cv2.CAP_V4L2)
        self._capture = capture
        if not capture.isOpened():
            raise OSError("could not open")
        if self._is_file:
            fps = capture.get(cv2.CAP_PROP_FPS) or CAPTURE_FPS
            self._frame_interval = 1 / fps
            self._next_frame = time.monotonic()
        else:
            # USB 2 has no room for three cameras at 720p uncompressed.
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
            capture.set(cv2.CAP_PROP_FPS, CAPTURE_FPS)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            actual = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            if actual != tuple(self.resolution):
                log.warning(
                    "camera %s doesn't offer %dx%d; it gives %dx%d instead",
                    self.device, *self.resolution, *actual,
                )

    def _read(self) -> np.ndarray:
        assert self._capture is not None
        if self._is_file:
            self._stop.wait(max(0.0, self._next_frame - time.monotonic()))
            self._next_frame += self._frame_interval
            ok, image = self._capture.read()
            if not ok:  # end of the file: start again
                self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, image = self._capture.read()
        else:
            # Many cameras can't go as slow as asked for. The frames in between
            # are fetched, to stay up to date, but not decoded.
            while ok := self._capture.grab():
                now = time.monotonic()
                if now >= self._next_frame - 0.01 or self._stop.is_set():
                    self._next_frame = max(self._next_frame + self._frame_interval, now)
                    break
            image = None
            if ok:
                ok, image = self._capture.retrieve()
        if not ok or image is None:
            raise OSError("stopped delivering frames")
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        return image

    def _release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


def check_device(path: str) -> None:
    """Raises OSError with a message meant for a person if ``path`` can't be opened."""
    if not os.path.exists(path):
        raise OSError("not connected")
    if not os.access(path, os.R_OK | os.W_OK):
        raise OSError("permission denied: add the user running leagueling darts autoscore to the 'video' group")


def open_camera(device: str, resolution: tuple[int, int]) -> Camera | None:
    """Starts reading from ``device``; None for an empty camera slot."""
    if not device:
        return None
    if device == SYNTHETIC_DEVICE or device.startswith(SYNTHETIC_DEVICE + ":"):
        from leagueling_darts_autoscore.synthetic import SyntheticCamera

        return SyntheticCamera(device, resolution)
    return OpenCVCamera(device, resolution)


class DeviceInfo(NamedTuple):
    path: str
    """What to put in the settings."""
    name: str
    """What the camera calls itself, plus where it is plugged in."""


def list_devices(dev: Path = Path("/dev"), sys_class: Path = Path("/sys/class/video4linux")) -> list[DeviceInfo]:
    """Cameras that can be assigned to a slot.

    USB cameras are listed by the port they're plugged into
    (``/dev/v4l/by-path/...``): identical webcams usually have identical
    names and no serial number, but a port stays the same across reboots as
    long as nobody swaps the cables.
    """
    devices = []
    seen = set()
    by_path = dev / "v4l" / "by-path"
    candidates = sorted(by_path.glob("*-video-index0")) if by_path.is_dir() else []
    # Newer udev makes two links per camera, "-usb-" and "-usbv2-"; sorting puts "-usb-" first.
    for link in candidates:
        target = link.resolve()
        if target.name in seen:
            continue
        seen.add(target.name)
        devices.append(DeviceInfo(str(link), f"{_sysfs_name(sys_class, target.name)} ({_port(link.name)})"))
    for node in sorted(dev.glob("video*"), key=lambda p: (len(p.name), p.name)):
        if node.name in seen or not _is_capture_node(sys_class, node.name):
            continue
        devices.append(DeviceInfo(str(node), _sysfs_name(sys_class, node.name)))
    devices.append(DeviceInfo(SYNTHETIC_DEVICE, "Synthetic board, for development"))
    return devices


def _sysfs_name(sys_class: Path, node: str) -> str:
    try:
        return (sys_class / node / "name").read_text().strip() or node
    except OSError:
        return node


def _is_capture_node(sys_class: Path, node: str) -> bool:
    """USB cameras create a second node for metadata, with index 1."""
    try:
        return (sys_class / node / "index").read_text().strip() == "0"
    except OSError:
        return True


def _port(by_path_name: str) -> str:
    """``platform-xhci-hcd.1-usb-0:2:1.0-video-index0`` → ``USB port 2``."""
    usb = by_path_name.partition("-usb-")[2] or by_path_name.partition("-usbv2-")[2]
    if usb:
        ports = usb.partition(":")[2].partition(":")[0]  # "0:2:1.0" → "2", "0:1.3:1.0" → "1.3"
        if ports:
            return f"USB port {ports}"
    return by_path_name.removesuffix("-video-index0")
