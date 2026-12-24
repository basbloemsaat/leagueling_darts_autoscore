"""Adjusting a camera's image: exposure, white balance, focus and the like.

Webcams adjust these by themselves, all the time. That makes cameras of the
same Board look different from each other, and makes the image change when
nothing on the board did. So each can be fixed at a value in the web interface.

The camera's driver says which adjustments it has and between which values
(V4L2 controls; Linux only). OpenCV can set them too, but can't tell that. A
V4L2 device may be opened more than once, so this works while OpenCV is reading
images from it.
"""

from __future__ import annotations

import logging
import os
import struct
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _Kind:
    control: int
    """V4L2 control with the value."""
    auto: int | None = None
    """V4L2 control that says whether the camera chooses the value by itself."""


_EXPOSURE_AUTO = 0x9A0901

ADJUSTMENTS: dict[str, _Kind] = {
    "exposure": _Kind(0x9A0902, _EXPOSURE_AUTO),
    "gain": _Kind(0x980913),
    "white_balance": _Kind(0x98091A, 0x98090C),
    "focus": _Kind(0x9A090A, 0x9A090C),
    "brightness": _Kind(0x980900),
    "contrast": _Kind(0x980901),
}
"""What can be adjusted, if the camera has it. ``exposure`` is in units of
0.1 ms, ``white_balance`` in kelvin; the others have no unit."""

MAX_EXPOSURE = 1000
"""0.1 s, the time between two frames for change detection. Cameras offer far
longer exposures, but would give fewer frames than it needs."""


@dataclass(frozen=True, slots=True)
class Control:
    """One adjustment of one camera, as it is now."""

    name: str
    minimum: int
    maximum: int
    step: int
    default: int
    value: int
    automatic: bool | None = None
    """Whether the camera chooses the value by itself; None if it never does."""

    def nearest(self, value: int) -> int:
        """The value the camera can be set to that is nearest to ``value``."""
        steps = round((min(max(value, self.minimum), self.maximum) - self.minimum) / self.step)
        return min(self.minimum + steps * self.step, self.maximum)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


# V4L2, from linux/videodev2.h; the same on every 64-bit Linux.

_QUERYCTRL, _QUERYCTRL_FORMAT = 0xC0445624, "=II32siiiiI8x"  # id, type, name, min, max, step, default, flags
_G_CTRL, _S_CTRL, _CTRL_FORMAT = 0xC008561B, 0xC008561C, "=Ii"  # id, value
_QUERYMENU, _QUERYMENU_FORMAT = 0xC02C5625, "=II32s4x"  # id, index, name
_DISABLED, _READ_ONLY = 0x1, 0x4
_EXPOSURE_MANUAL = 1
_EXPOSURE_AUTOMATIC = (3, 0, 2)
"""Aperture priority, which is what webcams have, then fully automatic, then shutter priority."""

Ioctl = Callable[[int, int, bytes], bytes]


def _system_ioctl(fd: int, request: int, data: bytes) -> bytes:
    import fcntl  # there's none on Windows, where Recordings can still be labeled

    return fcntl.ioctl(fd, request, data)


class V4L2Controls:
    """The adjustments of the camera at ``path``."""

    def __init__(self, path: str, ioctl: Ioctl = _system_ioctl) -> None:
        self.path = path
        self._ioctl = ioctl

    def read(self) -> list[Control]:
        """Every adjustment the camera has. Raises OSError if it can't be opened."""
        with self._open() as fd:
            return [c for name in ADJUSTMENTS if (c := self._read(fd, name)) is not None]

    def apply(self, values: Mapping[str, int], reset: Iterable[str] = ()) -> None:
        """Fixes adjustments at ``values``, and gives those in ``reset`` back
        to the camera: automatic if it can do that, else the default. What the
        camera doesn't have, or refuses, is logged and skipped."""
        with self._open() as fd:
            for name in reset:
                if name not in values:
                    self._try(fd, name, None)
            for name, value in values.items():
                self._try(fd, name, value)

    def _try(self, fd: int, name: str, value: int | None) -> None:
        try:
            control = self._read(fd, name)
            if control is None:
                if value is not None:
                    log.warning("camera %s has no adjustable %s", self.path, name.replace("_", " "))
                return
            kind = ADJUSTMENTS[name]
            if control.automatic is not None:  # first, as a camera refuses a value while it's automatic
                assert kind.auto is not None
                self._set(fd, kind.auto, self._auto_value(fd, kind.auto, automatic=value is None))
            if value is not None:
                self._set(fd, kind.control, control.nearest(value))
            elif control.automatic is None:
                self._set(fd, kind.control, control.default)
        except OSError as e:
            log.warning("camera %s: can't adjust %s: %s", self.path, name.replace("_", " "), e)

    def _read(self, fd: int, name: str) -> Control | None:
        kind = ADJUSTMENTS[name]
        found = self._query(fd, kind.control)
        if found is None:
            return None
        minimum, maximum, step, default = found
        if name == "exposure":
            maximum = max(minimum, min(maximum, MAX_EXPOSURE))
        automatic = None
        if kind.auto is not None and self._query(fd, kind.auto) is not None:
            setting = self._get(fd, kind.auto)
            automatic = setting != _EXPOSURE_MANUAL if kind.auto == _EXPOSURE_AUTO else bool(setting)
        return Control(name, minimum, maximum, max(step, 1), default, self._get(fd, kind.control), automatic)

    def _auto_value(self, fd: int, control: int, automatic: bool) -> int:
        if control != _EXPOSURE_AUTO:
            return int(automatic)
        if not automatic:
            return _EXPOSURE_MANUAL
        for choice in _EXPOSURE_AUTOMATIC:
            try:
                self._ioctl(fd, _QUERYMENU, struct.pack(_QUERYMENU_FORMAT, control, choice, b""))
                return choice
            except OSError:
                continue  # the camera doesn't have this one
        raise OSError("it has no automatic exposure")

    def _query(self, fd: int, control: int) -> tuple[int, int, int, int] | None:
        """Lowest and highest value, step and default; None if the camera doesn't have it."""
        try:
            data = self._ioctl(fd, _QUERYCTRL, struct.pack(_QUERYCTRL_FORMAT, control, 0, b"", 0, 0, 0, 0, 0))
        except OSError:
            return None
        _, _, _, minimum, maximum, step, default, flags = struct.unpack(_QUERYCTRL_FORMAT, data)
        return None if flags & (_DISABLED | _READ_ONLY) else (minimum, maximum, step, default)

    def _get(self, fd: int, control: int) -> int:
        return struct.unpack(_CTRL_FORMAT, self._ioctl(fd, _G_CTRL, struct.pack(_CTRL_FORMAT, control, 0)))[1]

    def _set(self, fd: int, control: int, value: int) -> None:
        self._ioctl(fd, _S_CTRL, struct.pack(_CTRL_FORMAT, control, value))

    @contextmanager
    def _open(self) -> Iterator[int]:
        fd = os.open(self.path, os.O_RDWR | getattr(os, "O_NONBLOCK", 0))
        try:
            yield fd
        finally:
            os.close(fd)
