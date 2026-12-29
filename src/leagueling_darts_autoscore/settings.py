"""Engine settings, stored in a TOML file and changed through the web interface.

See ADR 0009. The file looks like this::

    [scorekeeper]
    url = "http://localhost:12344/score/{boardid}"

    [cameras]
    resolution = "1280x720"
    devices = ["/dev/v4l/by-path/...-video-index0", "", ""]

    [cameras.adjustments."/dev/v4l/by-path/...-video-index0"]
    exposure = 150
    white_balance = 4500

    [recordings]
    automatic = true
    compact = true

    [calibration]
    automatic = true

The same structure, as JSON, is what the web interface reads and writes.
"""

from __future__ import annotations

import os
import tempfile
import tomllib
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tomli_w

from leagueling_darts_autoscore._parsing import is_int
from leagueling_darts_autoscore.controls import ADJUSTMENTS
from leagueling_darts_autoscore.report import BOARD_ID_PLACEHOLDER, DEFAULT_URL, ConfigError, ReporterConfig

CAMERA_SLOTS = 3
"""Cameras in the reference rig (ADR 0001). A slot may be left empty."""

RESOLUTIONS = ((640, 480), (800, 600), (960, 540), (1280, 720))
"""Camera resolutions that can be chosen (ADR 0005)."""

SYNTHETIC_DEVICE = "synthetic"
"""A made-up camera for development; may be used in several slots."""


class SettingsError(ValueError):
    """Settings that can't be used, with a message meant for a person."""


def format_resolution(resolution: tuple[int, int]) -> str:
    return f"{resolution[0]}x{resolution[1]}"


@dataclass(frozen=True, slots=True)
class Settings:
    scorekeeper_url: str = DEFAULT_URL
    resolution: tuple[int, int] = (1280, 720)
    cameras: tuple[str, ...] = ("",) * CAMERA_SLOTS
    """The device for each camera slot, or "" for none."""
    compact_recordings: bool = True
    """Compact each Recording when it stops (see ``leagueling_darts_autoscore.compaction``)."""
    record_automatically: bool = True
    """Start recording when the engine starts, without anyone asking for it."""
    calibrate_automatically: bool = True
    """Calibrate the cameras by themselves (see ``leagueling_darts_autoscore.calibrator``); if not,
    only when someone clicks the 20 or the Calibration points."""
    adjustments: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    """Per camera device, what's fixed at which value (see
    ``leagueling_darts_autoscore.controls``). The rest is left to the camera."""

    def __post_init__(self) -> None:
        try:
            ReporterConfig(str(uuid.UUID(int=0)), url=self.scorekeeper_url).resolved_url()
        except ConfigError as e:
            raise SettingsError(str(e)) from None
        if tuple(self.resolution) not in RESOLUTIONS:
            choices = ", ".join(map(format_resolution, RESOLUTIONS))
            raise SettingsError(f"resolution must be one of {choices}, got {self.resolution!r}")
        if len(self.cameras) != CAMERA_SLOTS or not all(isinstance(c, str) for c in self.cameras):
            raise SettingsError(f"there must be exactly {CAMERA_SLOTS} camera devices (use \"\" for none)")
        cameras = tuple(c.strip() for c in self.cameras)
        in_use = [c for c in cameras if c and c != SYNTHETIC_DEVICE]
        if len(in_use) != len(set(in_use)):
            raise SettingsError("each camera device can only be used in one slot")
        if not isinstance(self.compact_recordings, bool):
            raise SettingsError(f"compacting Recordings must be true or false, got {self.compact_recordings!r}")
        if not isinstance(self.record_automatically, bool):
            raise SettingsError(f"automatic recording must be true or false, got {self.record_automatically!r}")
        if not isinstance(self.calibrate_automatically, bool):
            raise SettingsError(
                f"automatic Calibration must be true or false, got {self.calibrate_automatically!r}")
        if not isinstance(self.adjustments, Mapping):
            raise SettingsError(f"camera adjustments must be a table, got {self.adjustments!r}")
        for device, values in self.adjustments.items():
            check_adjustments(device, values)
        object.__setattr__(self, "adjustments", {d: dict(v) for d, v in self.adjustments.items() if v})
        object.__setattr__(self, "resolution", tuple(self.resolution))
        object.__setattr__(self, "cameras", cameras)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "scorekeeper": {"url": self.scorekeeper_url},
            "cameras": {
                "resolution": format_resolution(self.resolution),
                "devices": list(self.cameras),
            },
            "recordings": {"automatic": self.record_automatically, "compact": self.compact_recordings},
            "calibration": {"automatic": self.calibrate_automatically},
        }
        if self.adjustments:
            data["cameras"]["adjustments"] = {d: dict(v) for d, v in self.adjustments.items()}
        return data

    @classmethod
    def from_dict(cls, data: Any, base: Settings | None = None) -> Settings:
        """Parses the structure written by ``to_dict``. Missing values are
        taken from ``base``, or are the defaults."""
        defaults = base or cls()
        root = _Table(data, "settings")
        scorekeeper = _Table(root.pop("scorekeeper", {}), "[scorekeeper]")
        cameras = _Table(root.pop("cameras", {}), "[cameras]")
        recordings = _Table(root.pop("recordings", {}), "[recordings]")
        calibration = _Table(root.pop("calibration", {}), "[calibration]")
        url = scorekeeper.pop("url", defaults.scorekeeper_url)
        resolution = cameras.pop("resolution", format_resolution(defaults.resolution))
        devices = cameras.pop("devices", list(defaults.cameras))
        adjustments = cameras.pop("adjustments", defaults.adjustments)
        compact = recordings.pop("compact", defaults.compact_recordings)
        record = recordings.pop("automatic", defaults.record_automatically)
        calibrate = calibration.pop("automatic", defaults.calibrate_automatically)
        for table in (root, scorekeeper, cameras, recordings, calibration):
            table.reject_leftovers()

        if not isinstance(url, str):
            raise SettingsError(f"Scorekeeper URL must be text, got {url!r}")
        if not isinstance(resolution, str):
            raise SettingsError(f"resolution must be text such as \"1280x720\", got {resolution!r}")
        if not isinstance(devices, list):
            raise SettingsError(f"camera devices must be a list, got {devices!r}")
        return cls(
            scorekeeper_url=url.strip(),
            resolution=_parse_resolution(resolution),
            cameras=tuple(devices),
            compact_recordings=compact,
            record_automatically=record,
            calibrate_automatically=calibrate,
            adjustments=adjustments,
        )


def check_adjustments(device: str, values: Any) -> None:
    """Raises SettingsError unless ``values`` are adjustments and what to fix them at."""
    if not isinstance(values, Mapping):
        raise SettingsError(f"the adjustments of camera {device} must be a table, got {values!r}")
    for name, value in values.items():
        if name not in ADJUSTMENTS:
            raise SettingsError(f"unknown camera adjustment {name!r}; there are {', '.join(ADJUSTMENTS)}")
        if not is_int(value):
            raise SettingsError(f"{name.replace('_', ' ')} must be a whole number, got {value!r}")


class _Table:
    def __init__(self, data: Any, name: str) -> None:
        if not isinstance(data, dict):
            raise SettingsError(f"{name} must be a table, got {data!r}")
        self.data = dict(data)
        self.name = name

    def pop(self, key: str, default: Any) -> Any:
        return self.data.pop(key, default)

    def reject_leftovers(self) -> None:
        if self.data:
            raise SettingsError(f"unknown setting in {self.name}: {', '.join(sorted(self.data))}")


def _parse_resolution(text: str) -> tuple[int, int]:
    width, sep, height = text.strip().lower().partition("x")
    if not (sep and width.isdigit() and height.isdigit()):
        raise SettingsError(f"resolution must look like \"1280x720\", got {text!r}")
    return int(width), int(height)


def load(path: Path) -> Settings:
    """Reads settings from ``path``; the defaults if it doesn't exist yet."""
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except FileNotFoundError:
        return Settings()
    except tomllib.TOMLDecodeError as e:
        raise SettingsError(f"{path}: {e}") from None
    _update_old_settings(data)
    try:
        return Settings.from_dict(data)
    except SettingsError as e:
        raise SettingsError(f"{path}: {e}") from None


_OLD_DEFAULT_URL = "http://localhost:12345/score/{boardid}"


def _update_old_settings(data: dict[str, Any]) -> None:
    """Settings from before Boards had a Board ID (ADR 0015) have a Board
    number, which isn't used any more, also not in the Scorekeeper URL. And
    the default Scorekeeper URL used to have the port that the web interface
    has now, so with that one the engine would send Throws to itself."""
    data.pop("board_number", None)
    scorekeeper = data.get("scorekeeper")
    if isinstance(scorekeeper, dict) and isinstance(scorekeeper.get("url"), str):
        url = scorekeeper["url"].replace("{boardnumber}", BOARD_ID_PLACEHOLDER)
        scorekeeper["url"] = DEFAULT_URL if url == _OLD_DEFAULT_URL else url


def save(path: Path, settings: Settings) -> None:
    """Writes ``settings`` to ``path`` atomically, so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "# leagueling darts autoscore settings. Normally changed through the web interface.\n\n"
    text += tomli_w.dumps(settings.to_dict())
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
