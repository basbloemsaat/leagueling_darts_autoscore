"""The keypoint model: finds dart tips and Calibration points in one camera's
image (ADR 0007). Everything else, from Calibration to Score, is geometry.

The model is a YOLO pose model exported to ONNX and run with ONNX Runtime.
It knows 21 classes of object (ADR 0011): a dart's tip, and each of the 20
Calibration points as a class of its own, so it says which Calibration point
it found. Every object is a small square centred on its point, with that
point as its one keypoint. ``KeypointModel`` is the "image in, keypoints out"
interface the rest of leagueling darts autoscore uses, so the model behind it can be swapped.

Pixel positions are measured from the top-left corner of the image, so the
centre of the top-left pixel is at (0.5, 0.5).
"""

from __future__ import annotations

import ast
import logging
import threading
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from leagueling_darts_autoscore.calibration import CALIBRATION_POINTS, Pixel, point_name

log = logging.getLogger(__name__)

CLASSES: tuple[str, ...] = ("tip", *(point_name(i) for i in range(len(CALIBRATION_POINTS))))
"""The model's classes, in order: class 0 is a dart's tip, class 1 + i is Calibration point i."""
TIP = 0
BOX_SIZE = 0.03
"""Side of the square around each point, as a fraction of the image's width."""
MODEL_FILE = "keypoints.onnx"

MIN_CONFIDENCE = 0.1
"""Objects the model is less sure of than this aren't reported at all."""
TIP_SEPARATION = 0.4
"""Two tips closer than this many box sizes are taken to be the same one: about
15 pixels at 1280 wide. Darts can be closer than that, but much below 0.3 the
model's several guesses at one tip start to count as separate darts."""
_PAD = 114  # the grey Ultralytics pads letterboxed images with


class ModelError(Exception):
    """The keypoint model can't be loaded or used; the message is meant for a person."""


@dataclass(frozen=True, slots=True)
class Keypoint:
    x: float
    y: float
    confidence: float
    """From 0 to 1: how sure the model is."""

    @property
    def pixel(self) -> Pixel:
        return self.x, self.y


@dataclass(frozen=True, slots=True)
class Keypoints:
    """What the model found in one image."""

    tips: tuple[Keypoint, ...]
    """Every dart tip, most confident first."""
    calibration_points: tuple[Keypoint | None, ...]
    """Per Calibration point, the most confident place the model found it; None if it didn't."""

    def calibration_pixels(self, min_confidence: float) -> list[Pixel | None]:
        """The Calibration points found with at least ``min_confidence``, None for the others."""
        return [None if p is None or p.confidence < min_confidence else p.pixel for p in self.calibration_points]


class KeypointModel(Protocol):
    name: str
    """What to call the model in the web interface and the log, such as its file name."""

    def find(self, image: np.ndarray) -> Keypoints:
        """Finds the tips and Calibration points in a BGR image. May be called from several threads."""
        ...


class OnnxKeypointModel:
    """A YOLO pose model exported to ONNX by ``leagueling_darts_autoscore train``."""

    def __init__(self, path: Path, threads: int = 2, session: Any = None) -> None:
        self.path = path
        self.name = path.name
        if session is None:
            session = _open_session(path, threads)
        self._session = session
        self._lock = threading.Lock()
        metadata = _metadata(session)
        names = metadata.get("names")
        if names is not None and tuple(names) != CLASSES:
            raise ModelError(f"{path.name} wasn't trained for leagueling darts autoscore's classes "
                             f"(it knows {', '.join(names[:4])}, …)")
        kpt_shape = metadata.get("kpt_shape") or [1, 3]
        if list(kpt_shape)[0] != 1 or list(kpt_shape)[1] not in (2, 3):
            raise ModelError(f"{path.name} gives {kpt_shape[0]} keypoints per object; "
                             "leagueling darts autoscore needs 1")
        self._keypoint_values = int(kpt_shape[1])
        model_input = session.get_inputs()[0]
        self._input_name = model_input.name
        # The width and height of the images the model looks at: fixed when it was exported.
        shape = list(model_input.shape)
        if len(shape) == 4 and all(isinstance(v, int) for v in shape[2:]):
            self.input_size = (int(shape[3]), int(shape[2]))
        else:
            height, width = metadata.get("imgsz") or (640, 640)
            self.input_size = (int(width), int(height))

    def find(self, image: np.ndarray) -> Keypoints:
        blob, scale, offset = letterbox(image, self.input_size)
        with self._lock:  # one inference at a time; each already uses several threads
            output = self._session.run(None, {self._input_name: blob})[0]
        detections = decode(np.asarray(output), len(CLASSES), self._keypoint_values)
        detections[:, :2] = (detections[:, :2] - offset) / scale
        detections[:, 2] /= scale
        return collect(detections, image.shape[1])


def _open_session(path: Path, threads: int) -> Any:
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise ModelError(f"ONNX Runtime isn't installed: {e}") from None
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    try:
        return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    except Exception as e:  # noqa: BLE001 - ONNX Runtime has no common base class for its errors
        raise ModelError(f"{path.name} can't be loaded: {e}") from None


def _metadata(session: Any) -> dict[str, Any]:
    """What Ultralytics stores in the models it exports: class names, keypoint shape, input size."""
    try:
        raw = session.get_modelmeta().custom_metadata_map
    except Exception:  # noqa: BLE001 - a model without metadata is fine
        return {}
    parsed: dict[str, Any] = {}
    for key in ("names", "kpt_shape", "imgsz"):
        if key not in raw:
            continue
        try:
            value = ast.literal_eval(raw[key])
        except (ValueError, SyntaxError):
            continue
        if key == "names" and isinstance(value, dict):
            value = [value[i] for i in sorted(value)]
        parsed[key] = value
    return parsed


def letterbox(image: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float, np.ndarray]:
    """Scales a BGR image to fit ``size`` (width, height), keeping its aspect
    ratio and padding the rest, as the model was trained. Returns the model's
    input, and the scale and offset that map image pixels onto it."""
    width, height = size
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    new_w, new_h = round(w * scale), round(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    left, top = (width - new_w) // 2, (height - new_h) // 2
    canvas = np.full((height, width, 3), _PAD, np.uint8)
    canvas[top:top + new_h, left:left + new_w] = resized
    blob = canvas[:, :, ::-1].transpose(2, 0, 1)[np.newaxis].astype(np.float32) / 255
    # A pixel's centre at x in the image is at x * scale + left in the input,
    # measuring both from the outer corner, which is how the model was trained.
    return np.ascontiguousarray(blob), scale, np.array([left, top], np.float64)


def decode(output: np.ndarray, classes: int, keypoint_values: int) -> np.ndarray:
    """The objects in a YOLO pose model's output, as rows of (x, y, size,
    confidence, class): the keypoint and the box's size in the model's input
    pixels. Understands both the usual output, one column per candidate with
    box, class scores and keypoint, and the "end to end" output of models
    that remove duplicates themselves, one row per object."""
    if output.ndim != 3 or output.shape[0] != 1:
        raise ModelError(f"unexpected output from the model, shaped {output.shape}")
    rows = output[0]
    if rows.shape[1] == 6 + keypoint_values:  # end to end: x1, y1, x2, y2, confidence, class, keypoint
        size = np.maximum(rows[:, 2] - rows[:, 0], rows[:, 3] - rows[:, 1])
        confidence, cls = rows[:, 4], rows[:, 5]
        keypoint = rows[:, 6:8]
    elif rows.shape[0] == 4 + classes + keypoint_values:  # cx, cy, w, h, class scores, keypoint; per column
        rows = rows.T
        size = np.maximum(rows[:, 2], rows[:, 3])
        scores = rows[:, 4:4 + classes]
        cls = scores.argmax(axis=1)
        confidence = scores[np.arange(len(scores)), cls]
        keypoint = rows[:, 4 + classes:4 + classes + 2]
    else:
        raise ModelError(f"the model's output, shaped {output.shape}, isn't for {classes} classes with one keypoint")
    keep = confidence >= MIN_CONFIDENCE
    return np.column_stack([keypoint, size, confidence, cls])[keep].astype(np.float64)


def collect(detections: np.ndarray, image_width: int) -> Keypoints:
    """Turns decoded objects, in image pixels, into Keypoints: every distinct
    tip, and the most confident place for each Calibration point."""
    order = np.argsort(-detections[:, 3], kind="stable")
    tips: list[Keypoint] = []
    points: list[Keypoint | None] = [None] * len(CALIBRATION_POINTS)
    separation = TIP_SEPARATION * BOX_SIZE * image_width
    for x, y, _size, confidence, cls in detections[order]:
        keypoint = Keypoint(float(x), float(y), float(confidence))
        index = int(cls)
        if index == TIP:
            if all(np.hypot(x - t.x, y - t.y) >= separation for t in tips):
                tips.append(keypoint)
        elif 1 <= index <= len(points) and points[index - 1] is None:
            points[index - 1] = keypoint
    return Keypoints(tuple(tips), tuple(points))


def find_model(data_dir: Path | None = None, explicit: Path | None = None) -> Path | None:
    """The keypoint model to use: ``explicit`` if given, else ``keypoints.onnx``
    in the data directory, else the one that comes with leagueling darts autoscore, if any."""
    if explicit is not None:
        return explicit
    candidates: list[Path] = []
    if data_dir is not None:
        candidates.append(data_dir / MODEL_FILE)
    bundled = files("leagueling_darts_autoscore").joinpath("models", MODEL_FILE)
    if isinstance(bundled, Path):
        candidates.append(bundled)
    return next((c for c in candidates if c.is_file()), None)


def load_model(path: Path, threads: int = 2) -> OnnxKeypointModel:
    if not path.is_file():
        raise ModelError(f"there's no keypoint model at {path}")
    return OnnxKeypointModel(path, threads)
