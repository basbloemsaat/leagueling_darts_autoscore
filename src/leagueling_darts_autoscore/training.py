"""Training the keypoint model, and checking it against Labels (roadmap step 5).

``leagueling_darts_autoscore train`` trains a YOLO pose model with Ultralytics on a dataset
made by ``leagueling_darts_autoscore dataset``, and exports it to ONNX for the engine. That
needs the ``train`` dependency group, which brings PyTorch, so it's done on a
computer of your own, never on a Board's (``uv run --group train leagueling_darts_autoscore
train``). ``leagueling_darts_autoscore check-model`` measures a model against labeled
Recordings, in the terms that matter to leagueling darts autoscore: how many tips it finds,
how precisely, and how far off the automatic Calibration it gives is.

See ``docs/model.md``.
"""

from __future__ import annotations

import math
import shutil
import statistics
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from leagueling_darts_autoscore.calibration import Calibration, CalibrationError
from leagueling_darts_autoscore.calibrator import calibrate_image
from leagueling_darts_autoscore.dataset import annotations
from leagueling_darts_autoscore.geometry import STANDARD, Position
from leagueling_darts_autoscore.keypoints import BOX_SIZE, MODEL_FILE, KeypointModel
from leagueling_darts_autoscore.labels import RecordingLabels
from leagueling_darts_autoscore.recording import frame_path

BASE_MODEL = "yolo11n-pose.pt"
"""What training starts from: the smallest YOLO11 pose model, pretrained on people (ADR 0007)."""
TIP_CONFIDENCE = 0.5
"""A tip the model is at least this sure of counts as found."""


class TrainingError(Exception):
    """Training can't go ahead; the message is meant for a person."""


def train(dataset: Path, out: Path, epochs: int = 150, imgsz: int | None = None, base: str = BASE_MODEL,
          batch: int = 8, device: str | None = None) -> Path:
    """Trains on ``dataset`` and exports the best model to ``out/keypoints.onnx``, which it returns.
    The model sees images ``imgsz`` wide; by default, the dataset's images at full resolution (ADR 0012)."""
    try:
        from ultralytics import YOLO
    except ImportError:
        raise TrainingError("training needs Ultralytics: run it as "
                            "uv run --group train leagueling_darts_autoscore train ...") from None
    data = dataset / "data.yaml"
    if not data.is_file():
        raise TrainingError(f"{dataset} isn't a dataset made by leagueling_darts_autoscore dataset: "
                            "it has no data.yaml")
    size = input_size(dataset, imgsz)
    model = YOLO(base)
    model.train(
        data=str(data.resolve()),
        epochs=epochs,
        imgsz=size[0],
        batch=batch,
        device=device,
        project=str(out.resolve()),
        name="training",
        exist_ok=True,
        # A mirrored board doesn't exist: its numbers, and so its Calibration
        # points, would go round the wrong way.
        fliplr=0.0,
        degrees=10.0,  # cameras aren't all mounted quite level
        hsv_v=0.5,  # venues are lit differently
        patience=50,
    )
    weights = Path(model.trainer.save_dir) / "weights" / "best.pt"
    return export(weights, out / MODEL_FILE, size)


def input_size(dataset: Path, imgsz: int | None = None) -> tuple[int, int]:
    """Width and height of the exported model's input: ``imgsz`` wide, by
    default as wide as the dataset's images, and high enough for them, in
    multiples of 32. Smaller than a square, so the model does less work for the same detail."""
    for image in sorted((dataset / "images" / "train").glob("*.jpg"))[:1]:
        loaded = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if loaded is not None:
            height, width = loaded.shape[:2]
            imgsz = imgsz or 32 * math.ceil(width / 32)
            return imgsz, min(imgsz, 32 * math.ceil(imgsz * height / width / 32))
    raise TrainingError(f"{dataset} has no images to train on")


def export(weights: Path, target: Path, size: tuple[int, int]) -> Path:
    from ultralytics import YOLO

    exported = YOLO(str(weights)).export(format="onnx", imgsz=(size[1], size[0]), dynamic=False, simplify=True)
    shutil.copyfile(exported, target)
    return target


# Checking a model against Labels


@dataclass
class CheckResult:
    images: int = 0
    tips: int = 0
    """Tips labeled in the images."""
    tip_errors: list[float] = field(default_factory=list)
    """For each labeled tip the model found, how far off it was, in pixels."""
    extra_tips: int = 0
    """Tips the model found where none is labeled."""
    calibrations: int = 0
    """Images with a labeled Calibration."""
    calibration_errors: list[float] = field(default_factory=list)
    """For each automatic Calibration, the largest distance, in mm on the board, between where it and the
    labeled one put a spot inside the double ring."""
    failures: Counter[str] = field(default_factory=Counter)
    """Why automatic Calibrations failed."""
    seconds: list[float] = field(default_factory=list)
    """How long the model took per image."""

    def add(self, other: CheckResult) -> None:
        self.images += other.images
        self.tips += other.tips
        self.tip_errors += other.tip_errors
        self.extra_tips += other.extra_tips
        self.calibrations += other.calibrations
        self.calibration_errors += other.calibration_errors
        self.failures += other.failures
        self.seconds += other.seconds

    def lines(self) -> list[str]:
        out = [f"{self.images} images"]
        if self.seconds:
            out[0] += f", {statistics.median(self.seconds) * 1000:.0f} ms each on this computer"
        if self.tips:
            found = len(self.tip_errors)
            line = f"tips: found {found} of {self.tips} ({found / self.tips:.1%})"
            if found:
                line += f", off by {_median(self.tip_errors):.1f} px (median), {_p95(self.tip_errors):.1f} px (95%)"
            out.append(line + f"; {self.extra_tips} found that aren't there")
        if self.calibrations:
            done = len(self.calibration_errors)
            line = f"automatic Calibration: {done} of {self.calibrations} ({done / self.calibrations:.1%})"
            if done:
                line += (f", off by up to {_median(self.calibration_errors):.1f} mm (median), "
                         f"{_p95(self.calibration_errors):.1f} mm (95%)")
            out.append(line)
            out += [f"  failed {n}x: {reason}" for reason, n in self.failures.most_common(5)]
        return out


def check(model: KeypointModel, recording: RecordingLabels,
          include: Callable[[int], bool] = lambda frame: True) -> CheckResult:
    """Runs ``model`` on every usable labeled image of ``recording`` (as
    ``leagueling_darts_autoscore dataset`` would use it) whose frame ``include`` accepts."""
    result = CheckResult()
    for a in annotations(recording):
        if not include(a.frame):
            continue
        image = cv2.imread(str(frame_path(recording.directory, a.slot, a.frame)), cv2.IMREAD_COLOR)
        if image is None:
            continue
        result.images += 1
        began = time.perf_counter()
        found = model.find(image)
        result.seconds.append(time.perf_counter() - began)

        reach = BOX_SIZE * image.shape[1] / 2
        candidates = [t for t in found.tips if t.confidence >= TIP_CONFIDENCE]
        result.tips += len(a.tips)
        for tip in a.tips:
            nearest = min(candidates, key=lambda t: math.dist(t.pixel, tip), default=None)
            if nearest is not None and math.dist(nearest.pixel, tip) <= reach:
                result.tip_errors.append(math.dist(nearest.pixel, tip))
                candidates.remove(nearest)
        result.extra_tips += len(candidates)

        try:
            height, width = image.shape[:2]
            labeled = Calibration.from_points(a.calibration_points, (width, height))
        except CalibrationError:
            continue
        result.calibrations += 1
        try:
            _, fitted = calibrate_image(_Found(found), image)
        except CalibrationError as e:
            result.failures[str(e)] += 1
            continue
        result.calibration_errors.append(calibration_error(labeled, fitted.calibration))
    return result


class _Found:
    """A KeypointModel that gives what was already found, so the model runs once per image."""

    name = "found"

    def __init__(self, keypoints) -> None:
        self._keypoints = keypoints

    def find(self, image):
        return self._keypoints


def calibration_error(labeled: Calibration, fitted: Calibration) -> float:
    """The largest distance, in mm, between where two Calibrations of the same
    image put a spot on the board, over spots spread across the scoring area."""
    worst = 0.0
    for radius in (0.0, STANDARD.outer_bull, STANDARD.inner_single, STANDARD.treble, STANDARD.double):
        for step in range(20 if radius else 1):
            angle = math.radians(step * 18)
            position = Position(radius * math.sin(angle), radius * math.cos(angle))
            pixel = labeled.to_image(position)
            back = fitted.to_board(*pixel) if pixel else None
            worst = max(worst, math.inf if back is None else math.dist(position, back))
    return worst


def _median(values: Sequence[float]) -> float:
    return statistics.median(values)


def _p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]

