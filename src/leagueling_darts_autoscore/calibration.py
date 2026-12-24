"""Calibration: the mapping from one camera's image onto the face of the Board (ADR 0007).

A Calibration is a homography between the board plane, in mm from the centre
of the bull (see ``leagueling_darts_autoscore.geometry``), and a camera's image, in pixels. A
dart's point enters the board plane in a small circle, whose middle is its tip,
so the homography maps a tip found in the image to its position on the board
exactly, apart from lens distortion.

It's derived from the Calibration points: the twenty spots where the wires
between Segments meet the outer edge of the double ring. They lie on one
circle, so no three are in a line and any four of them fix the homography;
every one beyond that averages out errors in finding them.

A lens bends the image a little, which a homography can't describe. Given the
size of the image and enough Calibration points, that's fitted and corrected
too (see ``Lens``).

Pixel positions are measured from the top-left corner of the image, so the
centre of the top-left pixel is at (0.5, 0.5).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from leagueling_darts_autoscore.geometry import SEGMENTS, STANDARD, WEDGE_ANGLE, Position

Pixel = tuple[float, float]


def _calibration_point(index: int) -> Position:
    angle = math.radians((index + 0.5) * WEDGE_ANGLE)
    return Position(STANDARD.double * math.sin(angle), STANDARD.double * math.cos(angle))


CALIBRATION_POINTS: tuple[Position, ...] = tuple(_calibration_point(i) for i in range(len(SEGMENTS)))
"""Where each Calibration point is on the board plane. Point ``i`` is on the
wire clockwise of ``SEGMENTS[i]``, so point 0 is between 20 and 1."""

MIN_POINTS = 4
LENS_POINTS = 8
"""Lens distortion is only fitted to at least this many Calibration points.
With fewer, small errors in placing them pass for distortion."""
_LENS_LIMIT = 0.4
"""The strongest distortion considered; webcams stay well within it."""
_LENS_PRIOR = 0.2
"""How strong distortion usually is at most. The fit is pulled towards none, as
much as a point that is 1 pixel off for every this much distortion, and more
if the points turn out to be less precise than that."""


def point_name(index: int) -> str:
    """``20/1`` for the Calibration point between Segments 20 and 1."""
    return f"{SEGMENTS[index]}/{SEGMENTS[(index + 1) % len(SEGMENTS)]}"


class CalibrationError(ValueError):
    """Calibration points that don't give a usable Calibration; the message is meant for a person."""


@dataclass(frozen=True, slots=True)
class Lens:
    """How a lens bends the image: radially, around the middle of the image.

    A pixel at distance r from ``centre``, in units of ``scale``, would be at
    r / (1 + k r^2) through a perfect lens. ``k`` is negative for the usual
    barrel distortion, which squeezes the edges of the image inwards.
    """

    k: float
    centre: Pixel
    scale: float
    """Half the width of the image, in pixels."""

    @classmethod
    def for_image(cls, k: float, size: tuple[int, int]) -> Lens:
        width, height = size
        return cls(k, (width / 2, height / 2), width / 2)

    def straighten(self, points: np.ndarray) -> np.ndarray:
        """Where pixels, as rows of (x, y), would be through a perfect lens; NaN if there's no such place."""
        offset = np.asarray(points, np.float64) - self.centre
        divisor = 1 + self.k * np.sum((offset / self.scale) ** 2, axis=-1, keepdims=True)
        return self.centre + offset / np.where(divisor > 0, divisor, np.nan)

    def bend(self, points: np.ndarray) -> np.ndarray:
        """The opposite of ``straighten``."""
        offset = np.asarray(points, np.float64) - self.centre
        root = 1 - 4 * self.k * np.sum((offset / self.scale) ** 2, axis=-1, keepdims=True)
        return self.centre + offset * 2 / (1 + np.sqrt(np.where(root >= 0, root, np.nan)))

    def to_json(self) -> dict[str, Any]:
        return {"k": self.k, "centre": list(self.centre), "scale": self.scale}


@dataclass(frozen=True, slots=True, eq=False)
class Calibration:
    matrix: np.ndarray
    """3x3 homography from the board plane (mm) to the image (pixels), as a perfect lens would show it."""
    lens: Lens | None = None
    """Lens distortion to correct for, if it's known."""
    inverse: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        matrix = np.asarray(self.matrix, np.float64)
        # A homography is only defined up to scale; pick the sign that puts
        # the board in front of the camera, so points behind it can be told apart.
        if matrix[2, 2] < 0:
            matrix = -matrix
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "inverse", np.linalg.inv(matrix))

    @classmethod
    def from_points(cls, points: Sequence[Pixel | None], size: tuple[int, int] | None = None) -> Calibration:
        """Fits a Calibration to where the Calibration points are in the image;
        None for a point that can't be seen. Needs at least four of them.
        Given the ``size`` of the image, width and height, and at least
        ``LENS_POINTS`` points, lens distortion is fitted as well."""
        if len(points) != len(CALIBRATION_POINTS):
            raise CalibrationError(f"expected {len(CALIBRATION_POINTS)} Calibration points, got {len(points)}")
        pairs = [(CALIBRATION_POINTS[i], p) for i, p in enumerate(points) if p is not None]
        if len(pairs) < MIN_POINTS:
            raise CalibrationError(f"at least {MIN_POINTS} Calibration points are needed, got {len(pairs)}")
        board = np.array([b for b, _ in pairs], np.float64)
        image = np.array([p for _, p in pairs], np.float64)
        lens = _fit_lens(board, image, size) if size is not None and len(pairs) >= LENS_POINTS else None
        matrix, _ = cv2.findHomography(board, image if lens is None else lens.straighten(image), 0)
        if matrix is None or not np.all(np.isfinite(matrix)) or abs(np.linalg.det(matrix)) < 1e-12:
            raise CalibrationError("these Calibration points don't fit a view of the board")
        # The board plane has y up and the image y down, so points that go
        # clockwise on the board go round the other way in numbers. If they
        # don't, the points were placed mirrored, which no camera can see.
        if len(pairs) >= 3 and (_signed_area(board) > 0) == (_signed_area(image) > 0):
            raise CalibrationError("the Calibration points are mirrored: check that they go clockwise")
        return cls(matrix, lens)

    def to_image(self, position: Position | tuple[float, float]) -> Pixel | None:
        """Where a point on the board plane appears in the image; None if it's behind the camera."""
        pixel = _apply(self.matrix, position)
        if pixel is None or self.lens is None:
            return pixel
        return _finite(self.lens.bend(np.array(pixel)))

    def to_board(self, x: float, y: float) -> Position | None:
        """Where on the board plane a pixel lies; None if it's beyond the horizon."""
        pixel = (x, y) if self.lens is None else _finite(self.lens.straighten(np.array([x, y])))
        result = None if pixel is None else _apply(self.inverse, pixel)
        return None if result is None else Position(*result)

    def residuals(self, points: Sequence[Pixel | None]) -> list[float | None]:
        """How far, in pixels, each given Calibration point is from where this
        Calibration puts it. A point far from the others' consensus was
        probably placed wrongly."""
        out: list[float | None] = []
        for board, pixel in zip(CALIBRATION_POINTS, points, strict=True):
            expected = self.to_image(board)
            out.append(None if pixel is None or expected is None else math.dist(expected, pixel))
        return out

    def to_json(self) -> list[list[float]]:
        return [[float(v) for v in row] for row in self.matrix]


@dataclass(frozen=True, slots=True)
class Fit:
    """A Calibration fitted to Calibration points that may include wrong ones."""

    calibration: Calibration
    used: tuple[bool, ...]
    """Per Calibration point: whether it was found and agrees with the others."""
    residual: float
    """Root mean square distance, in pixels, of the points used from where the Calibration puts them."""

    @property
    def count(self) -> int:
        return sum(self.used)


def fit(points: Sequence[Pixel | None], tolerance: float, min_points: int,
        size: tuple[int, int] | None = None) -> Fit:
    """Fits a Calibration to Calibration points found automatically, some of
    which may be wrong: misplaced, or mistaken for a neighbour. Points more
    than ``tolerance`` pixels from where the others put them are left out,
    and at least ``min_points`` must agree. Given the ``size`` of the image,
    width and height, lens distortion is corrected for."""
    if len(points) != len(CALIBRATION_POINTS):
        raise CalibrationError(f"expected {len(CALIBRATION_POINTS)} Calibration points, got {len(points)}")
    needed = max(min_points, MIN_POINTS)
    found = [i for i, p in enumerate(points) if p is not None]
    if len(found) < needed:
        raise CalibrationError(f"only {len(found)} Calibration points found, {needed} needed")
    board = np.array([CALIBRATION_POINTS[i] for i in found], np.float64)
    image = np.array([points[i] for i in found], np.float64)
    matrix, mask = cv2.findHomography(board, image, cv2.RANSAC, tolerance, maxIters=2000, confidence=0.999)
    if matrix is None or mask is None:
        raise CalibrationError("the Calibration points found don't fit a view of the board")
    agreeing = [i for i, keep in zip(found, mask.ravel(), strict=True) if keep]
    if len(agreeing) < needed:
        raise CalibrationError(
            f"only {len(agreeing)} of the {len(found)} Calibration points found agree, {needed} needed")
    calibration = Calibration.from_points([points[i] if i in agreeing else None for i in range(len(points))], size)
    errors = [calibration.residuals(points)[i] for i in agreeing]
    if any(e is None or e > tolerance for e in errors):
        raise CalibrationError("the Calibration points found don't fit a view of the board")
    residual = math.sqrt(sum(e * e for e in errors) / len(errors))  # type: ignore[operator]
    return Fit(calibration, tuple(i in agreeing for i in range(len(points))), residual)


def _fit_lens(board: np.ndarray, image: np.ndarray, size: tuple[int, int]) -> Lens | None:
    """The lens distortion with which a homography fits the Calibration points
    best. None if they aren't all in an image of this size."""
    if np.any(image < 0) or np.any(image > np.array(size)):
        return None

    def squared_error(k: float) -> float:
        lens = Lens.for_image(k, size)
        matrix, _ = cv2.findHomography(board, lens.straighten(image), 0)
        if matrix is None:
            return math.inf
        projected = np.column_stack([board, np.ones(len(board))]) @ matrix.T
        errors = lens.bend(projected[:, :2] / projected[:, 2:]) - image
        total = float(np.sum(errors ** 2))
        return total if math.isfinite(total) else math.inf

    def best(variance: float) -> float:
        """The best distortion, if points are off by this much, in square pixels."""
        def cost(k: float) -> float:
            return squared_error(k) + variance * (k / _LENS_PRIOR) ** 2

        # Find the best of a coarse grid, then narrow down around it.
        grid = np.linspace(-_LENS_LIMIT, _LENS_LIMIT, 17)
        nearest = min(range(len(grid)), key=lambda i: cost(grid[i]))
        low, high = float(grid[max(nearest - 1, 0)]), float(grid[min(nearest + 1, len(grid) - 1)])
        for _ in range(20):
            a, b = low + (high - low) / 3, high - (high - low) / 3
            if cost(a) < cost(b):
                high = b
            else:
                low = a
        return (low + high) / 2

    k = best(1.0)
    # Points found by the model can be less precise than those a person placed.
    # The homography and the distortion take up nine of the coordinates.
    variance = squared_error(k) / (2 * len(board) - 9)
    if math.isfinite(variance) and variance > 1:
        k = best(variance)
    return Lens.for_image(k, size)


def _finite(point: np.ndarray) -> Pixel | None:
    x, y = float(point[0]), float(point[1])
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


def _apply(matrix: np.ndarray, point: tuple[float, float]) -> tuple[float, float] | None:
    x, y = point
    u, v, w = matrix @ np.array([x, y, 1.0])
    if w <= 1e-12 or not (math.isfinite(u / w) and math.isfinite(v / w)):
        return None
    return float(u / w), float(v / w)


def _signed_area(points: np.ndarray) -> float:
    """Twice the signed area of the polygon through ``points`` in order:
    positive if they go anticlockwise when y points up."""
    x, y = points[:, 0], points[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))
