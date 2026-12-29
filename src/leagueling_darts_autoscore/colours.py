"""Finding the board in an image by its colours, to calibrate without a model (ADR 0014).

Every steel-tip board has the same pattern: red and green double and treble
rings, black and cream Segments, and a green outer bull. That's enough to fit
a Calibration to:

1. Something green and compact may be the outer bull. From there, going
   outwards in every direction, the second red or green stretch ends at the
   outside of the double ring. For the real bull, those ends lie on an ellipse.
2. An ellipse and the image of its circle's centre fix the view of the board,
   except how far it's turned. The black and cream Segments give that, except
   which of the ten black ones is 20.
3. From there, the Calibration, lens distortion included, is fitted to the
   edges between the colours: hundreds of spots along the wires and rings.
4. Every Bed's colour is checked, so that something that isn't a board, or a
   fit that went wrong, isn't mistaken for a Calibration.

The bull isn't used in step 3, so where a Calibration puts it says how good it is.

Which black Segment is 20 can't be seen from the colours: a board looks the
same when it's turned by two Segments. So ``find_board`` gives a ``BoardView``,
which becomes a Calibration once it's told roughly where the 20 is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from leagueling_darts_autoscore.calibration import Calibration, CalibrationError, Lens, Pixel
from leagueling_darts_autoscore.geometry import SEGMENTS, STANDARD, WEDGE_ANGLE, Position

NOT_FOUND = "the board's red and green rings weren't found"

REFERENCE_WIDTH = 1280
"""Distances in pixels below are for images this wide, and scale along with the width."""

_CHROMA = 35
"""How colourful red and green are at least. Dark areas can have any hue, but aren't colourful."""
_RAYS = 360
_ELLIPSE_TOLERANCE = 0.012
"""How far a ring's edge may be from the ellipse, as a fraction of its size."""
_MIN_RING = 1 / 3
"""How much of the double ring has to be found."""

_SEARCH = (9.0, 9.0, 7.0, 5.0, 4.0, 4.0, 4.0, 4.0)
"""How far to look for each edge, in pixels, in each round of fitting."""
_MIN_CONTRAST = 25.0
_AGREES = 1.5
"""How far, in pixels, an edge may be from where the Calibration puts it to count as agreeing."""
_MIN_EDGES = 0.4
"""How many of the edges must agree. Many are never found: thin rings on the far side, or behind darts."""
_MIN_COLOURS = 0.7
"""How many of the spots checked must have the right colour, in the rings, the Segments and the bull each."""
_MAX_LENS = 0.4

_TURN = 2 * WEDGE_ANGLE
"""Turning the board by this many degrees gives the same colours."""
_MAX_OFF = 12.0
"""How many degrees from the middle of a black Segment the 20 may be said to
be. Half a Segment is 9; from 18 on, it would be another black Segment."""


@dataclass(frozen=True, slots=True)
class BoardView:
    """How a camera sees the board, up to which of the ten black Segments is 20."""

    calibration: Calibration
    """A Calibration that has one of the black Segments for 20, though maybe not the right one."""
    residual: float
    """Root mean square distance, in pixels, of the edges that agree from where the Calibration puts them."""

    def with_twenty_at(self, pixel: Pixel) -> Calibration:
        """The Calibration with 20 where ``pixel`` is: anywhere on that Segment
        or on its number. Raises CalibrationError if that's not a black Segment."""
        position = self.calibration.to_board(*pixel)
        if position is None or not STANDARD.outer_bull < math.hypot(*position) < 1.1 * STANDARD.edge:
            raise CalibrationError("that isn't on a Segment or its number: click the 20")
        return self._turned_to(position, "that isn't the 20, which is a black Segment: click the middle of the 20")

    def with_twenty_towards(self, direction: float) -> Calibration:
        """The Calibration with 20 in this ``direction`` (see ``direction_of_twenty``).
        Raises CalibrationError if no black Segment is there."""
        problem = "the camera has turned too far to be sure where the 20 is: click the 20"
        x, y = _middle(self.calibration)
        # Any distance will do, as straight lines stay straight, as long as it's still on the board.
        reach = 0.5 * math.dist((x, y), self.calibration.to_image((0, STANDARD.treble)) or (x, y))
        position = self.calibration.to_board(x + reach * math.cos(direction), y + reach * math.sin(direction))
        if position is None:
            raise CalibrationError(problem)
        return self._turned_to(position, problem)

    def _turned_to(self, position: Position, problem: str) -> Calibration:
        angle = math.degrees(math.atan2(position.x, position.y))
        turn = _TURN * round(angle / _TURN)
        if abs(angle - turn) > _MAX_OFF:
            raise CalibrationError(problem)
        return Calibration(self.calibration.matrix @ _rotation(math.radians(turn)), self.calibration.lens)


def direction_of_twenty(calibration: Calibration) -> float:
    """The direction of the 20 from the bull in the image, in radians, clockwise
    from the right. Unlike a place in the image, it stays about the same when
    a camera is pushed aside, or gives images of another size."""
    x, y = _middle(calibration)
    twenty = calibration.to_image((0, STANDARD.treble))
    if twenty is None:
        raise CalibrationError("these Calibration points don't fit a view of the board")
    return math.atan2(twenty[1] - y, twenty[0] - x)


def find_board(image: np.ndarray) -> BoardView:
    """Finds the board in a BGR image by its colours. Raises CalibrationError,
    with a message meant for a person, if it isn't there or can't be seen well enough."""
    red, green = _red_and_green(image)
    view = _rough_view(image, red, green)
    calibration, residual, agreeing = _refine(image, view)
    if agreeing < _MIN_EDGES or not _colours_match(calibration, image, red, green):
        raise CalibrationError("the board can't be seen well enough to calibrate by its colours")
    return BoardView(calibration, residual)


def _middle(calibration: Calibration) -> Pixel:
    middle = calibration.to_image((0, 0))
    if middle is None:
        raise CalibrationError("these Calibration points don't fit a view of the board")
    return middle


def _rotation(angle: float) -> np.ndarray:
    """Turns the board plane clockwise by ``angle``, in radians."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def _around(radius: float, degrees: np.ndarray) -> np.ndarray:
    """Spots on the board plane, ``radius`` mm from its centre, clockwise from the top."""
    angles = np.radians(degrees)
    return np.column_stack([radius * np.sin(angles), radius * np.cos(angles)])


def _sample(image: np.ndarray, pixels: np.ndarray, interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    """The image at pixel positions, in an array of any shape (..., 2). 0 outside the image."""
    # Positions are measured from the corner of the image; OpenCV's are from the centre of the first pixel.
    at = np.nan_to_num(pixels - 0.5, nan=-1e4).astype(np.float32)
    flat = at.reshape(len(at), -1, 2)
    return cv2.remap(image, flat[..., 0], flat[..., 1], interpolation).reshape(*pixels.shape[:-1], *image.shape[2:])


# 1. The rings


def _red_and_green(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which pixels are red, and which are green."""
    hue, saturation, value = cv2.split(cv2.cvtColor(cv2.GaussianBlur(image, (3, 3), 0), cv2.COLOR_BGR2HSV))
    colourful = (saturation > 90) & (cv2.multiply(saturation, value, scale=1 / 255) > _CHROMA)
    return colourful & ((hue <= 12) | (hue >= 168)), colourful & (hue >= 40) & (hue <= 95)


def _rough_view(image: np.ndarray, red: np.ndarray, green: np.ndarray) -> np.ndarray:
    """The homography from the board plane to the image, within a few pixels,
    with a black Segment at the top. Lens distortion isn't considered yet."""
    height, width = green.shape
    size = max(3, round(9 * width / REFERENCE_WIDTH)) | 1
    closed = cv2.morphologyEx(green.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    count, _, stats, centres = cv2.connectedComponentsWithStats(closed)
    coloured = (red | green).astype(np.uint8)
    rng = np.random.default_rng(0)  # the same image always gives the same Calibration
    best: tuple[int, np.ndarray, Pixel] | None = None
    for (_, _, w, h, area), centre in zip(stats[1:count], centres[1:count], strict=True):
        if not 2e-4 < area / (width * height) < 1e-2 or not 0.25 < w / h < 4:
            continue
        middle = (float(centre[0]) + 0.5, float(centre[1]) + 0.5)
        edge = _double_ring(coloured, middle, 0.6 * max(w, h))
        ellipse, on_it = _fit_ellipse(edge, rng)
        if ellipse is not None and (best is None or on_it > best[0]):
            best = on_it, ellipse, middle
    if best is None:
        raise CalibrationError(NOT_FOUND)
    _, ellipse, middle = best

    # ``ellipse`` maps the double ring onto the unit circle. Of all the ways to see a
    # circle as that circle, take the one that has its centre where the bull is.
    x, y, _ = ellipse @ (*middle, 1.0)
    distance, angle = math.hypot(x, y), math.atan2(y, x)
    if distance > 0.9:
        raise CalibrationError(NOT_FOUND)
    c, s = math.cos(angle), math.sin(angle)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    shift = np.array([[1, 0, distance], [0, math.sqrt(1 - distance ** 2), 0], [distance, 0, 1]])
    view = np.linalg.inv(ellipse) @ turn @ shift @ np.diag([1 / STANDARD.double, -1 / STANDARD.double, 1])
    return view @ _rotation(_black_segment(Calibration(view), image))


def _double_ring(coloured: np.ndarray, middle: Pixel, start: float) -> np.ndarray:
    """Where the second coloured stretch ends, in every direction from ``middle``, starting ``start`` pixels away."""
    angles = np.arange(_RAYS) * 2 * np.pi / _RAYS
    distances = np.arange(start, max(coloured.shape))
    outwards = np.column_stack([np.cos(angles), np.sin(angles)])
    rays = _sample(coloured, middle + distances[None, :, None] * outwards[:, None], cv2.INTER_NEAREST) > 0
    rays[:, 1:-1] &= rays[:, :-2] | rays[:, 2:]  # a single pixel is noise
    rays[:, 0] = rays[:, -1] = False
    ends = rays[:, :-1] & ~rays[:, 1:]
    second = np.cumsum(ends, axis=1) == 2
    found = second.any(axis=1)
    return middle + (distances[second.argmax(axis=1)] + 0.5)[found, None] * outwards[found]


def _fit_ellipse(points: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray | None, int]:
    """The ellipse that most of ``points`` lie on, as the matrix that maps it
    onto the unit circle, and how many do. None if there's no such ellipse."""
    needed = round(_MIN_RING * _RAYS)
    if len(points) < needed:
        return None, 0
    points = points.astype(np.float32)

    def on(sample: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        (cx, cy), (a, b), degrees = cv2.fitEllipseDirect(sample)
        if not all(map(math.isfinite, (cx, cy, a, b, degrees))) or min(a, b) < 0.2 * max(a, b, 1.0):
            return None
        c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        matrix = np.diag([2 / a, 2 / b, 1]) @ np.array([[c, s, -c * cx - s * cy], [-s, c, s * cx - c * cy], [0, 0, 1]])
        mapped = points @ matrix[:2, :2].T + matrix[:2, 2]
        return matrix, np.abs(np.hypot(mapped[:, 0], mapped[:, 1]) - 1) < _ELLIPSE_TOLERANCE

    best = None
    for _ in range(100):
        fitted = on(points[rng.choice(len(points), 6, replace=False)])
        if fitted is not None and (best is None or fitted[1].sum() > best.sum()):
            best = fitted[1]
    if best is None or best.sum() < needed:
        return None, 0
    fitted = on(points[best])
    if fitted is None or fitted[1].sum() < needed:
        return None, 0
    return fitted[0], int(fitted[1].sum())


# 2. The Segments


def _black_segment(view: Calibration, image: np.ndarray) -> float:
    """How far clockwise from the top of ``view`` the middle of a black Segment is, in radians."""
    brightness = image.max(axis=2)
    degrees = np.arange(0, 360, 0.5)
    light = np.zeros(len(degrees))
    for radius in (50, 65, 80, 90, 115, 130, 145, 155):
        values = _sample(brightness, _to_image(view, _around(radius, degrees)[None]))[0].astype(float)
        light += values > (np.percentile(values, 20) + np.percentile(values, 80)) / 2
    # Black and cream alternate ten times around the board: find where that wave is lowest.
    wave = np.sum((light - light.mean()) * np.exp(-10j * np.radians(degrees)))
    return (math.pi - float(np.angle(wave))) / 10


def _to_image(calibration: Calibration, positions: np.ndarray) -> np.ndarray:
    """``Calibration.to_image`` for an array of shape (..., 2). NaN behind the camera."""
    projected = positions @ calibration.matrix[:, :2].T + calibration.matrix[:, 2]
    w = projected[..., 2:]
    pixels = projected[..., :2] / np.where(w > 1e-12, w, np.nan)
    return pixels if calibration.lens is None else calibration.lens.bend(pixels)


# 3. The edges


def _edges() -> tuple[np.ndarray, np.ndarray]:
    """Spots on the board plane where two colours meet, and the direction across the edge there."""
    spots, across = [], []
    for index in range(len(SEGMENTS)):
        outwards = _around(1, np.array([(index + 0.5) * WEDGE_ANGLE]))[0]
        # Along the wires between the Segments, where they're far enough apart.
        for radius in (*range(30, 96, 5), *range(111, 160, 4)):
            spots.append(radius * outwards)
            across.append((outwards[1], -outwards[0]))
        # Along both rings, away from those wires.
        middle = index * WEDGE_ANGLE
        for around in _around(1, np.linspace(middle - 6, middle + 6, 5)):
            for radius in (STANDARD.inner_single, STANDARD.treble, STANDARD.outer_single, STANDARD.double):
                spots.append(radius * around)
                across.append(around)
    return np.array(spots), np.array(across)


_SPOTS, _ACROSS = _edges()


def _refine(image: np.ndarray, view: np.ndarray) -> tuple[Calibration, float, float]:
    """Fits a Calibration to the edges between the colours, starting from a
    rough ``view``. Also gives how far off the edges that agree with it are, in
    pixels (root mean square), and what fraction of all edges those are."""
    height, width = image.shape[:2]
    scale = width / REFERENCE_WIDTH
    smooth = cv2.GaussianBlur(image, (0, 0), max(scale, 0.5)).astype(np.float32)
    # The homography's first eight entries (the last is 1), and the lens distortion.
    values = np.append((view / view[2, 2]).ravel()[:8], 0.0)
    units = np.append(np.maximum(np.abs(values[:8]), 1e-6), 0.1)

    def calibration(v: np.ndarray) -> Calibration:
        return Calibration(np.append(v[:8], 1.0).reshape(3, 3), Lens.for_image(float(v[8]), (width, height)))

    off, weights = np.zeros(len(_SPOTS)), np.zeros(len(_SPOTS))
    for reach in _SEARCH:
        current = calibration(values)
        at = _to_image(current, _SPOTS)
        normal = _to_image(current, _SPOTS + 0.5 * _ACROSS) - at
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        found, usable = _nearest_edges(smooth, at, normal, reach * scale, scale)
        if usable.sum() < 0.5 * _MIN_EDGES * len(_SPOTS):
            raise CalibrationError("the board can't be seen well enough to calibrate by its colours")

        slopes = np.empty((len(_SPOTS), len(values)))
        for i, unit in enumerate(units):
            nudged = values.copy()
            nudged[i] += 1e-4 * unit
            slopes[:, i] = np.sum((_to_image(calibration(nudged), _SPOTS) - at) * normal, axis=1) / 1e-4
        if not np.all(np.isfinite(slopes[usable])):
            raise CalibrationError(NOT_FOUND)
        slopes, found = np.where(usable[:, None], slopes, 0), np.where(usable, found, 0)
        # Least squares, with less and less weight for edges that don't agree
        # with the rest: a dart's, say. No distortion is assumed unless the edges say so.
        prior = np.zeros(len(values))
        prior[-1] = 4 * scale ** 2
        weights = usable.astype(float)
        for _ in range(8):
            normal_matrix = (slopes * weights[:, None]).T @ slopes + np.diag(prior + 1e-9)
            step = np.linalg.solve(normal_matrix, slopes.T @ (weights * found) - prior * values / units)
            off = found - slopes @ step
            spread = max(0.3 * scale, 1.48 * float(np.median(np.abs(off[usable]))))
            weights = usable / (1 + (off / spread) ** 2) ** 2
        values = values + step * units
        if not np.all(np.isfinite(values)) or abs(values[8]) > _MAX_LENS:
            raise CalibrationError("the board can't be seen well enough to calibrate by its colours")
    agree = usable & (np.abs(off) < _AGREES * scale)
    residual = math.sqrt(float(np.mean(off[agree] ** 2))) if agree.any() else math.inf
    return calibration(values), residual, float(agree.mean())


def _nearest_edges(image: np.ndarray, at: np.ndarray, normal: np.ndarray, reach: float,
                   scale: float) -> tuple[np.ndarray, np.ndarray]:
    """How far each edge is from ``at`` along ``normal``, in pixels, and which of them were found clearly."""
    height, width = image.shape[:2]
    step = 0.5 * scale
    offsets = np.arange(-math.ceil(reach / step) - 2, math.ceil(reach / step) + 3) * step
    along = at[:, None] + offsets[None, :, None] * normal[:, None]
    inside = np.all((along >= 1) & (along <= (width - 1, height - 1)), axis=(1, 2))
    colours = _sample(image, along)
    change = np.linalg.norm(colours[:, 4:] - colours[:, :-4], axis=2)
    offsets = offsets[2:-2]
    strongest = change.max(axis=1)
    # A wire on the edge gives a change on both of its sides: take the middle.
    weight = np.where(change >= 0.5 * strongest[:, None], change + 1e-6, 0)
    total = weight.sum(axis=1)
    found = weight @ offsets / total
    spread = np.sqrt(np.sum(weight * (offsets - found[:, None]) ** 2, axis=1) / total)
    return found, inside & (strongest > _MIN_CONTRAST) & (spread < 2 * scale)


# 4. The check


def _colours_match(calibration: Calibration, image: np.ndarray, red: np.ndarray, green: np.ndarray) -> bool:
    """Whether the Beds have the colours they should have, with a black Segment at the top."""
    middles = np.arange(len(SEGMENTS)) * WEDGE_ANGLE
    within = np.array([-5.0, -2.5, 0.0, 2.5, 5.0])
    black = np.arange(len(SEGMENTS)) % 2 == 0

    def look(what: np.ndarray, radius: float) -> np.ndarray:
        spots = _around(radius, (middles[:, None] + within).ravel()).reshape(len(middles), len(within), 2)
        return _sample(what, _to_image(calibration, spots), cv2.INTER_NEAREST)

    reds, greens = red.astype(np.uint8), green.astype(np.uint8)
    rings = []
    for inner, outer in ((STANDARD.inner_single, STANDARD.treble), (STANDARD.outer_single, STANDARD.double)):
        radius = (inner + outer) / 2
        rings.append(np.where(black[:, None], look(reds, radius), look(greens, radius)))
    bull = look(greens, (STANDARD.bull + STANDARD.outer_bull) / 2)
    segments = []
    brightness = image.max(axis=2)
    for radius in (70, 85, 125, 145):
        light = look(brightness, radius).astype(float)
        threshold = (light[black].mean() + light[~black].mean()) / 2
        segments.append((light > threshold) != black[:, None])
    return all(np.mean(part) >= _MIN_COLOURS for part in (rings, bull, segments))
