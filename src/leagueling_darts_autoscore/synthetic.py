"""A made-up camera for development without a rig.

Every ``synthetic`` camera shows the same simulated board from its own angle.
The board follows a fixed 15-second cycle: three Throws, one every two
seconds, then a hand takes the darts out. Where the darts land is random but
the same for every camera, so all three see each Throw at the same moment.
"""

from __future__ import annotations

import math
import random
import threading
import time

import cv2
import numpy as np

from leagueling_darts_autoscore.camera import ThreadedCamera
from leagueling_darts_autoscore.controls import Control
from leagueling_darts_autoscore.geometry import SEGMENTS, STANDARD, WEDGE_ANGLE, position_of
from leagueling_darts_autoscore.score import BULL, Bed, Score

FPS = 10
CYCLE = 15.0
EXPOSURE = 150
"""The exposure at which the board looks as drawn."""
THROW_TIMES = (3.0, 5.0, 7.0)
TAKEOUT = (10.5, 12.5)
"""When the hand is in front of the board; the darts are gone after the middle."""

_CANVAS = 500  # top-down board image, 1 px per mm, centre of the bull in the middle
_RED, _GREEN, _BLACK, _CREAM = (40, 40, 200), (60, 140, 40), (25, 25, 25), (190, 225, 235)


class SyntheticBoard:
    """What's on the board at any moment, as a function of time."""

    def __init__(self, seed: int = 0, start: float | None = None) -> None:
        self.seed = seed
        self.start = time.monotonic() if start is None else start
        self._top_down = _draw_board()

    def state(self, now: float) -> tuple[int, int, bool]:
        """(cycle number, darts in the board, whether the hand is in view)."""
        elapsed = now - self.start
        cycle, t = divmod(elapsed, CYCLE)
        darts = sum(t >= at for at in THROW_TIMES)
        if t >= (TAKEOUT[0] + TAKEOUT[1]) / 2:
            darts = 0
        return int(cycle), darts, TAKEOUT[0] <= t < TAKEOUT[1]

    def darts(self, cycle: int) -> list[tuple[float, float]]:
        """Where the darts of ``cycle`` land, in mm on the board plane."""
        rng = random.Random(self.seed * 100_003 + cycle)
        positions = []
        for _ in THROW_TIMES:
            bed = rng.choice([b for b in Bed if b != Bed.OUTSIDE])
            score = Score(BULL if bed.is_bull else rng.randint(1, 20), bed)
            x, y = position_of(score)
            positions.append((x + rng.uniform(-1.5, 1.5), y + rng.uniform(-1.5, 1.5)))
        return positions

    def top_down(self, cycle: int, darts: int, view: int) -> np.ndarray:
        image = self._top_down.copy()
        lean = math.radians(view * 120 + 30)  # darts point away from each camera differently
        for x, y in self.darts(cycle)[:darts]:
            tip = _to_canvas(x, y)
            tail = _to_canvas(x + 45 * math.sin(lean), y + 45 * math.cos(lean))
            cv2.line(image, tip, tail, (200, 200, 200), 3, cv2.LINE_AA)
            cv2.line(image, _mid(tip, tail, 0.7), tail, (200, 120, 0), 7, cv2.LINE_AA)
        return image


def _to_canvas(x: float, y: float) -> tuple[int, int]:
    return round(_CANVAS / 2 + x), round(_CANVAS / 2 - y)


def _mid(a: tuple[int, int], b: tuple[int, int], f: float) -> tuple[int, int]:
    return round(a[0] + f * (b[0] - a[0])), round(a[1] + f * (b[1] - a[1]))


def _draw_board() -> np.ndarray:
    image = np.full((_CANVAS, _CANVAS, 3), 60, np.uint8)  # the Surround
    centre = (_CANVAS // 2, _CANVAS // 2)
    cv2.circle(image, centre, round(STANDARD.edge), _BLACK, -1, cv2.LINE_AA)
    rings = [
        (STANDARD.double, (_RED, _GREEN)),
        (STANDARD.outer_single, (_BLACK, _CREAM)),
        (STANDARD.treble, (_RED, _GREEN)),
        (STANDARD.inner_single, (_BLACK, _CREAM)),
    ]
    for radius, colours in rings:
        for index in range(len(SEGMENTS)):
            # OpenCV angles go clockwise from +x; Segment 20 is straight up.
            middle = -90 + index * WEDGE_ANGLE
            cv2.ellipse(
                image, centre, (round(radius), round(radius)), 0,
                middle - WEDGE_ANGLE / 2, middle + WEDGE_ANGLE / 2, colours[index % 2], -1, cv2.LINE_AA,
            )
    cv2.circle(image, centre, round(STANDARD.outer_bull), _GREEN, -1, cv2.LINE_AA)
    cv2.circle(image, centre, round(STANDARD.bull), _RED, -1, cv2.LINE_AA)
    return image


def _view_transform(view: int, width: int, height: int) -> np.ndarray:
    """Perspective of a camera looking at the board at an angle from one side."""
    angle = math.radians(view * 120 + 15)
    c, s = math.cos(angle), math.sin(angle)
    m = _CANVAS / 2
    rotate = np.array([[c, -s, m - m * c + m * s], [s, c, m - m * s - m * c], [0, 0, 1]])
    src = np.float32([[0, 0], [_CANVAS, 0], [_CANVAS, _CANVAS], [0, _CANVAS]])
    size = height * 1.05
    top, bottom = size * 0.65, size
    dst = np.float32([
        [width / 2 - top / 2, height * 0.02],
        [width / 2 + top / 2, height * 0.02],
        [width / 2 + bottom / 2, height * 1.0],
        [width / 2 - bottom / 2, height * 1.0],
    ])
    return cv2.getPerspectiveTransform(src, dst) @ rotate


_boards: dict[str, SyntheticBoard] = {}
_boards_lock = threading.Lock()


def shared_board(name: str = "") -> SyntheticBoard:
    """One board per name, shared by every camera showing it."""
    with _boards_lock:
        if name not in _boards:
            _boards[name] = SyntheticBoard()
        return _boards[name]


class SyntheticCamera(ThreadedCamera):
    """Device ``synthetic`` (or ``synthetic:NAME`` for a separate board)."""

    _views_lock = threading.Lock()
    _views_in_use: dict[str, set[int]] = {}

    def __init__(self, device: str, resolution: tuple[int, int], board: SyntheticBoard | None = None) -> None:
        name = device.partition(":")[2]
        self._board = board or shared_board(name)
        with self._views_lock:
            used = self._views_in_use.setdefault(name, set())
            self._view = next(v for v in range(len(used) + 1) if v not in used)
            used.add(self._view)
        self._name = name
        width, height = resolution
        self._transform = _view_transform(self._view, width, height)
        self._cache: tuple[tuple[int, int, bool], np.ndarray] | None = None
        self._rng = np.random.default_rng(self._view)
        self._noise = [self._rng.integers(0, 5, (height, width, 3), np.uint8) for _ in range(4)]
        self._next = time.monotonic()
        super().__init__(device, resolution)

    def close(self) -> None:
        super().close()
        with self._views_lock:
            self._views_in_use.get(self._name, set()).discard(self._view)

    def _open(self) -> None:
        pass

    def _read(self) -> np.ndarray:
        self._stop.wait(max(0.0, self._next - time.monotonic()))
        self._next = max(self._next + 1 / FPS, time.monotonic() - 1)
        image = self.render(time.monotonic())
        exposure, brightness = (c.value for c in self.controls())
        if (exposure, brightness) != (EXPOSURE, 0):
            image = cv2.convertScaleAbs(np.maximum(image * (exposure / EXPOSURE) + brightness, 0))
        return image

    def controls(self) -> list[Control]:
        """Two adjustments, to try the web interface with."""
        fixed = self._adjustments
        return [
            Control("exposure", 10, 1000, 1, EXPOSURE, fixed.get("exposure", EXPOSURE), "exposure" not in fixed),
            Control("brightness", -64, 64, 1, 0, fixed.get("brightness", 0)),
        ]

    def render(self, now: float) -> np.ndarray:
        state = self._board.state(now)
        if self._cache is None or self._cache[0] != state:
            cycle, darts, hand = state
            width, height = self.resolution
            image = cv2.warpPerspective(
                self._board.top_down(cycle, darts, self._view), self._transform, (width, height),
                borderValue=(35, 35, 35),
            )
            if hand:
                cv2.ellipse(image, (width // 2, height // 2), (width // 4, height // 3), 20, 0, 360,
                            (120, 160, 210), -1, cv2.LINE_AA)
            self._cache = (state, image)
        noise = self._noise[int(now * FPS) % len(self._noise)]
        return cv2.add(self._cache[1], noise)
