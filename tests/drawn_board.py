"""An exact drawing of the board as a camera sees it, to test finding it with."""

from functools import lru_cache

import numpy as np

from leagueling_darts_autoscore.calibration import Calibration, Lens
from leagueling_darts_autoscore.geometry import STANDARD, WEDGE_ANGLE

SIZE = (1280, 720)
RED, GREEN, BLACK, CREAM = (40, 40, 200), (60, 140, 40), (25, 25, 25), (190, 225, 235)
WIRE = (150, 150, 150)

# Homographies like those of real cameras, by where the 20 is in the image.
VIEWS = {
    "20 left": np.array([[0.9, -1.2, 640.0], [-1.1, -0.7, 390.0], [0.0006, 0.0004, 1.0]]),
    "20 up": np.array([[1.8, 0.1, 640.0], [0.05, -1.4, 365.0], [0.0001, 0.0009, 1.0]]),
    "20 down": np.array([[-1.8, 0.0, 630.0], [0.0, 1.45, 370.0], [0.0, -0.0010, 1.0]]),
}


@lru_cache
def camera(name="20 up", lens=None, size=SIZE):
    """The Calibration of a made-up camera; ``lens`` is how strongly it distorts."""
    scale = np.diag([size[0] / SIZE[0], size[1] / SIZE[1], 1])
    return Calibration(scale @ VIEWS[name], None if lens is None else Lens.for_image(lens, size))


def draw(calibration, size=SIZE, wires=0.0, surround=(35, 35, 35), noise=0, colours=None):
    """The board as ``calibration`` sees it: every pixel is the average of 2x2
    spots, each looked up on the board. ``wires`` is how thick those are, in mm."""
    return _draw(calibration, size, wires, surround, noise, colours or (RED, GREEN, BLACK, CREAM)).copy()


@lru_cache(maxsize=8)
def _draw(calibration, size, wires, surround, noise, colours):
    width, height = size
    steps = (np.arange(2) + 0.5) / 2
    xs = (np.arange(width)[:, None] + steps).ravel()
    ys = (np.arange(height)[:, None] + steps).ravel()
    pixels = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    if calibration.lens is not None:
        pixels = calibration.lens.straighten(pixels)
    projected = np.column_stack([pixels, np.ones(len(pixels))]) @ calibration.inverse.T
    x, y = projected[:, 0] / projected[:, 2], projected[:, 1] / projected[:, 2]
    seen = _paint(x, y, wires, surround, colours)
    image = seen.reshape(height, 2, width, 2, 3).mean(axis=(1, 3))
    if noise:
        image += np.random.default_rng(1).normal(0, noise, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def _paint(x, y, wires, surround, colours):
    red, green, black, cream = (np.array(c, np.float32) for c in colours)
    radius = np.hypot(x, y)
    degrees = np.degrees(np.arctan2(x, y)) % 360
    dark = np.floor((degrees + WEDGE_ANGLE / 2) / WEDGE_ANGLE).astype(int) % 2 == 0
    out = np.empty((len(x), 3), np.float32)
    out[:] = surround
    out[radius < STANDARD.edge] = black
    for ring, (on_dark, on_light) in ((STANDARD.double, (red, green)), (STANDARD.outer_single, (black, cream)),
                                      (STANDARD.treble, (red, green)), (STANDARD.inner_single, (black, cream))):
        out[(radius < ring) & dark] = on_dark
        out[(radius < ring) & ~dark] = on_light
    out[radius < STANDARD.outer_bull] = green
    out[radius < STANDARD.bull] = red
    if wires:
        on_wire = np.zeros(len(x), bool)
        for ring in (STANDARD.double, STANDARD.outer_single, STANDARD.treble, STANDARD.inner_single,
                     STANDARD.outer_bull, STANDARD.bull):
            on_wire |= np.abs(radius - ring) < wires / 2
        aside = radius * np.abs(np.sin(np.radians((degrees + WEDGE_ANGLE / 2 + 9) % WEDGE_ANGLE - 9)))
        on_wire |= (aside < wires / 2) & (radius > STANDARD.outer_bull) & (radius < STANDARD.double + 12)
        out[on_wire] = WIRE
    return out
