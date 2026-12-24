"""Board geometry: where on the board face a dart is → its Segment and Bed.

Positions are on the board plane, in millimetres from the centre of the bull,
with x to the right and y up as seen from the oche, so Segment 20 is along +y
and Segment 6 along +x.

Every position beyond the double ring is Outside, however far out. The
cameras only have to see out to the double ring, so a position out there is
only ever measured when a camera happens to see that part of the board or
Surround.

A real dart can't stick in a wire, but a measured position can land exactly on
one. Such a position counts for the Bed outside the wire, and for the Segment
clockwise of it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import NamedTuple

from leagueling_darts_autoscore.score import BULL, Bed, Score

POINT_DIAMETER = 2.0
"""Thickness of a steel dart's point, in mm. Where it enters the board is a
circle this wide, not a spot; a dart's position is the middle of it (ADR 0013)."""

SEGMENTS = (20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5)
"""The Segments clockwise from the top of the board."""

WEDGE_ANGLE = 360 / len(SEGMENTS)
"""Degrees spanned by one Segment."""


class Position(NamedTuple):
    """A point on the board plane, in mm from the centre of the bull."""

    x: float
    y: float


@dataclass(frozen=True, slots=True)
class BoardDimensions:
    """Where each Bed ends: its outer edge, in mm from the centre of the bull.

    The defaults are the standard (WDF) dimensions. Everything beyond the
    double ring is Outside, so ``edge`` is not a scoring boundary; it's where
    the board face ends and the Surround begins.
    """

    bull: float = 6.35
    outer_bull: float = 15.9
    inner_single: float = 99.0
    treble: float = 107.0
    outer_single: float = 162.0
    double: float = 170.0
    edge: float = 225.5

    def __post_init__(self) -> None:
        previous_name, previous = "the centre", 0.0
        for f in fields(self):
            radius = getattr(self, f.name)
            if not math.isfinite(radius) or radius <= previous:
                raise ValueError(
                    f"{f.name} radius must be larger than {previous_name} ({previous}), got {radius}"
                )
            previous_name, previous = f.name, radius

    def _rings(self) -> tuple[tuple[float, Bed], ...]:
        """(outer edge, Bed) from the centre outwards, up to the double ring."""
        return (
            (self.bull, Bed.BULL),
            (self.outer_bull, Bed.OUTER_BULL),
            (self.inner_single, Bed.INNER_SINGLE),
            (self.treble, Bed.TREBLE),
            (self.outer_single, Bed.OUTER_SINGLE),
            (self.double, Bed.DOUBLE),
        )

    def bed_at(self, radius: float) -> Bed:
        """The Bed at ``radius`` mm from the centre of the bull."""
        for outer_edge, bed in self._rings():
            if radius < outer_edge:
                return bed
        return Bed.OUTSIDE

    def radii(self, bed: Bed) -> tuple[float, float]:
        """Inner and outer edge of ``bed``. Outside is given up to the ``edge`` of the board face."""
        inner = 0.0
        for outer, ring in (*self._rings(), (self.edge, Bed.OUTSIDE)):
            if ring == bed:
                return inner, outer
            inner = outer
        raise AssertionError(bed)  # every Bed is a ring


STANDARD = BoardDimensions()


def segment_at(x: float, y: float) -> int:
    """The numbered Segment (1-20) whose wedge contains the direction of (x, y).

    The centre of the bull has no direction; it gives 20.
    """
    clockwise_from_top = math.degrees(math.atan2(x, y))
    index = math.floor((clockwise_from_top + WEDGE_ANGLE / 2) / WEDGE_ANGLE)
    return SEGMENTS[index % len(SEGMENTS)]


def score_at(x: float, y: float, dimensions: BoardDimensions = STANDARD) -> Score:
    """The Score of a dart whose tip is at board position (x, y), in mm."""
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"position must be finite, got ({x}, {y})")
    bed = dimensions.bed_at(math.hypot(x, y))
    return Score(BULL if bed.is_bull else segment_at(x, y), bed)


def position_of(score: Score, dimensions: BoardDimensions = STANDARD) -> Position:
    """The middle of ``score``'s Bed: halfway between its inner and outer edge,
    on the centre line of its Segment. The outer bull is taken towards 20, and
    Outside halfway between the double ring and the edge of the board face."""
    if score.bed == Bed.BULL:
        return Position(0.0, 0.0)
    inner, outer = dimensions.radii(score.bed)
    radius = (inner + outer) / 2
    segment = SEGMENTS[0] if score.bed.is_bull else score.segment
    angle = math.radians(SEGMENTS.index(segment) * WEDGE_ANGLE)
    return Position(radius * math.sin(angle), radius * math.cos(angle))
