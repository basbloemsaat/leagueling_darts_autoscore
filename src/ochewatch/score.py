"""Where a dart landed, in scoring terms: Segment, Bed, multiplier and points."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

BULL = 25
"""The Segment of the outer bull and bull."""


class ScoreError(ValueError):
    """A Segment, Bed or wire-format Score that doesn't make sense."""


class Bed(StrEnum):
    """The distinct scoring area a dart lands in.

    The value is the name used on the wire (see ``docs/scorekeeper-api.md``).
    """

    DOUBLE = "double"
    OUTER_SINGLE = "outer_single"
    TREBLE = "treble"
    INNER_SINGLE = "inner_single"
    OUTER_BULL = "outer_bull"
    BULL = "bull"
    OUTSIDE = "outside"
    """Beyond the double ring, in the board or its Surround; scores nothing."""

    @property
    def multiplier(self) -> int:
        return _MULTIPLIERS[self]

    @property
    def is_bull(self) -> bool:
        return self in (Bed.OUTER_BULL, Bed.BULL)

    @property
    def label(self) -> str:
        """Human-readable name, such as ``outer single``."""
        return self.value.replace("_", " ")


_MULTIPLIERS = {
    Bed.OUTSIDE: 0,
    Bed.OUTER_SINGLE: 1,
    Bed.INNER_SINGLE: 1,
    Bed.OUTER_BULL: 1,
    Bed.DOUBLE: 2,
    Bed.BULL: 2,
    Bed.TREBLE: 3,
}


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True, slots=True)
class Score:
    """Where a Throw landed in scoring terms.

    Only consistent combinations can be built: the bull Beds go with Segment
    25, every other Bed with a numbered Segment (1-20). For ``Bed.OUTSIDE`` the
    Segment is the wedge the dart is in, beyond the double ring.
    """

    segment: int
    bed: Bed

    def __post_init__(self) -> None:
        if not _is_int(self.segment) or not (1 <= self.segment <= 20 or self.segment == BULL):
            raise ScoreError(f"segment must be 1-20 or 25, got {self.segment!r}")
        if not isinstance(self.bed, Bed):
            raise ScoreError(f"bed must be a Bed, got {self.bed!r}")
        if (self.segment == BULL) != self.bed.is_bull:
            raise ScoreError(f"bed {self.bed.value} is not part of segment {self.segment}")

    @property
    def multiplier(self) -> int:
        return self.bed.multiplier

    @property
    def points(self) -> int:
        return self.segment * self.multiplier

    def __str__(self) -> str:
        """Darts shorthand: ``T20``, ``D16``, ``S5``, ``25`` (outer bull), ``BULL``, ``OUT``."""
        match self.bed:
            case Bed.DOUBLE:
                return f"D{self.segment}"
            case Bed.TREBLE:
                return f"T{self.segment}"
            case Bed.OUTER_SINGLE | Bed.INNER_SINGLE:
                return f"S{self.segment}"
            case Bed.OUTER_BULL:
                return "25"
            case Bed.BULL:
                return "BULL"
            case Bed.OUTSIDE:
                return "OUT"

    def to_json(self) -> dict[str, Any]:
        """The wire fields: ``segment``, ``bed``, and the derived ``multiplier`` and ``points``."""
        return {
            "segment": self.segment,
            "bed": self.bed.value,
            "multiplier": self.multiplier,
            "points": self.points,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Score:
        """Parses the wire fields. ``multiplier`` and ``points`` must match the Segment and Bed."""
        for field in ("segment", "bed", "multiplier", "points"):
            if field not in data:
                raise ScoreError(f"missing field {field!r}")
        try:
            bed = Bed(data["bed"])
        except ValueError:
            beds = ", ".join(b.value for b in Bed)
            raise ScoreError(f"bed must be one of {beds}, got {data['bed']!r}") from None
        score = cls(data["segment"], bed)
        for field, expected in (("multiplier", score.multiplier), ("points", score.points)):
            got = data[field]
            if not _is_int(got) or got != expected:
                raise ScoreError(
                    f"{field} is {got!r}, but segment {score.segment} {bed.value} gives {expected}"
                )
        return score
