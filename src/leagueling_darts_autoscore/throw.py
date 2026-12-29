"""A single dart that has landed in the Board, as reported to the Scorekeeper."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from leagueling_darts_autoscore._parsing import is_int
from leagueling_darts_autoscore.board_id import BoardIdError, parse_board_id
from leagueling_darts_autoscore.score import Score


class ThrowError(ValueError):
    """A Throw, or its wire format, that doesn't make sense.

    Problems with the Score part raise ``ScoreError`` instead.
    """


def format_timestamp(timestamp: datetime) -> str:
    """RFC 3339 in UTC with millisecond precision, such as ``2026-12-20T19:31:05.250Z``."""
    return timestamp.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_timestamp(text: str) -> datetime:
    """Parses an RFC 3339 timestamp, which must include a UTC offset."""
    try:
        timestamp = datetime.fromisoformat(text)
    except (TypeError, ValueError):
        raise ThrowError(f"timestamp must be an RFC 3339 string, got {text!r}") from None
    if timestamp.tzinfo is None:
        raise ThrowError(f"timestamp must include a UTC offset, got {text!r}")
    return timestamp


@dataclass(frozen=True, slots=True)
class Throw:
    """A single dart that has landed in the Board, together with its Score.

    This is the body POSTed to the Scorekeeper; see ``docs/scorekeeper-api.md``.
    ``timestamp`` is normalised to UTC and truncated to milliseconds, which is
    the precision sent on the wire, so a Throw survives a round trip unchanged.
    """

    board_id: str
    sequence: int
    """Per Board, starts at 1 and goes up by one for every Throw detected,
    including Throws that end up being dropped, so the Scorekeeper can detect
    gaps and duplicates."""
    timestamp: datetime
    """When the dart landed."""
    score: Score

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "board_id", parse_board_id(self.board_id))
        except BoardIdError as e:
            raise ThrowError(f"board_id: {e}") from None
        if not is_int(self.sequence) or self.sequence < 1:
            raise ThrowError(f"sequence must be an integer >= 1, got {self.sequence!r}")
        if not isinstance(self.timestamp, datetime) or self.timestamp.tzinfo is None:
            raise ThrowError(f"timestamp must be a timezone-aware datetime, got {self.timestamp!r}")
        if not isinstance(self.score, Score):
            raise ThrowError(f"score must be a Score, got {self.score!r}")
        ts = self.timestamp.astimezone(UTC)
        object.__setattr__(self, "timestamp", ts.replace(microsecond=ts.microsecond // 1000 * 1000))

    def to_json(self) -> dict[str, Any]:
        return {
            "board_id": self.board_id,
            "sequence": self.sequence,
            "timestamp": format_timestamp(self.timestamp),
            **self.score.to_json(),
        }

    @classmethod
    def from_json(cls, data: Any) -> Throw:
        """Parses and validates a Throw as received from the wire."""
        if not isinstance(data, dict):
            raise ThrowError(f"a Throw must be a JSON object, got {type(data).__name__}")
        for field in ("board_id", "sequence", "timestamp"):
            if field not in data:
                raise ThrowError(f"missing field {field!r}")
        return cls(
            board_id=data["board_id"],
            sequence=data["sequence"],
            timestamp=parse_timestamp(data["timestamp"]),
            score=Score.from_json(data),
        )
