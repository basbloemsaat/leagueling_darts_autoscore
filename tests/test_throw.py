from datetime import UTC, datetime, timedelta, timezone

import pytest
from conftest import BOARD

from leagueling_darts_autoscore import Bed, Score, Throw
from leagueling_darts_autoscore.throw import ThrowError

WIRE = {
    "board_id": BOARD,
    "sequence": 17,
    "timestamp": "2026-12-20T19:31:05.250Z",
    "segment": 20,
    "bed": "treble",
    "multiplier": 3,
    "points": 60,
}


def test_wire_format():
    throw = Throw(BOARD, 17, datetime(2026, 12, 20, 19, 31, 5, 250_000, tzinfo=UTC), Score(20, Bed.TREBLE))
    assert throw.to_json() == WIRE
    assert Throw.from_json(WIRE) == throw


def test_timestamp_is_utc_with_milliseconds():
    cet = timezone(timedelta(hours=1))
    throw = Throw(BOARD, 1, datetime(2026, 12, 20, 20, 31, 5, 250_999, tzinfo=cet), Score(20, Bed.TREBLE))
    assert throw.timestamp == datetime(2026, 12, 20, 19, 31, 5, 250_000, tzinfo=UTC)
    assert throw.to_json()["timestamp"] == "2026-12-20T19:31:05.250Z"
    assert Throw.from_json(throw.to_json()) == throw


def test_accepts_offsets_on_the_wire():
    throw = Throw.from_json({**WIRE, "timestamp": "2026-12-20T20:31:05.250+01:00"})
    assert throw.to_json() == WIRE


@pytest.mark.parametrize(
    "change",
    [
        {"points": 20},
        {"sequence": 0},
        {"sequence": "17"},
        {"board_id": 3},
        {"board_id": "board 3"},
        {"timestamp": "2026-12-20T19:31:05.250"},
        {"timestamp": "yesterday"},
        {"timestamp": 1797795065},
    ],
)
def test_rejects_invalid_throws(change):
    with pytest.raises(ValueError):
        Throw.from_json({**WIRE, **change})


@pytest.mark.parametrize("field", ["board_id", "sequence", "timestamp", "segment"])
def test_rejects_missing_fields(field):
    data = dict(WIRE)
    del data[field]
    with pytest.raises(ValueError):
        Throw.from_json(data)


def test_rejects_naive_timestamps():
    with pytest.raises(ThrowError):
        Throw(BOARD, 1, datetime(2026, 12, 20), Score(20, Bed.TREBLE))


def test_rejects_non_objects():
    with pytest.raises(ThrowError):
        Throw.from_json([WIRE])
