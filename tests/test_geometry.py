import math

import pytest

from leagueling_darts_autoscore import BULL, STANDARD, Bed, BoardDimensions, Position, Score, position_of, score_at
from leagueling_darts_autoscore.geometry import SEGMENTS, segment_at


def polar(radius, degrees_clockwise_from_top):
    angle = math.radians(degrees_clockwise_from_top)
    return radius * math.sin(angle), radius * math.cos(angle)


ALL_SCORES = [Score(BULL, Bed.BULL), Score(BULL, Bed.OUTER_BULL)] + [
    Score(segment, bed) for segment in range(1, 21) for bed in Bed if not bed.is_bull
]


def test_standard_dimensions():
    assert STANDARD == BoardDimensions(
        bull=6.35, outer_bull=15.9, inner_single=99, treble=107, outer_single=162, double=170, edge=225.5
    )


def test_segments_go_clockwise_from_20():
    assert SEGMENTS[0] == 20
    assert sorted(SEGMENTS) == list(range(1, 21))
    for index, segment in enumerate(SEGMENTS):
        assert score_at(*polar(130, index * 18)) == Score(segment, Bed.OUTER_SINGLE)


@pytest.mark.parametrize(
    ("x", "y", "segment"),
    [(0, 1, 20), (1, 0, 6), (0, -1, 3), (-1, 0, 11)],
)
def test_compass_directions(x, y, segment):
    assert segment_at(x, y) == segment


@pytest.mark.parametrize(
    ("radius", "expected"),
    [
        (0, Score(BULL, Bed.BULL)),
        (6, Score(BULL, Bed.BULL)),
        (10, Score(BULL, Bed.OUTER_BULL)),
        (50, Score(20, Bed.INNER_SINGLE)),
        (103, Score(20, Bed.TREBLE)),
        (130, Score(20, Bed.OUTER_SINGLE)),
        (166, Score(20, Bed.DOUBLE)),
        (200, Score(20, Bed.OUTSIDE)),
        (240, Score(20, Bed.OUTSIDE)),  # in the Surround
        (5000, Score(20, Bed.OUTSIDE)),
    ],
)
def test_beds_from_the_centre_out(radius, expected):
    assert score_at(0, radius) == expected


@pytest.mark.parametrize(
    ("radius", "inside", "outside"),
    [
        (6.35, Bed.BULL, Bed.OUTER_BULL),
        (15.9, Bed.OUTER_BULL, Bed.INNER_SINGLE),
        (99, Bed.INNER_SINGLE, Bed.TREBLE),
        (107, Bed.TREBLE, Bed.OUTER_SINGLE),
        (162, Bed.OUTER_SINGLE, Bed.DOUBLE),
        (170, Bed.DOUBLE, Bed.OUTSIDE),
    ],
)
def test_ring_wires_count_for_the_bed_outside_them(radius, inside, outside):
    x, y = polar(radius - 0.01, 36)  # Segment 18
    assert score_at(x, y).bed == inside
    assert score_at(0, -radius).bed == outside  # exactly on the wire, straight down
    assert score_at(0, -radius - 0.01).bed == outside


def test_segment_wires_count_for_the_segment_clockwise_of_them():
    for index, segment in enumerate(SEGMENTS):
        wire = index * 18 - 9  # between this Segment and the one anticlockwise of it
        anticlockwise = SEGMENTS[index - 1]
        assert score_at(*polar(130, wire - 0.01)).segment == anticlockwise
        assert score_at(*polar(130, wire + 0.01)).segment == segment
    # Exactly on wires, at angles that atan2 gets exactly right.
    assert segment_at(1, 1) == 4  # 45°, between 18 and 4
    assert segment_at(-1, 1) == 12  # -45°, between 5 and 12
    assert segment_at(-1, -1) == 16  # 225°, between 7 and 16


def test_bull_and_outer_bull_have_segment_25_in_every_direction():
    for degrees in range(0, 360, 7):
        assert score_at(*polar(3, degrees)) == Score(BULL, Bed.BULL)
        assert score_at(*polar(12, degrees)) == Score(BULL, Bed.OUTER_BULL)


def test_outside_keeps_its_segment():
    for index, segment in enumerate(SEGMENTS):
        assert score_at(*polar(190, index * 18 + 5)) == Score(segment, Bed.OUTSIDE)


@pytest.mark.parametrize("score", ALL_SCORES, ids=str)
def test_position_of_lies_in_its_bed(score):
    assert score_at(*position_of(score)) == score


def test_position_of_is_in_the_middle_of_the_bed():
    assert position_of(Score(BULL, Bed.BULL)) == Position(0, 0)
    assert position_of(Score(20, Bed.TREBLE)) == pytest.approx((0, 103))
    assert position_of(Score(6, Bed.DOUBLE)) == pytest.approx((166, 0))
    assert position_of(Score(3, Bed.OUTSIDE)) == pytest.approx((0, -(170 + 225.5) / 2))
    assert position_of(Score(BULL, Bed.OUTER_BULL)) == pytest.approx((0, (6.35 + 15.9) / 2))


def test_custom_dimensions():
    small = BoardDimensions(
        bull=5, outer_bull=10, inner_single=50, treble=60, outer_single=90, double=100, edge=120
    )
    assert score_at(0, 103, small) == Score(20, Bed.OUTSIDE)
    assert score_at(0, 55, small) == Score(20, Bed.TREBLE)
    for score in ALL_SCORES:
        assert score_at(*position_of(score, small), small) == score


@pytest.mark.parametrize(
    "radii",
    [
        {"bull": 0},
        {"bull": -1},
        {"treble": 99},
        {"treble": 98},
        {"edge": 170},
        {"double": math.nan},
        {"edge": math.inf},
    ],
)
def test_rejects_impossible_dimensions(radii):
    with pytest.raises(ValueError):
        BoardDimensions(**radii)


@pytest.mark.parametrize("position", [(math.nan, 0), (0, math.inf), (-math.inf, 3)])
def test_rejects_non_finite_positions(position):
    with pytest.raises(ValueError):
        score_at(*position)
