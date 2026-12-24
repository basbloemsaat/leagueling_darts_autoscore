import pytest

from leagueling_darts_autoscore import BULL, Bed, Score, ScoreError


@pytest.mark.parametrize("segment", [1, 20, 25])
def test_valid_segments(segment):
    bed = Bed.BULL if segment == BULL else Bed.TREBLE
    assert Score(segment, bed).segment == segment


@pytest.mark.parametrize("segment", [0, 21, 24, 50, -1, True, 20.0, "20"])
def test_segments_are_1_to_20_or_25(segment):
    with pytest.raises(ScoreError):
        Score(segment, Bed.DOUBLE)


@pytest.mark.parametrize(
    ("segment", "bed", "points"),
    [
        (20, Bed.TREBLE, 60),
        (16, Bed.DOUBLE, 32),
        (5, Bed.OUTER_SINGLE, 5),
        (5, Bed.INNER_SINGLE, 5),
        (25, Bed.OUTER_BULL, 25),
        (25, Bed.BULL, 50),
        (3, Bed.OUTSIDE, 0),
    ],
)
def test_points_follow_bed(segment, bed, points):
    assert Score(segment, bed).points == points


def test_bull_beds_only_in_bull_segment():
    for bed in (Bed.BULL, Bed.OUTER_BULL):
        with pytest.raises(ScoreError):
            Score(20, bed)
    for bed in (Bed.DOUBLE, Bed.OUTER_SINGLE, Bed.TREBLE, Bed.INNER_SINGLE, Bed.OUTSIDE):
        with pytest.raises(ScoreError):
            Score(BULL, bed)


@pytest.mark.parametrize(
    ("score", "text"),
    [
        (Score(20, Bed.TREBLE), "T20"),
        (Score(16, Bed.DOUBLE), "D16"),
        (Score(1, Bed.INNER_SINGLE), "S1"),
        (Score(25, Bed.OUTER_BULL), "25"),
        (Score(25, Bed.BULL), "BULL"),
        (Score(7, Bed.OUTSIDE), "OUT"),
    ],
)
def test_shorthand(score, text):
    assert str(score) == text


def test_bed_labels():
    assert Bed.OUTER_SINGLE.label == "outer single"
    assert Bed.BULL.label == "bull"


def test_serializes_with_derived_fields():
    assert Score(19, Bed.OUTER_SINGLE).to_json() == {
        "segment": 19,
        "bed": "outer_single",
        "multiplier": 1,
        "points": 19,
    }


@pytest.mark.parametrize("score", [Score(s, b) for b in Bed for s in ([25] if b.is_bull else [1, 20])])
def test_round_trips(score):
    assert Score.from_json(score.to_json()) == score


@pytest.mark.parametrize(
    "bad",
    [
        {"segment": 20, "bed": "treble", "multiplier": 3, "points": 20},
        {"segment": 20, "bed": "treble", "multiplier": 1, "points": 60},
        {"segment": 20, "bed": "bull", "multiplier": 2, "points": 40},
        {"segment": 21, "bed": "double", "multiplier": 2, "points": 42},
        {"segment": 20, "bed": "triple", "multiplier": 3, "points": 60},
        {"segment": 20, "bed": "treble", "multiplier": 3, "points": 60.0},
        {"segment": 20, "bed": "treble", "multiplier": 3},
    ],
)
def test_rejects_inconsistent_wire_scores(bad):
    with pytest.raises(ScoreError):
        Score.from_json(bad)
