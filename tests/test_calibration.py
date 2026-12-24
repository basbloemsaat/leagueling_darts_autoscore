import math

import numpy as np
import pytest

from leagueling_darts_autoscore import synthetic
from leagueling_darts_autoscore.calibration import (
    CALIBRATION_POINTS,
    Calibration,
    CalibrationError,
    Lens,
    point_name,
)
from leagueling_darts_autoscore.geometry import STANDARD, score_at
from leagueling_darts_autoscore.score import Bed

# A camera looking at the board from the lower left, as a homography from the
# board plane (mm, y up) to a 1280x720 image (pixels, y down).
VIEW = np.array([
    [1.6, 0.35, 640.0],
    [0.12, -1.25, 380.0],
    [0.0003, 0.0011, 1.0],
])


def project(matrix, position):
    u, v, w = matrix @ np.array([position[0], position[1], 1.0])
    return u / w, v / w


def seen(matrix=VIEW):
    return [project(matrix, p) for p in CALIBRATION_POINTS]


def test_calibration_points_are_where_the_wires_meet_the_double_ring():
    assert len(CALIBRATION_POINTS) == 20
    for point in CALIBRATION_POINTS:
        assert math.hypot(*point) == pytest.approx(STANDARD.double)
    x, y = CALIBRATION_POINTS[0]
    assert math.degrees(math.atan2(x, y)) == pytest.approx(9)  # between 20 (straight up) and 1
    assert score_at(x - 0.1, y - 0.1).segment == 20 and score_at(x + 0.1, y - 0.1).segment == 1
    assert score_at(x * 0.99, y * 0.99).bed == Bed.DOUBLE
    assert point_name(0) == "20/1"
    assert point_name(5) == "6/10"
    assert point_name(19) == "5/20"


def test_fits_the_view_from_four_points_or_more():
    points = seen()
    for given in (points, [p if i % 5 == 0 else None for i, p in enumerate(points)]):
        calibration = Calibration.from_points(given)
        for position in [(0, 0), (12.5, -80), (-150, 40), (100, 100)]:
            pixel = calibration.to_image(position)
            assert pixel == pytest.approx(project(VIEW, position), abs=1e-3)
            assert calibration.to_board(*pixel) == pytest.approx(position, abs=1e-3)
        assert max(calibration.residuals(given), key=lambda r: r or 0) < 1e-3


def test_the_sign_of_the_matrix_doesnt_matter():
    calibration = Calibration(-VIEW)
    assert calibration.to_image((10, 20)) == pytest.approx(project(VIEW, (10, 20)))
    assert calibration.to_board(*project(VIEW, (10, 20))) == pytest.approx((10, 20))


def test_points_behind_the_camera_or_beyond_the_horizon():
    calibration = Calibration(VIEW)
    # w = 0.0003 x + 0.0011 y + 1 is negative far towards the top right of the board plane.
    assert calibration.to_image((0, -2000)) is None
    # Pixels high above the board are beyond the horizon of the board plane.
    horizon = next(y for y in range(380, -100000, -50) if calibration.to_board(640, y) is None)
    assert horizon < 0


def test_needs_four_points():
    points = seen()
    with pytest.raises(CalibrationError, match="at least 4"):
        Calibration.from_points(points[:3] + [None] * 17)
    with pytest.raises(CalibrationError, match="expected 20"):
        Calibration.from_points(points[:4])


def test_mirrored_points_are_refused():
    mirrored = [(1280 - x, y) for x, y in seen()]
    with pytest.raises(CalibrationError, match="mirrored"):
        Calibration.from_points(mirrored)


def test_a_misplaced_point_stands_out():
    points = seen()
    points[7] = (points[7][0] + 15, points[7][1])
    residuals = Calibration.from_points(points).residuals(points)
    assert max(range(20), key=lambda i: residuals[i]) == 7


def test_scores_darts_on_the_synthetic_board():
    """End to end with the synthetic camera's own view of the board: find the
    Calibration points in its image, then score where its darts land."""
    width, height = 1280, 720
    transform = synthetic._view_transform(1, width, height)
    canvas = synthetic._CANVAS / 2

    def to_pixel(position):
        u, v, w = transform @ np.array([canvas + position[0], canvas - position[1], 1.0])
        return u / w + 0.5, v / w + 0.5  # OpenCV puts pixel centres on whole numbers

    calibration = Calibration.from_points([to_pixel(p) for p in CALIBRATION_POINTS])
    board = synthetic.SyntheticBoard(seed=3)
    for cycle in range(5):
        for x, y in board.darts(cycle):
            position = calibration.to_board(*to_pixel((x, y)))
            assert position == pytest.approx((x, y), abs=1e-3)
            assert score_at(*position) == score_at(x, y)


def test_fit_leaves_out_points_that_dont_agree():
    from leagueling_darts_autoscore.calibration import fit

    points = seen()
    points[3] = (points[3][0] + 40, points[3][1])  # misplaced
    points[7] = points[8]  # mistaken for its neighbour
    points[12] = None  # not found
    result = fit(points, tolerance=5, min_points=8)
    assert result.count == 17
    assert not result.used[3] and not result.used[7] and not result.used[12]
    assert result.residual < 1e-3
    assert result.calibration.to_image((0, 0)) == pytest.approx(project(VIEW, (0, 0)), abs=1e-3)


def test_fit_needs_enough_points_that_agree():
    from leagueling_darts_autoscore.calibration import fit

    points = seen()
    with pytest.raises(CalibrationError, match="only 6 Calibration points found, 8 needed"):
        fit([p if i < 6 else None for i, p in enumerate(points)], tolerance=5, min_points=8)
    scattered = [(p[0] + 30 * (i % 3), p[1] - 25 * (i % 4)) for i, p in enumerate(points)]
    with pytest.raises(CalibrationError):
        fit(scattered, tolerance=2, min_points=12)


def test_fit_refuses_a_mirrored_board():
    from leagueling_darts_autoscore.calibration import fit

    mirrored = [(1280 - x, y) for x, y in seen()]
    with pytest.raises(CalibrationError, match="mirrored"):
        fit(mirrored, tolerance=5, min_points=8)


# Lens distortion

SIZE = (1280, 720)
LENS = Lens.for_image(-0.1, SIZE)


HIGHER = np.array([[1, 0, 0], [0, 1, -40], [0, 0, 1]]) @ VIEW
"""VIEW, moved up so that every Calibration point is in the image, also without distortion."""


def seen_through(lens, position, matrix=VIEW):
    return tuple(float(v) for v in lens.bend(np.array(project(matrix, position))))


def test_a_lens_bends_and_straightens():
    corner = np.array([[100.0, 50.0]])
    bent = LENS.bend(corner)
    # Barrel distortion pulls the corners towards the middle of the image.
    assert np.linalg.norm(bent - LENS.centre) < np.linalg.norm(corner - LENS.centre) - 10
    assert LENS.straighten(bent) == pytest.approx(corner)
    assert LENS.bend(np.array(LENS.centre)) == pytest.approx(LENS.centre)


def test_lens_distortion_is_fitted_from_enough_points():
    points = [seen_through(LENS, p) for p in CALIBRATION_POINTS]
    eight = [p if i % 5 in (0, 2) else None for i, p in enumerate(points)]
    spots = [(0, 0), (60, 70), (-100, 20), (30, -103)]

    def worst(calibration):
        return max(math.dist(calibration.to_board(*seen_through(LENS, s)), s) for s in spots)

    for given in (points, eight):
        calibration = Calibration.from_points(given, SIZE)
        assert calibration.lens.k == pytest.approx(LENS.k, abs=0.01)
        assert worst(calibration) < 0.5
        assert calibration.to_image((60, 70)) == pytest.approx(seen_through(LENS, (60, 70)), abs=0.5)
    assert worst(Calibration.from_points(points)) > 1  # what it corrects


def test_no_lens_is_fitted_without_enough_points_or_distortion():
    points = seen()
    seven = [p if i % 3 == 0 else None for i, p in enumerate(points)]
    assert Calibration.from_points(seven, SIZE).lens is None
    assert Calibration.from_points(points).lens is None  # the size of the image isn't known
    assert Calibration.from_points(points, (64, 48)).lens is None  # not the image these points are in
    straight = Calibration.from_points(seen(HIGHER), SIZE)
    assert straight.lens.k == pytest.approx(0, abs=1e-3)
    assert straight.to_board(*project(HIGHER, (12.5, -80))) == pytest.approx((12.5, -80), abs=0.05)


def test_fit_corrects_for_the_lens_and_still_leaves_out_wrong_points():
    from leagueling_darts_autoscore.calibration import fit

    for k in (-0.05, -0.1, -0.15):
        lens = Lens.for_image(k, SIZE)
        points = [seen_through(lens, p, HIGHER) for p in CALIBRATION_POINTS]
        points[3] = (points[3][0] + 40, points[3][1])
        result = fit(points, tolerance=5, min_points=8, size=SIZE)
        assert result.count == 19 and not result.used[3]
        assert result.calibration.lens.k == pytest.approx(k, abs=0.01)
        for spot in [(0, 0), (60, 70), (-100, 20), (30, -103)]:
            assert math.dist(result.calibration.to_board(*seen_through(lens, spot, HIGHER)), spot) < 0.3


def test_imprecise_points_arent_taken_for_lens_distortion():
    rng = np.random.default_rng(1)
    fitted = []
    for _ in range(30):
        points = [(x + rng.normal(0, 3), y + rng.normal(0, 3)) for x, y in seen(HIGHER)]
        points = [p if i % 5 in (0, 2) else None for i, p in enumerate(points)]
        points = [None if p is None else (min(max(p[0], 0), 1280), min(max(p[1], 0), 720)) for p in points]
        fitted.append(Calibration.from_points(points, SIZE).lens.k)
    assert np.sqrt(np.mean(np.square(fitted))) < 0.13  # 0.16 without allowing for their imprecision
