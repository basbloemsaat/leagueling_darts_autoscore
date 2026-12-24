import math

import numpy as np
import pytest

from leagueling_darts_autoscore import synthetic
from leagueling_darts_autoscore.calibration import CALIBRATION_POINTS, Calibration, CalibrationError, point_name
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
