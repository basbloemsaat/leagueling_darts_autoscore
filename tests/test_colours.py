import math

import cv2
import numpy as np
import pytest
from drawn_board import SIZE, VIEWS, camera, draw

from leagueling_darts_autoscore.calibration import Calibration, CalibrationError
from leagueling_darts_autoscore.colours import direction_of_twenty, find_board
from leagueling_darts_autoscore.geometry import position_of
from leagueling_darts_autoscore.score import Bed, Score
from leagueling_darts_autoscore.training import calibration_error


def turned(calibration, segments):
    """The same view of a board that's turned clockwise by that many Segments."""
    a = math.radians(18 * segments)
    turn = np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]])
    return Calibration(calibration.matrix @ turn, calibration.lens)


@pytest.fixture(scope="module")
def view():
    return find_board(draw(camera()))


@pytest.mark.parametrize("name, lens, size", [
    *((name, 0.14, SIZE) for name in VIEWS),
    ("20 up", None, SIZE),
    ("20 up", -0.1, SIZE),
    ("20 left", 0.14, (640, 360)),
])
def test_finds_the_board_and_corrects_for_the_lens(name, lens, size):
    true = camera(name, lens, size)
    found = find_board(draw(true, size, wires=1.5, noise=3)).with_twenty_towards(direction_of_twenty(true))
    assert calibration_error(true, found) < 0.6  # half a wire
    assert found.lens.k == pytest.approx(lens or 0, abs=0.015)


def test_a_red_surround_isnt_taken_for_a_ring():
    true = camera()
    found = find_board(draw(true, surround=(30, 30, 200))).with_twenty_towards(direction_of_twenty(true))
    assert calibration_error(true, found) < 0.5


def test_finds_the_board_with_darts_in_it():
    true = camera()
    image = draw(true, wires=1.5)
    for score in (Score(20, Bed.TREBLE), Score(5, Bed.OUTER_SINGLE), Score(12, Bed.DOUBLE)):
        tip = np.array(true.to_image(position_of(score)))
        cv2.line(image, tuple(map(int, tip)), tuple(map(int, tip + (60, 90))), (200, 200, 200), 6, cv2.LINE_AA)
    found = find_board(image).with_twenty_towards(direction_of_twenty(true))
    assert calibration_error(true, found) < 1


def test_the_same_image_always_gives_the_same_calibration():
    image = draw(camera(), noise=3)
    assert np.array_equal(find_board(image).calibration.matrix, find_board(image).calibration.matrix)


# Which Segment is 20


@pytest.mark.parametrize("score", [Score(20, Bed.TREBLE), Score(20, Bed.INNER_SINGLE), Score(20, Bed.OUTSIDE)])
def test_a_click_anywhere_on_the_20_or_its_number_will_do(view, score):
    found = view.with_twenty_at(camera().to_image(position_of(score)))
    assert calibration_error(camera(), found) < 0.5


@pytest.mark.parametrize("segment, turns", [(18, 2), (3, 10), (12, -2)])
def test_another_black_segment_can_be_the_20(view, segment, turns):
    # The colours can't tell, so what the person says goes.
    found = view.with_twenty_at(camera().to_image(position_of(Score(segment, Bed.OUTER_SINGLE))))
    assert calibration_error(turned(camera(), turns), found) < 0.5


@pytest.mark.parametrize("segment", [1, 5, 17])
def test_a_cream_segment_isnt_the_20(view, segment):
    with pytest.raises(CalibrationError, match="black Segment"):
        view.with_twenty_at(camera().to_image(position_of(Score(segment, Bed.OUTER_SINGLE))))


def test_the_bull_and_the_surround_arent_the_20(view):
    for position in ((0, 0), (0, 300)):
        with pytest.raises(CalibrationError, match="click the 20"):
            view.with_twenty_at(camera().to_image(position))


def test_the_direction_of_the_20_survives_a_shift_and_another_resolution():
    direction = direction_of_twenty(camera())
    shifted = Calibration(np.array([[1, 0, -40], [0, 1, 15], [0, 0, 1]]) @ turned(camera(), 0.3).matrix)
    small = camera(size=(640, 360))
    for true, size in ((shifted, SIZE), (small, (640, 360))):
        assert calibration_error(true, find_board(draw(true, size)).with_twenty_towards(direction)) < 0.6


def test_a_camera_that_turned_halfway_to_the_next_black_segment_needs_another_click():
    found = find_board(draw(turned(camera(), 1)))
    with pytest.raises(CalibrationError, match="turned too far"):
        found.with_twenty_towards(direction_of_twenty(camera()))


# Not a board


def test_something_else_isnt_a_board():
    noise = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)
    circles = np.zeros((720, 1280, 3), np.uint8)
    for radius, colour in ((300, (40, 40, 200)), (280, (0, 0, 0)), (180, (40, 40, 200)), (160, (0, 0, 0)),
                           (30, (60, 140, 40))):
        cv2.circle(circles, (640, 360), radius, colour, -1)
    for image in (np.zeros((720, 1280, 3), np.uint8), noise, circles):
        with pytest.raises(CalibrationError):
            find_board(image)


def test_a_board_without_its_colours_is_refused():
    grey = cv2.cvtColor(cv2.cvtColor(draw(camera()), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    with pytest.raises(CalibrationError, match="rings weren't found"):
        find_board(grey)
    # Red where green should be, and the other way around, isn't a board that anyone makes.
    wrong = draw(camera(), colours=((60, 140, 40), (40, 40, 200), (25, 25, 25), (190, 225, 235)))
    with pytest.raises(CalibrationError):
        find_board(wrong)


def test_a_person_in_front_of_the_board_is_refused():
    image = draw(camera())
    cv2.ellipse(image, (560, 380), (260, 330), 20, 0, 360, (120, 160, 210), -1)
    with pytest.raises(CalibrationError):
        find_board(image)
