import json
import threading
import time
from datetime import UTC, datetime

import numpy as np
import pytest
from conftest import wait_for
from drawn_board import camera, draw
from test_calibration import LENS, VIEW, project, seen, seen_through

from leagueling_darts_autoscore import calibrator as calibrator_module
from leagueling_darts_autoscore.calibration import CALIBRATION_POINTS, Calibration, CalibrationError
from leagueling_darts_autoscore.calibrator import CLICK_THE_20, Calibrator, CameraCalibration
from leagueling_darts_autoscore.camera import Frame, FrameSet
from leagueling_darts_autoscore.geometry import position_of
from leagueling_darts_autoscore.keypoints import Keypoint, Keypoints, ModelError
from leagueling_darts_autoscore.score import Bed, Score
from leagueling_darts_autoscore.training import calibration_error

IMAGE = np.zeros((720, 1280, 3), np.uint8)
DEVICES = ["cam-a", "cam-b", ""]


class FakeModel:
    """Finds the Calibration points where VIEW puts them, except those in ``missing``."""

    name = "fake.onnx"

    def __init__(self, points=None):
        self.points = seen() if points is None else points
        self.calls = 0
        self.lock = threading.Lock()

    def find(self, image):
        with self.lock:
            self.calls += 1
        return Keypoints((), tuple(None if p is None else Keypoint(p[0], p[1], 0.9) for p in self.points))


def inside():
    """Where VIEW puts the Calibration points, moved up so they're all inside a 1280x720 image."""
    return [(x, y - 20) for x, y in seen()]


def frames(*images):
    return FrameSet(datetime.now(UTC), 0.0, tuple(None if i is None else Frame(i, 0.0, 1) for i in images))


@pytest.fixture
def make(tmp_path):
    made = []

    def make(model=None, path=tmp_path / "calibration.json", loader=None):
        c = Calibrator(3, path, loader or (None if model is None else lambda: model))
        c.start()
        made.append(c)
        return c

    yield make
    for c in made:
        c.stop()


def test_calibrates_due_cameras_when_the_board_is_still(make):
    model = FakeModel()
    c = make(model)
    c.offer(frames(IMAGE, IMAGE, None), DEVICES, automatic=True, still=False)
    assert model.calls == 0  # not while something is moving
    c.offer(frames(IMAGE, IMAGE, None), DEVICES, automatic=True, still=True)
    wait_for(lambda: c.get(0) and c.get(1))
    assert c.get(2) is None
    current = c.get(0)
    assert current.source == "automatic" and current.device == "cam-a" and current.size == (1280, 720)
    assert sum(current.used) == 20 and current.residual < 0.01
    assert current.calibration.to_image((0, 0)) == pytest.approx(project(VIEW, (0, 0)), abs=0.01)
    wait_for(lambda: not c.status()["busy"])
    assert c.status() == {"model": "fake.onnx", "model_problem": None, "busy": False}

    c.offer(frames(IMAGE, IMAGE, None), DEVICES, automatic=True, still=True)
    assert model.calls == 2  # done until it's needed again
    c.need([1])
    c.offer(frames(IMAGE, IMAGE, None), DEVICES, automatic=True, still=True)
    wait_for(lambda: model.calls == 3)


def test_nothing_happens_when_automatic_calibration_is_off(make):
    model = FakeModel()
    c = make(model)
    c.offer(frames(IMAGE, IMAGE, None), DEVICES, automatic=False, still=True)
    assert model.calls == 0 and not c.status()["busy"]


def test_a_failed_calibration_keeps_the_previous_one_and_is_retried(make, monkeypatch):
    monkeypatch.setattr(calibrator_module, "RETRY_INTERVAL", 0.5)
    model = FakeModel()
    c = make(model)
    c.offer(frames(IMAGE, None, None), DEVICES, automatic=True, still=True)
    good = wait_for(lambda: c.get(0))

    model.points = [p if i < 5 else None for i, p in enumerate(seen())]
    c.need([0])
    c.offer(frames(IMAGE, None, None), DEVICES, automatic=True, still=True)
    failed = wait_for(lambda: c.camera_status(0)["failed"])
    assert failed["problem"] == "only 5 Calibration points found, 8 needed"
    assert c.get(0) is good

    calls = model.calls
    c.offer(frames(IMAGE, None, None), DEVICES, automatic=True, still=True)
    assert model.calls == calls  # not straight away
    time.sleep(0.6)
    model.points = seen()
    c.offer(frames(IMAGE, None, None), DEVICES, automatic=True, still=True)
    wait_for(lambda: c.get(0) is not good)
    assert c.camera_status(0)["failed"] is None


def test_without_a_model(make):
    c = make()
    assert c.status() == {"model": None, "model_problem": None, "busy": False}
    c.offer(frames(IMAGE, None, None), DEVICES, automatic=True, still=True)
    failed = wait_for(lambda: c.camera_status(0)["failed"])
    assert failed["problem"] == "the board's red and green rings weren't found"


def test_a_model_that_cant_be_loaded(make):
    def broken():
        raise ModelError("keypoints.onnx can't be loaded: nonsense")

    c = make(loader=broken)
    c.offer(frames(IMAGE, None, None), DEVICES, automatic=True, still=True)
    wait_for(lambda: c.camera_status(0)["failed"])
    assert c.status()["model_problem"] == "keypoints.onnx can't be loaded: nonsense"


def test_calibrating_by_hand(make):
    model = FakeModel()
    c = make(model)
    clicked = [p if i % 5 == 0 else None for i, p in enumerate(inside())]
    current = c.set_manual(1, clicked, "cam-b", (1280, 720))
    assert current.source == "manual" and sum(current.used) == 4
    assert c.get(1) is current
    with pytest.raises(CalibrationError, match="at least 4"):
        c.set_manual(1, clicked[:5] + [None] * 15, "cam-b", (1280, 720))
    with pytest.raises(CalibrationError, match="in the camera's 640x480 image"):
        c.set_manual(1, clicked, "cam-b", (640, 480))
    c.forget(1)
    assert c.get(1) is None


def test_a_calibration_by_hand_is_kept_until_an_automatic_one_succeeds(make):
    model = FakeModel()
    c = make(model)
    c.set_manual(0, inside(), "cam-a", (1280, 720))
    c.offer(frames(IMAGE, None, None), DEVICES, automatic=True, still=True)
    assert model.calls == 0  # it isn't due: it was just calibrated
    c.need([0])
    c.offer(frames(IMAGE, None, None), DEVICES, automatic=True, still=True)
    wait_for(lambda: c.get(0).source == "automatic")


def test_calibrations_are_kept_on_disk_for_their_camera(make, tmp_path):
    path = tmp_path / "calibration.json"
    c = make(FakeModel(), path)
    c.set_manual(0, inside(), "cam-a", (1280, 720))
    c.set_manual(1, inside(), "cam-b", (1280, 720))
    data = json.loads(path.read_text())
    assert data["format"] == 1 and data["cameras"][2] is None
    assert data["cameras"][0]["source"] == "manual"

    again = make(FakeModel(), path)
    assert again.get(0).calibration.to_image((0, 0)) == pytest.approx(c.get(0).calibration.to_image((0, 0)), abs=0.01)
    again.camera_opened(0, "cam-a")
    again.camera_opened(1, "cam-z")  # another camera in this slot
    assert again.get(0) is not None and again.get(1) is None
    assert json.loads(path.read_text())["cameras"][1] is None

    small = np.zeros((480, 640, 3), np.uint8)
    again.offer(frames(small, None, None), DEVICES, automatic=False, still=True)
    assert again.get(0) is None  # its images changed size


def test_an_unreadable_file_means_starting_afresh(make, tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text("{nonsense")
    c = make(FakeModel(), path)
    assert c.get(0) is None


def test_camera_calibration_round_trips_through_json():
    original = CameraCalibration.from_points("automatic", seen(), [i != 3 for i in range(20)], "cam-a", (1280, 720))
    copy = CameraCalibration.from_json(json.loads(json.dumps(original.to_json())))
    assert copy.used == original.used and copy.size == (1280, 720) and copy.time == original.time.replace(
        microsecond=original.time.microsecond // 1000 * 1000)
    assert copy.calibration.to_image((50, 50)) == pytest.approx(original.calibration.to_image((50, 50)), abs=0.01)


# What happens while an automatic Calibration is running


class SlowModel(FakeModel):
    """Doesn't answer until it's told to."""

    def __init__(self, points=None):
        super().__init__(points)
        self.started = threading.Event()
        self.answer = threading.Event()

    def find(self, image):
        self.started.set()
        assert self.answer.wait(5)
        return super().find(image)


@pytest.fixture
def running(make):
    """Starts calibrating camera 1, runs ``meanwhile``, and lets the model answer."""
    def run(meanwhile, points=None):
        model = SlowModel(points)
        c = make(model)
        c.offer(frames(IMAGE, None, None), DEVICES, automatic=True, still=True)
        assert model.started.wait(5)
        meanwhile(c)
        model.answer.set()
        wait_for(lambda: not c.status()["busy"])
        return c, model

    return run


@pytest.mark.parametrize("points", [None, [None] * 20], ids=["succeeds", "fails"])
def test_a_calibration_of_a_camera_that_was_replaced_meanwhile_is_ignored(running, points):
    c, model = running(lambda c: c.camera_opened(0, "cam-new"), points)
    assert model.calls == 1
    assert c.camera_status(0) == {"current": None, "failed": None, "twenty_known": False}
    model.points = seen()
    c.offer(frames(IMAGE, None, None), ["cam-new", "", ""], automatic=True, still=True)  # without waiting a minute
    assert wait_for(lambda: c.get(0)).device == "cam-new"


def test_a_running_calibration_doesnt_replace_one_made_by_hand_meanwhile(running):
    c, _ = running(lambda c: c.set_manual(0, inside(), "cam-a", (1280, 720)))
    assert c.get(0).source == "manual"


def test_a_running_calibration_doesnt_come_back_after_forgetting_it(running):
    c, _ = running(lambda c: c.forget(0))
    assert c.get(0) is None


def test_a_running_calibration_that_still_applies_is_used(running):
    c, model = running(lambda c: c.camera_opened(1, "cam-other"))  # another slot
    assert c.get(0).device == "cam-a" and model.calls == 1


def test_a_failure_doesnt_delay_a_calibration_needed_meanwhile(running):
    c, model = running(lambda c: c.need([0]), points=[None] * 20)
    assert c.camera_status(0)["failed"]
    model.points = seen()
    c.offer(frames(IMAGE, None, None), DEVICES, automatic=True, still=True)
    wait_for(lambda: c.get(0))


def test_the_lens_is_corrected_for(make):
    points = [seen_through(LENS, p) for p in CALIBRATION_POINTS]
    c = make(FakeModel(points))
    c.offer(frames(IMAGE, None, None), DEVICES, automatic=True, still=True)
    automatic = wait_for(lambda: c.get(0))
    by_hand = c.set_manual(1, points, "cam-b", (1280, 720))
    restarted = make()  # reads what was stored
    for current in (automatic, by_hand, restarted.get(0), restarted.get(1)):
        assert current.calibration.lens.k == pytest.approx(LENS.k, abs=0.01)
        assert current.calibration.to_board(*seen_through(LENS, (60, 70))) == pytest.approx((60, 70), abs=0.3)
    # The web interface needs it to draw the board's lines.
    assert c.camera_status(0)["current"]["lens"] == automatic.calibration.lens.to_json()


# By the board's colours


TWENTY = camera().to_image(position_of(Score(20, Bed.OUTER_SINGLE)))
SIZE = (1280, 720)


def board_points(true):
    return [true.to_image(p) for p in CALIBRATION_POINTS]


def nudged(pixels):
    """The same camera, pushed aside a little."""
    return Calibration(np.array([[1, 0, pixels], [0, 1, 0], [0, 0, 1]]) @ camera().matrix)


def calibrate(c, image, slot=0):
    """Calibrates one camera automatically, and gives its status."""
    before = c.camera_status(slot)
    c.need([slot])
    images = [None, None, None]
    images[slot] = image
    c.offer(frames(*images), DEVICES, automatic=True, still=True)
    return wait_for(lambda: not c.status()["busy"] and (now := c.camera_status(slot)) != before and now)


def test_without_a_model_it_only_needs_to_know_which_segment_is_20(make, tmp_path):
    c = make()
    status = calibrate(c, draw(camera()))
    assert status["failed"]["problem"] == CLICK_THE_20 and not status["twenty_known"]

    clicked = c.set_twenty(0, TWENTY, draw(camera()), "cam-a")
    assert clicked.source == "automatic" and clicked.method == "colours" and clicked.size == SIZE
    assert calibration_error(camera(), clicked.calibration) < 0.5
    status = c.camera_status(0)
    assert status["twenty_known"] and status["failed"] is None and status["current"]["method"] == "colours"

    # From then on it's automatic, also when the camera moves a little, and after a restart.
    moved = calibrate(c, draw(nudged(8)))
    assert moved["failed"] is None
    assert calibration_error(nudged(8), c.get(0).calibration) < 0.5
    again = make()
    assert np.allclose(again.get(0).calibration.matrix, c.get(0).calibration.matrix)
    assert again.get(0).calibration.lens == c.get(0).calibration.lens
    calibrate(again, draw(camera()))
    assert calibration_error(camera(), again.get(0).calibration) < 0.5


def test_a_click_that_isnt_the_20_changes_nothing(make):
    c = make()
    with pytest.raises(CalibrationError, match="black Segment"):
        c.set_twenty(0, camera().to_image(position_of(Score(1, Bed.OUTER_SINGLE))), draw(camera()), "cam-a")
    with pytest.raises(CalibrationError, match="weren't found"):
        c.set_twenty(0, TWENTY, IMAGE, "cam-a")
    assert c.camera_status(0) == {"current": None, "failed": None, "twenty_known": False}


def test_a_calibration_by_hand_says_where_the_20_is_too(make, tmp_path):
    path = tmp_path / "calibration.json"
    c = make()
    c.set_manual(0, board_points(camera()), "cam-a", SIZE)
    assert c.camera_status(0)["twenty_known"]
    calibrate(c, draw(camera()))
    assert c.get(0).method == "colours" and calibration_error(camera(), c.get(0).calibration) < 0.5

    # As stored by a version from before colours were used.
    c.set_manual(0, board_points(camera()), "cam-a", SIZE)
    data = json.loads(path.read_text())
    del data["twenties"], data["cameras"][0]["method"]
    path.write_text(json.dumps(data))
    upgraded = make()
    assert upgraded.get(0).method == "hand" and upgraded.camera_status(0)["twenty_known"]


def test_the_model_says_which_segment_is_20_until_a_person_does(make):
    # The model is a few pixels off, but that's near enough to know which Segment is which.
    model = FakeModel([(x + 6, y - 4) for x, y in board_points(camera())])
    c = make(model)
    status = calibrate(c, draw(camera()))
    assert status["current"]["method"] == "colours" and not status["twenty_known"]
    assert calibration_error(camera(), c.get(0).calibration) < 0.5
    calls = model.calls
    c.set_twenty(0, TWENTY, draw(camera()), "cam-a")
    calibrate(c, draw(nudged(3)))
    assert model.calls == calls  # it isn't needed any more


def test_the_model_stands_in_when_the_colours_cant_be_made_out(make):
    c = make(FakeModel(board_points(camera())))
    c.set_twenty(0, TWENTY, draw(camera()), "cam-a")
    calibrate(c, IMAGE)
    assert c.get(0).source == "automatic" and c.get(0).method == "model"


def test_a_model_that_finds_nothing_leaves_it_to_the_person(make):
    c = make(FakeModel([None] * 20))
    assert calibrate(c, draw(camera()))["failed"]["problem"] == CLICK_THE_20


def test_the_20_is_forgotten_with_the_calibration_and_with_the_camera(make):
    c = make()
    for forget in (lambda: c.forget(0), lambda: c.camera_opened(0, "cam-new")):
        c.set_twenty(0, TWENTY, draw(camera()), "cam-a")
        c.camera_opened(0, "cam-a")
        assert c.camera_status(0)["twenty_known"]
        forget()
        assert c.camera_status(0) == {"current": None, "failed": None, "twenty_known": False}
    assert not make().camera_status(0)["twenty_known"]


def test_the_20_is_still_known_at_another_resolution(make):
    c = make()
    c.set_twenty(0, TWENTY, draw(camera()), "cam-a")
    small = (640, 360)
    c.offer(frames(draw(camera(size=small), small), None, None), DEVICES, automatic=True, still=True)
    current = wait_for(lambda: (now := c.get(0)) and now.size == small and now)
    assert calibration_error(camera(size=small), current.calibration) < 0.6


def test_a_camera_replaced_while_the_20_was_clicked(make, monkeypatch):
    c = make()
    real = calibrator_module.find_board

    def slow(image):
        c.camera_opened(0, "cam-new")
        return real(image)

    monkeypatch.setattr(calibrator_module, "find_board", slow)
    with pytest.raises(CalibrationError, match="changed meanwhile"):
        c.set_twenty(0, TWENTY, draw(camera()), "cam-a")
    assert c.get(0) is None


def test_points_outside_the_image_arent_used(make):
    # A camera that doesn't see all of the double ring can still be calibrated by the colours.
    true = Calibration(np.array([[1, 0, 0], [0, 1, 75], [0, 0, 1]]) @ camera().matrix)
    c = make()
    current = c.set_twenty(0, true.to_image(position_of(Score(20, Bed.OUTER_SINGLE))), draw(true), "cam-a")
    assert calibration_error(true, current.calibration) < 1
    assert 10 < sum(current.used) < 20
    copy = CameraCalibration.from_json(json.loads(json.dumps(current.to_json())))
    assert calibration_error(current.calibration, copy.calibration) < 0.01 and copy.used == current.used
