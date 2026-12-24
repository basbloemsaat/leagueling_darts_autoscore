import math
from dataclasses import replace

import cv2
import numpy as np
import pytest
from test_calibration import LENS, VIEW, seen, seen_through
from test_dataset import POINTS, make

from leagueling_darts_autoscore.calibration import CALIBRATION_POINTS, Calibration
from leagueling_darts_autoscore.keypoints import Keypoint, Keypoints
from leagueling_darts_autoscore.training import CheckResult, TrainingError, calibration_error, check, input_size


class ShiftedModel:
    """Finds the Calibration points ``shift`` pixels to the right of where
    they're labeled, and a tip at (102, 100) and at (900, 600)."""

    name = "shifted"

    def __init__(self, shift=0.0):
        self.shift = shift

    def find(self, image):
        points = tuple(Keypoint(x + self.shift, y, 0.9) for x, y in POINTS)
        return Keypoints((Keypoint(102, 100, 0.8), Keypoint(900, 600, 0.7)), points)


def test_calibration_error_is_in_mm_on_the_board():
    labeled = Calibration(VIEW)
    assert calibration_error(labeled, labeled) == pytest.approx(0, abs=1e-6)
    moved = Calibration.from_points([(x + 3, y) for x, y in seen()])
    error = calibration_error(labeled, moved)
    assert 1 < error < 5  # 3 pixels is a few mm in this view


def test_check_measures_tips_and_calibration_against_the_labels(tmp_path):
    recording = make(tmp_path)
    result = check(ShiftedModel(), recording)
    # Images at frames 2, 4, 8 and 11 of camera 1, with 0, 1, 2 and 0 tips.
    assert result.images == 4 and result.tips == 3
    assert result.tip_errors == [2.0, 2.0]  # (102, 100) is 2 px from the tip at (100, 100); none at (200, 200)
    assert result.extra_tips == 4 + 2  # (900, 600) in every image, and (102, 100) where no dart is: frames 2, 11
    assert result.calibrations == 4 and len(result.calibration_errors) == 4
    assert max(result.calibration_errors) < 0.01
    assert len(result.seconds) == 4

    shifted = check(ShiftedModel(shift=4), recording, include=lambda frame: frame > 2)
    assert shifted.images == 3 and min(shifted.calibration_errors) > 1


def test_check_compares_with_a_calibration_that_is_corrected_for_the_lens(tmp_path, monkeypatch):
    from leagueling_darts_autoscore import training

    bent = [seen_through(LENS, p) for p in CALIBRATION_POINTS]
    recording = make(tmp_path)
    recording.put_calibration(0, {"frame": 1, "points": [list(p) for p in bent]})

    class Model:
        name = "bent"

        def find(self, image):
            return Keypoints((), tuple(Keypoint(x, y, 0.9) for x, y in bent))

    assert max(check(Model(), recording).calibration_errors) < 0.01
    # An engine that ignored the lens would be seen to be off.
    real = training.calibrate_image
    monkeypatch.setattr(training, "calibrate_image", lambda model, image: (
        None, replace(real(model, image)[1], calibration=Calibration.from_points(bent))))
    assert min(check(Model(), recording).calibration_errors) > 1


def test_check_result_lines():
    result = CheckResult(images=10, tips=4, tip_errors=[1.0, 2.0, 3.0], extra_tips=1, calibrations=10,
                         calibration_errors=[0.5] * 9, seconds=[0.05] * 10)
    result.failures["only 3 Calibration points found, 8 needed"] += 1
    total = CheckResult()
    total.add(result)
    assert total.lines() == [
        "10 images, 50 ms each on this computer",
        "tips: found 3 of 4 (75.0%), off by 2.0 px (median), 3.0 px (95%); 1 found that aren't there",
        "automatic Calibration: 9 of 10 (90.0%), off by up to 0.5 mm (median), 0.5 mm (95%)",
        "  failed 1x: only 3 Calibration points found, 8 needed",
    ]
    assert math.isfinite(np.median(total.tip_errors))


def test_the_model_sees_images_at_full_resolution_unless_told_otherwise(tmp_path):
    images = tmp_path / "images" / "train"
    images.mkdir(parents=True)
    with pytest.raises(TrainingError, match="no images"):
        input_size(tmp_path)
    cv2.imwrite(str(images / "a.jpg"), np.zeros((720, 1280, 3), np.uint8))
    assert input_size(tmp_path) == (1280, 736)
    assert input_size(tmp_path, 640) == (640, 384)
