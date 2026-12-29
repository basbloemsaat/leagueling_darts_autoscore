from types import SimpleNamespace

import numpy as np
import pytest

from leagueling_darts_autoscore.keypoints import (
    CLASSES,
    TIP,
    Keypoint,
    Keypoints,
    ModelError,
    OnnxKeypointModel,
    collect,
    decode,
    find_model,
    letterbox,
)

NC = len(CLASSES)


def test_classes_are_the_tip_then_every_calibration_point_in_order():
    assert NC == 21
    assert CLASSES[TIP] == "tip"
    assert CLASSES[1] == "20/1" and CLASSES[6] == "6/10" and CLASSES[20] == "5/20"


def raw_output(objects, candidates=50):
    """The usual YOLO pose output: one column per candidate, (cx, cy, w, h,
    class scores..., kx, ky, visibility); ``objects`` are (x, y, class, score)."""
    out = np.zeros((1, 4 + NC + 3, candidates), np.float32)
    out[0, 4:4 + NC, :] = 0.01
    for column, (x, y, cls, score) in enumerate(objects):
        out[0, :4, column] = (x + 1, y - 1, 20, 18)  # the box isn't quite centred on the keypoint
        out[0, 4 + cls, column] = score
        out[0, 4 + NC:, column] = (x, y, 0.9)
    return out


def test_decodes_the_usual_output():
    rows = decode(raw_output([(100, 50, 3, 0.9), (200, 60, TIP, 0.8), (10, 10, TIP, 0.05)]), NC, 3)
    np.testing.assert_allclose(rows, [[100, 50, 20, 0.9, 3], [200, 60, 20, 0.8, 0]], rtol=1e-6)


def test_decodes_end_to_end_output():
    out = np.zeros((1, 300, 9), np.float32)
    out[0, 0] = (90, 40, 110, 58, 0.7, 5, 100, 50, 0.9)
    out[0, 1] = (0, 0, 10, 10, 0.02, 0, 5, 5, 0.9)  # too unsure
    rows = decode(out, NC, 3)
    np.testing.assert_allclose(rows, [[100, 50, 20, 0.7, 5]], rtol=1e-6)


def test_output_of_another_shape_is_refused():
    with pytest.raises(ModelError, match="isn't for 21 classes"):
        decode(np.zeros((1, 56, 8400), np.float32), NC, 3)  # a model for people: 1 class, 17 keypoints


def test_collects_distinct_tips_and_the_best_place_for_each_calibration_point():
    rows = np.array([
        [500, 300, 30, 0.6, TIP],
        [505, 302, 30, 0.9, TIP],  # the same tip, more sure
        [700, 300, 30, 0.7, TIP],
        [100, 100, 30, 0.4, 1],
        [120, 100, 30, 0.8, 1],
        [300, 50, 30, 0.5, 20],
    ])
    found = collect(rows, image_width=1280)
    assert found.tips == (Keypoint(505, 302, 0.9), Keypoint(700, 300, 0.7))
    assert found.calibration_points[0] == Keypoint(120, 100, 0.8)
    assert found.calibration_points[19] == Keypoint(300, 50, 0.5)
    assert found.calibration_points[1:19] == (None,) * 18
    assert found.calibration_pixels(0.6)[0] == (120, 100)
    assert found.calibration_pixels(0.6)[19] is None


def test_tips_of_darts_close_together_are_kept_apart():
    def tips(apart):
        return len(collect(np.array([[500, 300, 38, 0.9, TIP], [500 + apart, 300, 38, 0.8, TIP]]), 1280).tips)
    assert tips(17) == 2
    assert tips(13) == 1  # more likely two guesses at the same tip


def test_letterbox_keeps_the_aspect_ratio():
    image = np.zeros((720, 1280, 3), np.uint8)
    image[:, :, 2] = 255  # red, in BGR
    blob, scale, offset = letterbox(image, (640, 384))
    assert blob.shape == (1, 3, 384, 640) and blob.dtype == np.float32
    assert scale == 0.5
    assert offset.tolist() == [0, 12]
    assert blob[0, 0, 12:372].min() == 1.0  # red comes first: the model wants RGB
    assert blob[0, 0, :12].max() == pytest.approx(114 / 255)


class FakeSession:
    def __init__(self, output, names=None, shape=(1, 3, 384, 640)):
        self.output = output
        self.metadata = {} if names is None else {"names": repr(dict(enumerate(names))), "kpt_shape": "[1, 3]"}
        self.shape = shape
        self.fed = None

    def get_inputs(self):
        return [SimpleNamespace(name="images", shape=list(self.shape))]

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map=self.metadata)

    def run(self, outputs, feed):
        self.fed = feed
        return [self.output]


def test_finds_keypoints_in_image_pixels(tmp_path):
    # The model sees the 1280x720 image at half size, 12 pixels down.
    session = FakeSession(raw_output([(320, 112, TIP, 0.9), (50, 62, 1, 0.8)]), CLASSES)
    model = OnnxKeypointModel(tmp_path / "keypoints.onnx", session=session)
    assert model.name == "keypoints.onnx"
    assert model.input_size == (640, 384)
    found = model.find(np.zeros((720, 1280, 3), np.uint8))
    assert session.fed["images"].shape == (1, 3, 384, 640)
    assert found.tips == (Keypoint(640, 200, pytest.approx(0.9)),)
    assert found.calibration_points[0] == Keypoint(100, 100, pytest.approx(0.8))


def test_a_model_for_other_classes_is_refused(tmp_path):
    with pytest.raises(ModelError, match="wasn't trained for leagueling darts autoscore"):
        OnnxKeypointModel(tmp_path / "people.onnx", session=FakeSession(raw_output([]), ["person"]))


def test_finding_the_model(tmp_path):
    assert find_model(tmp_path) is None
    (tmp_path / "keypoints.onnx").write_bytes(b"")
    assert find_model(tmp_path) == tmp_path / "keypoints.onnx"
    assert find_model(tmp_path, tmp_path / "other.onnx") == tmp_path / "other.onnx"


def test_keypoints_without_calibration_points():
    found = Keypoints((), (None,) * 20)
    assert found.calibration_pixels(0.1) == [None] * 20
