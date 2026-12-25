import json

import pytest
from conftest import write_recording
from test_calibration import seen

from leagueling_darts_autoscore.dataset import (
    Annotation,
    DatasetError,
    annotations,
    find_recordings,
    label_lines,
    validation_split,
    write_dataset,
)
from leagueling_darts_autoscore.labels import HIDDEN, RecordingLabels

# Detected: throws at frames 3-4 and 6-8, a Takeout at 9-11 (see test_labels).
CHANGES = [("throw", 0.5, 0.75), ("throw", 1.3, 1.6), ("takeout", 2.0, 2.4)]
POINTS = [[x, y - 20] for x, y in seen()]  # all inside a 1280x720 image


def make(tmp_path, name="board3-test", throws=True):
    directory = write_recording(tmp_path / name, changes=CHANGES, size=(1280, 720))
    recording = RecordingLabels(directory)
    recording.put_change({"before": 1, "after": 2, "kind": "takeout"})  # one the engine missed
    recording.put_calibration(0, {"frame": 1, "points": POINTS})
    if throws:
        recording.put_change({"before": 3, "after": 4, "kind": "throw",
                              "throws": [{"segment": 20, "bed": "treble", "tips": [[100, 100], HIDDEN, None]}]})
        recording.put_change({"before": 6, "after": 8, "kind": "throw",
                              "throws": [{"segment": 1, "bed": "double", "tips": [[200, 200], [300, 300], None]}]})
        recording.put_change({"before": 9, "after": 11, "kind": "takeout"})
    return recording


def found(recording):
    return [(a.frame, a.slot, a.tips) for a in annotations(recording)]


def test_every_dart_in_the_board_is_in_the_image(tmp_path):
    recording = make(tmp_path)
    # Camera 2 has no Calibration yet, and camera 3 no images.
    assert found(recording) == [
        (2, 0, ()),
        (4, 0, ((100, 100),)),
        (8, 0, ((100, 100), (200, 200))),
        (11, 0, ()),
    ]
    first = next(annotations(recording))
    assert first.calibration_points == tuple(tuple(p) for p in POINTS)

    recording.put_calibration(1, {"frame": 5, "points": POINTS})  # also applies before its frame
    assert [(f, t) for f, s, t in found(recording) if s == 1] == [(2, ()), (4, ()), (8, ((300, 300),)), (11, ())]


def test_nothing_is_known_until_the_first_takeout(tmp_path):
    recording = make(tmp_path)
    recording.delete_change(1, 2)
    assert [f for f, _, _ in found(recording)] == [11]


def test_a_change_that_isnt_labeled_means_the_board_isnt_known(tmp_path):
    recording = make(tmp_path)
    recording.delete_change(6, 8)
    assert [f for f, _, _ in found(recording)] == [2, 4, 11]


def test_a_camera_is_left_out_while_a_tip_in_it_isnt_labeled(tmp_path):
    recording = make(tmp_path)
    recording.put_calibration(1, {"frame": 1, "points": POINTS})
    recording.put_change({"before": 3, "after": 4, "kind": "throw",
                          "throws": [{"segment": 20, "bed": "treble", "tips": [None, [50, 50], None]}]})
    assert [(f, s) for f, s, _ in found(recording)] == [(2, 0), (2, 1), (4, 1), (8, 1), (11, 0), (11, 1)]


def test_after_a_change_of_scene(tmp_path):
    recording = make(tmp_path)
    recording.put_calibration(1, {"frame": 5, "points": POINTS})
    recording.put_change({"before": 4, "after": 5, "kind": "scene"})
    # The earlier dart may have moved in the image, and camera 1's Calibration
    # from before the change no longer applies; camera 2 was calibrated after it.
    assert [(f, s) for f, s, _ in found(recording)] == [(2, 0), (4, 0), (11, 1)]


def test_label_lines():
    annotation = Annotation(5, 0, ((640.0, 360.0), (5.0, 710.0)), (None, (100.0, 50.0)) + (None,) * 18)
    lines = label_lines(annotation, 1280, 720)
    assert lines[0] == "0 0.500000 0.500000 0.030000 0.053333 0.500000 0.500000 2"
    # Near the edge, the box is cut off at the edge of the image, but the keypoint stays.
    cls, cx, cy, w, h, kx, ky, v = lines[1].split()
    assert cls == "0" and float(cx) - float(w) / 2 == 0 and float(cy) + float(h) / 2 == pytest.approx(1, abs=1e-5)
    assert float(kx) == pytest.approx(5 / 1280, abs=1e-6) and float(ky) == pytest.approx(710 / 720, abs=1e-6)
    assert lines[2].startswith("2 ")  # Calibration point 1 (1/18) is class 2
    assert len(lines) == 3


def test_writes_a_dataset_for_ultralytics(tmp_path):
    make(tmp_path / "recordings", "board3-a")
    make(tmp_path / "recordings", "board4-b")
    recordings = find_recordings([tmp_path / "recordings"])
    assert [r.name for r in recordings] == ["board3-a", "board4-b"]
    out = tmp_path / "dataset"
    summaries = write_dataset(recordings, out, validation_split(["board4-*"]))
    assert [(s.name, s.images) for s in summaries] == [("board3-a", {"train": 4, "val": 0}),
                                                       ("board4-b", {"train": 0, "val": 4})]
    assert summaries[0].tips == 3 and summaries[0].points == 80
    assert sorted(p.name for p in (out / "images" / "train").iterdir())[1] == "board3-a_cam1_000004.jpg"
    label = (out / "labels" / "train" / "board3-a_cam1_000004.txt").read_text().splitlines()
    assert len(label) == 21 and label[0].startswith("0 ")
    yaml = (out / "data.yaml").read_text()
    assert "kpt_shape: [1, 3]\n" in yaml and "flip_idx: [0]\n" in yaml
    assert '  0: "tip"\n  1: "20/1"\n' in yaml and '  20: "5/20"\n' in yaml
    assert json.loads((out / "dataset.json").read_text())["recordings"][1]["images"] == {"train": 0, "val": 4}

    with pytest.raises(DatasetError, match="isn't empty"):
        write_dataset(recordings, out, validation_split([]))


def test_without_val_the_end_of_each_recording_is_for_validation(tmp_path):
    recording = make(tmp_path)
    is_val = validation_split([])
    assert [is_val(recording, f) for f in (2, 4, 8, 11)] == [False, False, False, True]


def test_a_dataset_needs_images_for_both(tmp_path):
    make(tmp_path / "recordings", "board3-a")
    recordings = find_recordings([tmp_path / "recordings"])
    with pytest.raises(DatasetError, match="no images are left for validation"):
        write_dataset(recordings, tmp_path / "one", validation_split(["board9-*"]))
    with pytest.raises(DatasetError, match="none of the labeled images"):
        write_dataset(recordings, tmp_path / "two", validation_split(["board3-*"]))
    with pytest.raises(DatasetError, match="not a Recording"):
        find_recordings([tmp_path / "nowhere"])


def test_the_size_of_the_images_counts_not_the_resolution_asked_for(tmp_path):
    recording = make(tmp_path)
    path = recording.directory / "recording.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "resolution": "1920x1080"}))
    write_dataset([recording.directory], tmp_path / "out", lambda r, frame: frame == 11)
    tip = (tmp_path / "out" / "labels" / "train" / "board3-test_cam1_000004.txt").read_text().splitlines()[0].split()
    assert [float(v) for v in tip[1:3]] == pytest.approx([100 / 1280, 100 / 720], abs=1e-4)
