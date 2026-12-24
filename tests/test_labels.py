import json

import numpy as np
import pytest
from conftest import write_recording
from test_calibration import VIEW, project, seen

from leagueling_darts_autoscore.calibration import CALIBRATION_POINTS
from leagueling_darts_autoscore.change import ChangeKind
from leagueling_darts_autoscore.geometry import position_of
from leagueling_darts_autoscore.labels import (
    HIDDEN,
    CalibrationLabel,
    ChangeLabel,
    LabelError,
    LabelKind,
    Labels,
    RecordingLabels,
    ThrowLabel,
    load,
    read_detected_changes,
    read_frame_index,
    save,
    summary,
)
from leagueling_darts_autoscore.recording import RecordingError
from leagueling_darts_autoscore.score import Bed, Score

T20 = Score(20, Bed.TREBLE)
CHANGES = [("throw", 0.5, 0.75), ("throw", 1.3, 1.6), ("takeout", 2.0, 2.4)]


@pytest.fixture
def directory(tmp_path):
    return write_recording(tmp_path / "board3-test", changes=CHANGES)


def throw(score=T20, tips=((10.5, 20.0), HIDDEN, None)):
    return {"segment": score and score.segment, "bed": score and score.bed.value,
            "tips": [list(t) if isinstance(t, tuple) else t for t in tips]}


def test_detected_changes_are_moved_onto_recorded_frames(directory):
    frames = read_frame_index(directory)
    assert [f.number for f in frames] == list(range(1, 13))
    assert frames[0].present == (True, True, False)
    detected = read_detected_changes(directory, frames)
    # Frames are 0.25 s apart: the nearest at or before t_before, and at or after t_after.
    assert [(d.before, d.after, d.kind) for d in detected] == [
        (3, 4, ChangeKind.THROW), (6, 8, ChangeKind.THROW), (9, 11, ChangeKind.TAKEOUT)]
    assert detected[0].boxes == ((18, 18, 24, 14), (18, 18, 24, 14), None)


def test_a_change_at_the_very_end_is_skipped(tmp_path):
    directory = write_recording(tmp_path / "r", frames=4, changes=[("throw", 0.75, 2.0), ("throw", 0.1, 0.2)])
    detected = read_detected_changes(directory, read_frame_index(directory))
    assert [(d.before, d.after) for d in detected] == [(1, 2)]


def test_labels_round_trip(tmp_path):
    labels = Labels(
        3,
        complete=True,
        calibrations=((CalibrationLabel(5, tuple(seen())),), (), ()),
        changes=(
            ChangeLabel(6, 8, LabelKind.THROW, (ThrowLabel(T20, ((1.5, 2.5), HIDDEN, None)),
                                                ThrowLabel(None, (None, None, None)))),
            ChangeLabel(3, 4, LabelKind.NONE),
        ),
    )
    assert [c.key for c in labels.changes] == [(3, 4), (6, 8)]  # kept in order
    save(tmp_path, labels)
    data = json.loads((tmp_path / "labels.json").read_text())
    assert data["format"] == 1
    assert data["changes"][1]["throws"][0] == {"segment": 20, "bed": "treble", "tips": [[1.5, 2.5], "hidden", None]}
    assert data["changes"][1]["throws"][1] == {"segment": None, "bed": None, "tips": [None, None, None]}
    assert "throws" not in data["changes"][0]
    assert load(tmp_path, 3) == labels
    assert load(tmp_path / "elsewhere", 3) == Labels(3)
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize("change, message", [
    ({"before": 4, "after": 4, "kind": "none"}, "before < after"),
    ({"before": 0, "after": 4, "kind": "none"}, "before < after"),
    ({"before": 3, "after": 4, "kind": "throw"}, "if and only if"),
    ({"before": 3, "after": 4, "kind": "none", "throws": [throw()]}, "if and only if"),
    ({"before": 3, "after": 4, "kind": "dart"}, "kind must be one of"),
    ({"before": 3, "after": 4, "kind": "throw", "throws": [{"segment": 25, "bed": "treble", "tips": [None] * 3}]},
     "not part of segment 25"),
    ({"before": 3, "after": 4, "kind": "throw", "throws": [{"segment": 5, "bed": "triple", "tips": [None] * 3}]},
     "bed must be one of"),
    ({"before": 3, "after": 4, "kind": "throw", "throws": [{"segment": 5, "bed": "treble", "tips": [None]}]},
     "a tip for each of the 3 cameras"),
    ({"before": 3, "after": 4, "kind": "throw", "throws": [{"segment": 5, "bed": "treble",
                                                            "tips": [[1, "2"], None, None]}]}, r"\[x, y\]"),
    ({"before": 3, "after": 4, "kind": "throw", "throws": [{"segment": 5, "bed": "treble",
                                                            "tips": ["gone", None, None]}]}, r"\[x, y\]"),
    ([], "must be a JSON object"),
])
def test_nonsense_changes_are_refused(change, message):
    with pytest.raises(LabelError, match=message):
        ChangeLabel.from_json(change, 3)


def test_nonsense_files_are_refused(tmp_path):
    (tmp_path / "labels.json").write_text("{")
    with pytest.raises(LabelError, match="can't be read"):
        load(tmp_path, 3)
    (tmp_path / "labels.json").write_text(json.dumps({"format": 2}))
    with pytest.raises(LabelError, match="format 1"):
        load(tmp_path, 3)
    twice = {"before": 3, "after": 4, "kind": "none"}
    (tmp_path / "labels.json").write_text(json.dumps({"format": 1, "changes": [twice, twice]}))
    with pytest.raises(LabelError, match="same frames"):
        load(tmp_path, 3)
    (tmp_path / "labels.json").write_text(json.dumps({"format": 1, "calibrations": [[], []]}))
    with pytest.raises(LabelError, match="for 3 cameras"):
        load(tmp_path, 3)


def test_labeling_a_recording(directory):
    recording = RecordingLabels(directory)
    assert recording.slots == 3
    assert recording.progress().to_json() == {"throws": 0, "unfinished": 0, "to_review": 3, "complete": False}

    recording.put_change({"before": 6, "after": 8, "kind": "throw", "throws": [throw(None)]})
    assert recording.progress().to_json() == {"throws": 0, "unfinished": 1, "to_review": 2, "complete": False}
    recording.put_change({"before": 6, "after": 8, "kind": "throw", "throws": [throw()]})  # replaces it
    recording.put_change({"before": 3, "after": 4, "kind": "none"})
    recording.set_complete(True)
    assert recording.progress().to_json() == {"throws": 1, "unfinished": 0, "to_review": 1, "complete": True}

    reopened = RecordingLabels(directory)
    assert reopened.labels == recording.labels
    assert [c.key for c in reopened.labels.changes] == [(3, 4), (6, 8)]

    recording.delete_change(3, 4)
    assert recording.progress().to_review == 2
    assert RecordingLabels(directory).progress().to_review == 2


def test_a_throw_isnt_done_until_every_camera_with_an_image_has_a_tip(directory):
    recording = RecordingLabels(directory)
    recording.put_change({"before": 6, "after": 8, "kind": "throw", "throws": [throw(tips=((1, 2), None, None))]})
    assert recording.progress().unfinished == 1
    recording.put_change({"before": 6, "after": 8, "kind": "throw", "throws": [throw(tips=((1, 2), HIDDEN, None))]})
    assert recording.progress().throws == 1  # camera 3 has no images


def test_labels_must_fit_the_recording(directory):
    recording = RecordingLabels(directory)
    with pytest.raises(LabelError, match="no frame 13"):
        recording.put_change({"before": 12, "after": 13, "kind": "none"})
    with pytest.raises(LabelError, match="camera 3 has no image"):
        recording.put_change({"before": 6, "after": 8, "kind": "throw", "throws": [throw(tips=(None, None, (1, 1)))]})
    with pytest.raises(LabelError, match="camera 3 has no image"):
        recording.put_calibration(2, {"frame": 1, "points": [None] * 20})
    with pytest.raises(LabelError, match="numbered 1 to 3"):
        recording.put_calibration(3, {"frame": 1, "points": [None] * 20})
    with pytest.raises(LabelError, match="at least 4"):
        recording.put_calibration(0, {"frame": 1, "points": [[1, 1]] + [None] * 19})
    assert not (directory / "labels.json").exists()


def test_calibration_suggests_scores_and_finds_the_tip_in_other_cameras(directory):
    recording = RecordingLabels(directory)
    other_view = VIEW @ np.array([[0.9, 0.1, 5], [-0.1, 0.9, 0], [0, 0, 1]])
    recording.put_calibration(0, {"frame": 2, "points": [list(p) for p in seen()]})
    recording.put_calibration(1, {"frame": 1, "points": [list(p) for p in seen(other_view)]})

    tip = project(VIEW, position_of(T20))
    located = recording.locate(8, 0, *tip)
    assert located["position"] == pytest.approx(list(position_of(T20)), abs=0.1)
    assert located["score"] == {"segment": 20, "bed": "treble"}
    assert located["cameras"][0] == pytest.approx(list(tip), abs=0.1)
    assert located["cameras"][1] == pytest.approx(list(project(other_view, position_of(T20))), abs=0.1)
    assert located["cameras"][2] is None  # no images, so no Calibration either

    nowhere = RecordingLabels(directory)
    nowhere.delete_calibration(0, 2)
    # Without a Calibration of its own camera, a tip can't be placed on the board at all.
    assert nowhere.locate(8, 0, *tip) == {"position": None, "score": None, "cameras": [None, None, None]}


def test_the_calibration_used_is_the_latest_from_before_the_frame(directory):
    recording = RecordingLabels(directory)
    moved = VIEW @ np.array([[1, 0, 30], [0, 1, 0], [0, 0, 1]])
    recording.put_calibration(0, {"frame": 4, "points": [list(p) for p in seen()]})
    recording.put_calibration(0, {"frame": 9, "points": [list(p) for p in seen(moved)]})
    centre = project(VIEW, (0, 0))
    assert recording.calibration_at(0, 2).to_board(*centre) == pytest.approx((0, 0), abs=1e-3)  # the first
    assert recording.calibration_at(0, 8).to_board(*centre) == pytest.approx((0, 0), abs=1e-3)
    assert recording.calibration_at(0, 9).to_board(*centre) == pytest.approx((-30, 0), abs=1e-3)
    assert recording.calibration_at(1, 9) is None


def test_state_shows_every_change_and_the_darts_already_in_the_board(directory):
    recording = RecordingLabels(directory)
    recording.put_calibration(0, {"frame": 1, "points": [list(p) for p in seen()]})
    tip = list(project(VIEW, position_of(T20)))
    near = list(project(VIEW, (position_of(T20).x + 3, position_of(T20).y)))
    recording.put_change({"before": 3, "after": 4, "kind": "throw", "throws": [
        {"segment": 20, "bed": "treble", "tips": [tip, HIDDEN, None]}]})
    recording.put_change({"before": 6, "after": 8, "kind": "throw", "throws": [
        {"segment": 1, "bed": "treble", "tips": [near, None, None]}]})
    recording.put_change({"before": 11, "after": 12, "kind": "throw", "throws": [throw(None, (None,) * 3)]})

    state = recording.state()
    assert [(i["before"], i["after"]) for i in state["items"]] == [(3, 4), (6, 8), (9, 11), (11, 12)]
    first, second, takeout, last = state["items"]
    assert first["detected"]["kind"] == "throw" and last["detected"] is None
    assert takeout["label"] is None

    labeled = first["label"]["throws"][0]
    assert labeled["done"]
    assert labeled["cameras"][0]["score"] == {"segment": 20, "bed": "treble"}
    assert labeled["cameras"][1] is None and labeled["spread"] == 0
    assert labeled["suggested"] == {"segment": 20, "bed": "treble"}
    assert labeled["expected"][0] == pytest.approx(tip, abs=0.1)
    assert labeled["expected"][1:] == [None, None]  # camera 2 has no Calibration, camera 3 no images
    assert not second["label"]["throws"][0]["done"]  # camera 2 has no tip yet

    assert first["on_board"] == []
    assert [d["segment"] for d in second["on_board"]] == [20]
    assert [d["segment"] for d in takeout["on_board"]] == [20, 1]
    assert last["on_board"] == []  # the engine's Takeout counts until it's labeled otherwise

    recording.put_change({"before": 9, "after": 11, "kind": "none"})
    assert [d["segment"] for d in recording.state()["items"][3]["on_board"]] == [20, 1]

    calibration = state["calibrations"][0][0]
    assert calibration["problem"] is None and len(calibration["matrix"]) == 3
    assert max(calibration["residuals"]) < 0.01
    assert state["progress"] == {"throws": 1, "unfinished": 2, "to_review": 1, "complete": False}


def test_a_calibration_without_enough_points_can_be_kept_for_later(directory):
    recording = RecordingLabels(directory)
    recording.put_calibration(0, {"frame": 1, "points": [None] * 20})
    calibration = recording.state()["calibrations"][0][0]
    assert calibration["matrix"] is None and "at least 4" in calibration["problem"]
    assert recording.calibration_at(0, 1) is None


def test_summary(tmp_path):
    write_recording(tmp_path / "board3-a", changes=CHANGES)
    second = write_recording(tmp_path / "board3-b", changes=CHANGES[:1])
    RecordingLabels(second).put_change({"before": 3, "after": 4, "kind": "throw", "throws": [throw()]})
    assert [(name, p.throws, p.to_review) for name, p in summary(tmp_path)] == [
        ("board3-a", 0, 3), ("board3-b", 1, 0)]
    assert [name for name, _ in summary(second)] == ["board3-b"]


def test_broken_recordings(tmp_path):
    directory = write_recording(tmp_path / "r")
    (directory / "frames.jsonl").write_text("{nonsense\n")
    with pytest.raises(RecordingError, match="frames.jsonl"):
        RecordingLabels(directory)
    with pytest.raises(RecordingError):
        RecordingLabels(tmp_path / "missing")


def test_every_calibration_point_has_a_place_in_the_file():
    assert len(CalibrationLabel(1, (None,) * len(CALIBRATION_POINTS)).to_json()["points"]) == 20
