import json
import time

import pytest
from conftest import write_recording
from test_calibration import seen

from leagueling_darts_autoscore.change import ChangeDetector
from leagueling_darts_autoscore.cli import main
from leagueling_darts_autoscore.compaction import Cancelled, Compactor, _keep_of, compact
from leagueling_darts_autoscore.labels import LabelError, RecordingLabels, read_detected_changes, read_frame_index
from leagueling_darts_autoscore.recording import RecordingError, read_frames

# 30 frames, 0.25 s apart; camera 1 shows a dart from frame 15 on. So there
# are two runs of frames that are the same: 1-14 and 15-30.
EXPECTED = [1, 5, 10, 14, 15, 20, 25, 30]


@pytest.fixture
def directory(tmp_path):
    return write_recording(tmp_path / "board3-test", frames=30, dart_from=15, changes=[("throw", 3.3, 3.5)])


def numbers(directory):
    return [json.loads(line)["frame"] for line in (directory / "frames.jsonl").read_text().splitlines()]


def jpegs(directory, slot):
    return sorted(int(p.stem) for p in (directory / f"cam{slot}").glob("*.jpg"))


def test_keeps_the_first_and_last_of_each_run_and_some_between(directory):
    lines = {json.loads(line)["frame"]: line for line in (directory / "frames.jsonl").read_text().splitlines()}
    result = compact(directory)
    assert (result.frames, result.kept, result.removed) == (30, 8, 22)
    assert result.bytes_freed > 0
    assert numbers(directory) == EXPECTED
    assert jpegs(directory, 1) == jpegs(directory, 2) == EXPECTED
    assert jpegs(directory, 3) == []
    # The frames that are kept are untouched, numbers included.
    assert (directory / "frames.jsonl").read_text().splitlines() == [lines[n] for n in EXPECTED]
    metadata = json.loads((directory / "recording.json").read_text())
    assert metadata["frames"] == 8
    assert metadata["compacted"]["keep"] == 4 and metadata["compacted"]["removed"] == 22
    assert metadata["bytes"] == sum(p.stat().st_size for p in directory.rglob("*.jpg"))
    assert list(directory.glob("*.tmp")) == []


def test_sensor_noise_doesnt_count_as_a_difference(tmp_path):
    directory = write_recording(tmp_path / "noisy", frames=30, dart_from=15, noise=6)
    assert compact(directory).kept == 8


def test_keep(directory):
    assert _keep_of([1, 2, 3], 4) == [1, 2, 3]
    assert _keep_of(list(range(1, 15)), 4) == [1, 5, 10, 14]
    assert _keep_of(list(range(1, 15)), 2) == [1, 14]
    compact(directory, keep=2)
    assert numbers(directory) == [1, 14, 15, 30]
    with pytest.raises(ValueError, match="at least 2"):
        compact(directory, keep=1)


def test_labels_stay_valid(directory):
    recording = RecordingLabels(directory)
    recording.put_calibration(0, {"frame": 8, "points": [list(p) for p in seen()]})
    recording.put_change({"before": 14, "after": 15, "kind": "throw",
                          "throws": [{"segment": 20, "bed": "treble", "tips": [[30, 25], [1, 1], None]}]})
    recording.put_change({"before": 21, "after": 23, "kind": "none"})
    before = recording.labels

    compact(directory)
    assert numbers(directory) == sorted({*EXPECTED, 8, 21, 23})
    after = RecordingLabels(directory)
    assert after.labels == before
    assert after.progress().throws == 1
    assert after.calibration_at(0, 15) is not None
    assert after.info()["compacted"] and after.info()["frames"]["numbers"] == numbers(directory)
    with pytest.raises(LabelError, match="no frame 3"):
        after.put_change({"before": 3, "after": 4, "kind": "none"})


def test_detected_changes_stay_on_the_same_frames(tmp_path):
    # A change detected in the middle of a run: its frames are kept too.
    directory = write_recording(tmp_path / "r", frames=30, dart_from=15,
                                changes=[("throw", 3.3, 3.5), ("takeout", 1.6, 2.1)])
    detected = [d.key for d in read_detected_changes(directory, read_frame_index(directory))]
    assert detected == [(14, 15), (7, 10)]
    compact(directory)
    assert {7, 10} <= set(numbers(directory))
    assert [d.key for d in read_detected_changes(directory, read_frame_index(directory))] == detected


def test_replaying_finds_the_same_changes(directory):
    def changes():
        detector = ChangeDetector(3)
        found = [detector.feed(frames) for frames in read_frames(directory)]
        return [(c.kind, c.before.at) for c in found if c is not None]

    original = changes()
    assert len(original) == 1
    compact(directory)
    assert changes() == original


def test_dry_run_changes_nothing(directory):
    before = sorted(p.name for p in directory.rglob("*"))
    result = compact(directory, dry_run=True)
    assert result.kept == 8
    assert sorted(p.name for p in directory.rglob("*")) == before
    assert compact(directory).bytes_freed == result.bytes_freed


def test_compacting_again_removes_nothing_but_leftovers(directory):
    compact(directory)
    leftover = directory / "cam1" / "000003.jpg"  # as if a previous compaction was interrupted
    leftover.write_bytes(b"x")
    result = compact(directory)
    assert result.removed == 0 and result.bytes_freed == 1
    assert not leftover.exists()
    assert json.loads((directory / "recording.json").read_text())["compacted"]["removed"] == 22


def test_a_recording_in_progress_is_never_touched(directory):
    metadata = json.loads((directory / "recording.json").read_text())
    (directory / "recording.json").write_text(json.dumps({**metadata, "stopped": None}))
    with pytest.raises(RecordingError, match="still being recorded"):
        compact(directory)
    assert len(numbers(directory)) == 30
    assert compact(directory, force=True).kept == 8


def test_command(tmp_path, capsys, directory):
    other = write_recording(tmp_path / "board3-other", frames=10)
    metadata = json.loads((other / "recording.json").read_text())
    (other / "recording.json").write_text(json.dumps({**metadata, "stopped": None, "started": "2026-12-21T00:00:00Z"}))

    main(["compact", "--dry-run", str(directory)])
    assert capsys.readouterr().out.startswith("board3-test: would keep 8 of 30 frames")
    assert len(numbers(directory)) == 30

    with pytest.raises(SystemExit) as exit:
        main(["compact", str(tmp_path)])
    assert exit.value.code == 1
    out, err = capsys.readouterr()
    assert "board3-test: kept 8 of 30 frames" in out
    assert "board3-other: skipped" in err and "--force" in err
    assert len(numbers(other)) == 10

    with pytest.raises(SystemExit, match="at least 2"):
        main(["compact", "--keep", "1", str(directory)])


def test_cancelling_changes_nothing(directory):
    with pytest.raises(Cancelled):
        compact(directory, cancelled=lambda: True)
    assert len(numbers(directory)) == 30 and len(jpegs(directory, 1)) == 30


def test_compactor(directory, caplog):
    compactor = Compactor(directory.parent)
    try:
        compactor.submit("missing")  # logged, and doesn't stop the next one
        compactor.submit(directory.name)
        deadline = time.monotonic() + 5
        while compactor.busy() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert compactor.busy() == []
    finally:
        compactor.stop()
    assert numbers(directory) == EXPECTED
    assert "could not compact missing" in caplog.text
