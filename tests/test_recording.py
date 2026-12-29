import io
import json
import tarfile
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from conftest import BOARD, write_recording

from leagueling_darts_autoscore.camera import Frame, FrameSet
from leagueling_darts_autoscore.change import CameraChange, Change, ChangeDetector, ChangeKind, DetectorConfig
from leagueling_darts_autoscore.labels import read_detected_changes, read_frame_index
from leagueling_darts_autoscore.recording import (
    Recorder,
    RecordingError,
    RecordingTar,
    delete,
    find,
    finish_interrupted,
    left_behind,
    list_recordings,
    read_frames,
    read_info,
)

EPOCH = datetime(2026, 12, 20, 20, 0, tzinfo=UTC)


def frame_set(t, slots=(True, True, False), value=None):
    shade = int(t * 10) % 256 if value is None else value
    frames = tuple(
        Frame(np.full((48, 64, 3), shade, np.uint8), 1000 + t - 0.01, int(t * 10) + 1) if present else None
        for present in slots
    )
    return FrameSet(EPOCH + timedelta(seconds=t), 1000 + t, frames)


def record(root, seconds=3.0, name="board1-test", **kwargs):
    kwargs.setdefault("max_queued", 1000)  # frames are offered much faster than real time
    recorder = Recorder(root, name, {"board_id": BOARD, "cameras": ["a", "b", ""]}, 3, **kwargs)
    for i in range(int(seconds * 10)):
        recorder.offer(frame_set(i / 10))
    return recorder


def test_keeps_about_four_frames_a_second(tmp_path):
    status = record(tmp_path, seconds=3).stop()
    assert 11 <= status.frames <= 13
    assert status.dropped == 0
    assert status.stopped and status.stop_reason == "stopped"
    directory = tmp_path / "board1-test"
    assert len(list((directory / "cam1").iterdir())) == status.frames
    assert len(list((directory / "cam3").iterdir())) == 0

    lines = [json.loads(line) for line in (directory / "frames.jsonl").read_text().splitlines()]
    assert [line["frame"] for line in lines] == list(range(1, status.frames + 1))
    assert lines[0]["t"] == 0
    assert lines[1]["t"] == pytest.approx(0.3)
    assert lines[0]["cameras"] == [-0.01, -0.01, None]
    assert lines[0]["time"] == "2026-12-20T20:00:00.000Z"

    metadata = json.loads((directory / "recording.json").read_text())
    assert metadata["format"] == 1
    assert metadata["board_id"] == BOARD
    assert metadata["fps"] == 4.0
    assert metadata["frames"] == status.frames
    assert metadata["stopped"] is not None
    assert metadata["bytes"] == status.bytes > 0


def test_replays_what_was_recorded(tmp_path):
    record(tmp_path, seconds=2).stop()
    frames = list(read_frames(tmp_path / "board1-test"))
    assert len(frames) >= 8
    first, second = frames[0], frames[1]
    assert first.at == 0 and second.at == pytest.approx(0.3)
    assert first.time == EPOCH
    assert first.frames[2] is None
    assert first.frames[0].image.shape == (48, 64, 3)
    assert first.frames[0].captured_at == -0.01
    assert abs(int(second.frames[0].image.mean()) - 3) <= 1  # JPEG is close, not exact


def test_records_changes(tmp_path):
    recorder = record(tmp_path, seconds=1)
    change = Change(
        ChangeKind.THROW, EPOCH, EPOCH + timedelta(seconds=0.5), frame_set(0.2), frame_set(0.7),
        (CameraChange(0.002, 0.003, (1, 2, 3, 4)), CameraChange(0.0, 0.0, None), None),
    )
    recorder.add_change(change)
    recorder.stop()
    line = json.loads((tmp_path / "board1-test" / "changes.jsonl").read_text())
    assert line == {
        "kind": "throw",
        "started": "2026-12-20T20:00:00.000Z",
        "settled": "2026-12-20T20:00:00.500Z",
        "t_before": 0.2,
        "t_after": 0.7,
        "cameras": [{"changed": 0.002, "motion": 0.003, "box": [1, 2, 3, 4]},
                    {"changed": 0.0, "motion": 0.0, "box": None}, None],
    }


def test_drops_frames_rather_than_falling_behind(tmp_path):
    status = record(tmp_path, seconds=3, max_queued=0).stop()
    assert status.frames == 0
    assert 11 <= status.dropped <= 13


def test_stops_when_the_disk_is_almost_full(tmp_path):
    with pytest.raises(RecordingError, match="disk space"):
        Recorder(tmp_path, "x", {}, 3, min_free_bytes=1 << 62)


def test_names_are_checked(tmp_path):
    for bad in ["../evil", "", ".hidden", "a/b", "x.tmp"]:
        with pytest.raises(RecordingError):
            Recorder(tmp_path, bad, {}, 3)
    Recorder(tmp_path, "same", {}, 3).stop()
    with pytest.raises(RecordingError, match="already exists"):
        Recorder(tmp_path, "same", {}, 3)


def test_list_find_delete(tmp_path):
    record(tmp_path, name="first", seconds=0.5).stop()
    record(tmp_path, name="second", seconds=0.5).stop()
    (tmp_path / "not-a-recording").mkdir()
    names = {r.name for r in list_recordings(tmp_path)}
    assert names == {"first", "second"}
    assert list_recordings(tmp_path / "missing") == []
    assert find(tmp_path, "first") == tmp_path / "first"
    with pytest.raises(RecordingError):
        find(tmp_path, "../first")
    delete(tmp_path, "first")
    assert [r.name for r in list_recordings(tmp_path)] == ["second"]
    with pytest.raises(RecordingError):
        delete(tmp_path, "not-a-recording")


def test_interrupted_recording_is_listed_as_incomplete(tmp_path):
    recorder = record(tmp_path, seconds=1)
    info = read_info(tmp_path / "board1-test")
    assert not info.complete
    assert info.to_json()["complete"] is False
    recorder.stop()
    assert read_info(tmp_path / "board1-test").complete


def test_tar_contains_the_whole_recording(tmp_path):
    status = record(tmp_path, seconds=1).stop()
    out = io.BytesIO()
    tar_file = RecordingTar(tmp_path / "board1-test")
    tar_file.write(out)
    assert tar_file.size == len(out.getvalue())
    with tarfile.open(fileobj=io.BytesIO(out.getvalue())) as tar:
        names = tar.getnames()
    assert "board1-test/recording.json" in names
    assert "board1-test/frames.jsonl" in names
    assert "board1-test/changes.jsonl" in names
    assert sum(n.startswith("board1-test/cam1/") for n in names) == status.frames


def test_stops_when_the_disk_fills_up_while_recording(tmp_path):
    recorder = Recorder(tmp_path, "full", {}, 3, max_queued=1000)
    recorder._min_free = 1 << 62  # the disk "fills up" once it has started
    for i in range(200):
        recorder.offer(frame_set(i / 10))
    status = recorder.stop()
    assert status.stop_reason == "disk almost full"
    assert status.frames == 20
    assert json.loads((tmp_path / "full" / "recording.json").read_text())["stop_reason"] == "disk almost full"


def test_a_tar_isnt_finished_if_a_file_went_missing(tmp_path):
    directory = write_recording(tmp_path / "board1-test")
    tar = RecordingTar(directory)
    (directory / "cam1" / "000005.jpg").unlink()
    out = io.BytesIO()
    with pytest.raises(OSError):
        tar.write(out)
    assert len(out.getvalue()) < tar.size


def test_numbering_can_go_on_from_another_recording(tmp_path):
    first = record(tmp_path, name="first", seconds=1)
    first.stop()
    second = record(tmp_path, name="second", seconds=1, first_frame=first.next_frame)
    second.stop()
    numbers = [[f.frames[0].number for f in read_frames(tmp_path / n)] for n in ("first", "second")]
    assert numbers[0][0] == 1 and numbers[1][0] == numbers[0][-1] + 1
    assert read_info(tmp_path / "second").metadata["frames"] == len(numbers[1])


def interrupt(directory):
    path = directory / "recording.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "stopped": None}))


def test_an_interrupted_recording_is_finished(tmp_path):
    directory = tmp_path / "rec"
    write_recording(directory, changes=[("throw", 1.25, 1.75), ("throw", 2.0, 4.0)])  # frame 12 is at 2.75
    interrupt(directory)
    assert left_behind(tmp_path) == (["rec"], [])
    # What a power cut does to what was written last:
    (directory / "cam2" / "000009.jpg").write_bytes(b"")
    image = directory / "cam1" / "000011.jpg"
    image.write_bytes(image.read_bytes()[:-20])
    (directory / "cam1" / "000012.jpg").unlink()
    with open(directory / "frames.jsonl", "ab") as f:
        f.write(b'{"frame": 13, "t": 3.0, "ti' + bytes(50))
    with open(directory / "changes.jsonl", "ab") as f:
        f.write(b'{"kind"')

    assert finish_interrupted(directory, lambda: True) is False
    assert not read_info(directory).complete
    assert finish_interrupted(directory) is True
    info = read_info(directory)
    lines = [json.loads(line) for line in (directory / "frames.jsonl").read_text().splitlines()]
    assert [line["frame"] for line in lines] == [1, 2, 3, 4, 5, 6, 7, 8, 10]
    assert info.metadata["stopped"] == lines[-1]["time"]
    assert info.metadata["frames"] == 9 and info.metadata["stop_reason"] == "interrupted"
    assert len(list(read_frames(directory))) == 9
    changes = [json.loads(line) for line in (directory / "changes.jsonl").read_text().splitlines()]
    assert [c["t_after"] for c in changes] == [1.75]  # how the other one ended wasn't recorded
    assert left_behind(tmp_path) == ([], [])


def test_an_interrupted_recording_can_be_empty(tmp_path):
    directory = tmp_path / "rec"
    write_recording(directory, frames=0)
    interrupt(directory)
    (directory / "frames.jsonl").unlink()
    finish_interrupted(directory)
    info = read_info(directory)
    assert info.complete and info.metadata["frames"] == 0 and list(read_frames(directory)) == []


def test_a_recording_in_progress_isnt_finished(tmp_path):
    recorder = record(tmp_path, seconds=1)
    with pytest.raises(RecordingError, match="still being recorded"):
        finish_interrupted(tmp_path / "board1-test")
    assert recorder.stop().frames == 4 and read_info(tmp_path / "board1-test").metadata["stop_reason"] == "stopped"


def test_unchanged_frames_can_be_left_out(tmp_path):
    recorder = Recorder(tmp_path, "idle", {"cameras": ["a", "b", ""]}, 3, max_queued=10_000,
                        skip_unchanged=DetectorConfig())
    for i in range(1500):  # 150 seconds in which nothing happens
        recorder.offer(frame_set(i / 10, value=100))
    status = recorder.stop()
    info = read_info(tmp_path / "idle")
    lines = [json.loads(line) for line in (tmp_path / "idle" / "frames.jsonl").read_text().splitlines()]
    times = [line["t"] for line in lines]
    assert times[:4] == pytest.approx([0, 0.3, 0.5, 0.8], abs=0.11)
    assert times[4:-2] == pytest.approx([60.8, 120.8], abs=0.6)
    assert len(times) == 8 and times[-1] == pytest.approx(149.8, abs=0.2)
    # The last frame is there, so numbering goes on from it in the next Recording.
    assert lines[-1]["frame"] == recorder.next_frame - 1 == status.frames + status.skipped
    assert info.metadata["skipped"] == status.skipped and info.metadata["dropped"] == 0
    assert len(list((tmp_path / "idle").glob("cam1/*.jpg"))) == info.metadata["frames"] == 8


def test_leaving_out_unchanged_frames_keeps_those_around_changes(tmp_path):
    from test_change import board, noisy, with_dart, with_hand

    empty = board(1)
    one = with_dart(empty)
    two = with_dart(one, x=250, y=300)

    def shown(t):
        for until, image in ((8, empty), (15, one), (24, two), (26, with_hand(two))):
            if t < until:
                return image
        return empty

    recorders = [Recorder(tmp_path, name, {"cameras": ["a"]}, 1, max_queued=10_000, skip_unchanged=skip)
                 for name, skip in (("all", None), ("some", DetectorConfig()))]
    detector = ChangeDetector(1)
    for i in range(340):
        t = i / 10
        frames = FrameSet(EPOCH + timedelta(seconds=t), t, (Frame(noisy(shown(t), t), t, i + 1),))
        change = detector.feed(frames)
        for recorder in recorders:
            recorder.offer(frames)
            if change is not None:
                recorder.add_change(change)
    everything, some = (r.stop() for r in recorders)
    assert some.frames < everything.frames / 2 and some.frames + some.skipped == everything.frames

    found = [read_detected_changes(tmp_path / n, read_frame_index(tmp_path / n)) for n in ("all", "some")]
    assert [c.kind for c in found[0]] == ["throw", "throw", "takeout"]
    assert found[0] == found[1]  # the same frames before and after each change

    replayed = []
    for name in ("all", "some"):
        detector = ChangeDetector(1)
        replayed.append([c.kind for f in read_frames(tmp_path / name) if (c := detector.feed(f))])
    assert replayed[0] == replayed[1] == [c.kind for c in found[0]]
