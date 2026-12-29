import gc
import json
import threading
import time
import weakref
from dataclasses import replace
from datetime import datetime

import cv2
import pytest
from conftest import wait_for, write_recording
from drawn_board import camera, draw
from test_calibration import seen
from test_calibrator import FakeModel
from test_change import with_dart, with_hand

from leagueling_darts_autoscore import compaction
from leagueling_darts_autoscore import engine as engine_module
from leagueling_darts_autoscore.calibration import CalibrationError
from leagueling_darts_autoscore.change import ChangeKind
from leagueling_darts_autoscore.engine import EngineError, NotFound
from leagueling_darts_autoscore.geometry import position_of
from leagueling_darts_autoscore.recording import Recorder, RecordingError, read_frames
from leagueling_darts_autoscore.score import Bed, Score
from leagueling_darts_autoscore.settings import Settings, SettingsError, load
from leagueling_darts_autoscore.training import calibration_error


def show(engine, transform):
    for device in ("cam-a", "cam-b"):
        camera = engine.fake_cameras.by_device(device)
        with camera.lock:
            camera.image = transform(camera.image)


def test_status(engine):
    status = wait_for(lambda: (s := engine.status())["detector"]["processing_fps"] and s)
    assert status["board_number"] == 5
    assert [c["state"] for c in status["cameras"]] == ["running", "running", "unassigned"]
    assert status["cameras_running"] == 2
    assert status["cameras"][0]["device"] == "cam-a"
    assert status["detector"]["state"] == "still"
    assert 5 < status["detector"]["processing_fps"] < 15
    assert status["changes"] == []
    assert status["recording"] is None
    assert status["disk_free"] > 0


def test_detects_throws_and_takeouts(engine):
    seen = []
    engine.on_change(seen.append)
    time.sleep(0.3)
    originals = {d: engine.fake_cameras.by_device(d).image for d in ("cam-a", "cam-b")}
    show(engine, with_dart)
    wait_for(lambda: seen)
    assert seen[0].kind == ChangeKind.THROW

    show(engine, with_hand)
    time.sleep(0.5)
    for device, image in originals.items():
        engine.fake_cameras.by_device(device).image = image
    wait_for(lambda: len(seen) == 2)
    assert seen[1].kind == ChangeKind.TAKEOUT
    changes = engine.status()["changes"]
    assert [c["kind"] for c in changes] == ["takeout", "throw"]
    assert changes[1]["cameras"][0]["box"] is not None
    assert changes[1]["cameras"][2] is None


def test_settings_are_saved_and_only_changed_cameras_reopened(engine, tmp_path):
    a = engine.fake_cameras.by_device("cam-a")
    b = engine.fake_cameras.by_device("cam-b")
    new = Settings(board_number=6, cameras=("cam-a", "cam-c", "cam-d"))
    engine.update_settings(new)
    assert engine.settings == new
    assert load(tmp_path / "data" / "settings.toml") == new
    assert not a.closed
    assert b.closed
    assert [c["device"] for c in engine.status()["cameras"]] == ["cam-a", "cam-c", "cam-d"]

    engine.update_settings(Settings(board_number=6, resolution=(640, 480), cameras=new.cameras))
    assert a.closed  # a new resolution reopens every camera
    assert engine.fake_cameras.by_device("cam-a").resolution == (640, 480)


def test_cameras_are_closed_before_their_device_is_reopened(engine, monkeypatch):
    make = engine._camera_factory

    def exclusive(device, resolution):
        assert all(c.closed for c in engine.fake_cameras.made if c.device == device), f"{device} is busy"
        return make(device, resolution)

    monkeypatch.setattr(engine, "_camera_factory", exclusive)
    engine.update_settings(Settings(board_number=5, cameras=("cam-b", "cam-a", "")))  # swapped
    engine.update_settings(Settings(board_number=5, resolution=(640, 480), cameras=("cam-b", "cam-a", "")))
    assert [c["device"] for c in engine.status()["cameras"]] == ["cam-b", "cam-a", ""]
    assert engine.status()["cameras_running"] == 2


def test_recording(engine):
    time.sleep(0.3)
    name = engine.start_recording()
    assert name.startswith("board5-")
    with pytest.raises(EngineError, match="already recording"):
        engine.start_recording()
    show(engine, with_dart)
    time.sleep(1.5)
    status = engine.status()["recording"]
    assert status["name"] == name and status["frames"] >= 4

    with pytest.raises(EngineError, match="stop the Recording"):
        engine.update_settings(Settings(board_number=5, cameras=("cam-a", "", "")))
    with pytest.raises(EngineError, match="stop the Recording"):
        engine.update_settings(Settings(board_number=7, cameras=("cam-a", "cam-b", "")))
    with pytest.raises(EngineError, match="stop the Recording"):
        engine.delete_recording(name)
    engine.update_settings(Settings(board_number=5, scorekeeper_url="http://10.0.0.9/x",
                                    cameras=("cam-a", "cam-b", "")))

    info = engine.stop_recording()
    assert info.name == name and info.complete
    assert 5 <= info.metadata["frames"] <= 8
    assert info.metadata["board_number"] == 5
    assert info.metadata["cameras"] == ["cam-a", "cam-b", ""]
    assert engine.status()["recording"] is None
    with pytest.raises(EngineError, match="not recording"):
        engine.stop_recording()

    wait_for(lambda: not engine.compacting())
    directory = engine.recording_path(name)
    assert json.loads((directory / "recording.json").read_text())["compacted"]["keep"] == 4
    assert (directory / "changes.jsonl").read_text().count('"kind": "throw"') == 1
    frames = list(read_frames(directory))
    assert frames[0].frames[2] is None and frames[0].frames[0] is not None

    engine.delete_recording(name)
    assert engine.recordings() == []
    with pytest.raises(EngineError):
        engine.recording_path(name)


def test_cannot_record_without_cameras(tmp_path):
    from leagueling_darts_autoscore.engine import Engine

    engine = Engine(Settings(), tmp_path)
    engine.start()
    try:
        with pytest.raises(EngineError, match="no cameras"):
            engine.start_recording()
    finally:
        engine.stop()


def test_stopping_the_engine_finishes_the_recording(engine):
    time.sleep(0.3)
    name = engine.start_recording()
    time.sleep(0.6)
    engine.stop()
    info = next(i for i in engine.recordings() if i.name == name)
    assert info.complete
    assert info.metadata["stop_reason"] == "leagueling darts autoscore stopped"
    assert all(c.closed for c in engine.fake_cameras.made)


def record(engine, seconds=1.0):
    name = engine.start_recording()
    time.sleep(seconds)
    engine.stop_recording()
    return name


def metadata(engine, name):
    return next(i for i in engine.recordings() if i.name == name).metadata


def test_compacting_can_be_switched_off_and_done_on_request(engine):
    engine.update_settings(Settings(board_number=5, cameras=("cam-a", "cam-b", ""), compact_recordings=False))
    time.sleep(0.3)
    name = record(engine, 1.5)
    assert engine.compacting() == []
    assert "compacted" not in metadata(engine, name)
    frames = metadata(engine, name)["frames"]
    assert frames >= 5

    engine.compact_recording(name)
    wait_for(lambda: not engine.compacting())
    assert metadata(engine, name)["compacted"]["removed"] == frames - 4  # nothing changed on the board
    with pytest.raises(NotFound):
        engine.compact_recording("board5-nope")


def test_an_interrupted_recording_can_be_compacted_but_not_one_in_progress(engine):
    engine.update_settings(Settings(board_number=5, cameras=("cam-a", "cam-b", ""), compact_recordings=False))
    time.sleep(0.3)
    name = record(engine, 1.5)
    path = engine.recording_path(name) / "recording.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "stopped": None}))
    engine.compact_recording(name)
    wait_for(lambda: not engine.compacting())
    assert "compacted" in metadata(engine, name)

    current = engine.start_recording()
    with pytest.raises(EngineError, match="stop the Recording before compacting"):
        engine.compact_recording(current)


def test_a_recording_being_compacted_cant_be_downloaded_or_deleted(engine, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(compaction, "compact", lambda *args, **kwargs: release.wait(5))
    time.sleep(0.3)
    name = record(engine, 0.5)
    assert engine.compacting() == [name]
    assert engine.status()["compacting"] == [name]
    with pytest.raises(EngineError, match="being compacted"):
        engine.recording_path(name)
    with pytest.raises(EngineError, match="being compacted"):
        engine.delete_recording(name)
    release.set()
    wait_for(lambda: not engine.compacting())
    engine.delete_recording(name)


def test_stopping_the_engine_stops_compacting(engine, monkeypatch):
    started = threading.Event()

    def slow(directory, *args, cancelled, **kwargs):
        started.set()
        while not cancelled():
            time.sleep(0.01)
        raise compaction.Cancelled(directory.name)

    monkeypatch.setattr(compaction, "compact", slow)
    time.sleep(0.3)
    record(engine, 0.5)
    assert started.wait(5)
    began = time.monotonic()
    engine.stop()
    assert time.monotonic() - began < 2


# Calibration

HALF = [(x / 2, y / 2) for x, y in seen()]  # a view of the board that fits in the fake cameras' 640x480


@pytest.fixture
def calibrating_engine(tmp_path):
    from conftest import FakeCameras

    from leagueling_darts_autoscore.engine import Engine

    model = FakeModel(HALF)
    engine = Engine(Settings(board_number=5, cameras=("cam-a", "cam-b", ""), record_automatically=False),
                    tmp_path / "data", tmp_path / "data" / "settings.toml",
                    camera_factory=FakeCameras(), model_loader=lambda: model)
    engine.fake_cameras = engine._camera_factory
    engine.model = model
    engine.start()
    yield engine
    engine.stop()


def test_cameras_are_calibrated_automatically_when_they_start(calibrating_engine):
    engine = calibrating_engine
    wait_for(lambda: engine.calibration(0) and engine.calibration(1))
    assert engine.calibration(2) is None
    status = engine.status()
    assert status["calibration"] == {"automatic": True, "model": "fake.onnx", "model_problem": None, "busy": False}
    current = status["cameras"][0]["calibration"]["current"]
    assert current["source"] == "automatic" and current["size"] == [640, 480] and current["device"] == "cam-a"
    assert status["cameras"][2]["calibration"] == {"current": None, "failed": None, "twenty_known": False}


def test_cameras_are_calibrated_again_after_a_takeout(calibrating_engine):
    engine = calibrating_engine
    seen_changes = []
    engine.on_change(seen_changes.append)
    wait_for(lambda: engine.calibration(0) and engine.calibration(1))
    time.sleep(0.3)
    originals = {d: engine.fake_cameras.by_device(d).image for d in ("cam-a", "cam-b")}
    show(engine, with_dart)
    wait_for(lambda: seen_changes)
    calls = engine.model.calls
    first = engine.calibration(0)
    assert engine.calibration(0) is first  # not after a Throw

    show(engine, with_hand)
    time.sleep(0.5)
    for device, image in originals.items():
        engine.fake_cameras.by_device(device).image = image
    wait_for(lambda: len(seen_changes) == 2)
    assert seen_changes[1].kind == ChangeKind.TAKEOUT
    wait_for(lambda: engine.calibration(0) is not first and engine.calibration(1).time > first.time)
    assert engine.model.calls == calls + 2


def test_calibrating_on_request_and_by_hand(calibrating_engine):
    engine = calibrating_engine
    wait_for(lambda: engine.calibration(0))
    calls = engine.model.calls
    engine.calibrate_now()
    wait_for(lambda: engine.model.calls >= calls + 2 and not engine.status()["calibration"]["busy"])

    clicked = [p if i % 5 == 0 else None for i, p in enumerate(HALF)]
    current = engine.calibrate_by_hand(1, clicked)
    assert current.source == "manual" and engine.calibration(1) is current
    with pytest.raises(CalibrationError):
        engine.calibrate_by_hand(1, clicked[:10] + [None] * 10)
    with pytest.raises(EngineError, match="no image"):
        engine.calibrate_by_hand(2, clicked)
    engine.forget_calibration(1)
    assert engine.calibration(1) is None

    engine.update_settings(Settings(board_number=5, cameras=("cam-a", "cam-b", ""), calibrate_automatically=False))
    with pytest.raises(EngineError, match="switched off"):
        engine.calibrate_now()


def test_a_camera_that_is_replaced_is_calibrated_afresh(calibrating_engine):
    engine = calibrating_engine
    engine.update_settings(Settings(board_number=5, cameras=("cam-a", "cam-b", ""), calibrate_automatically=False))
    engine.calibrate_by_hand(1, HALF)
    engine.update_settings(Settings(board_number=5, cameras=("cam-a", "cam-c", ""), calibrate_automatically=False))
    assert engine.calibration(1) is None


def test_calibrating_by_colours_without_a_keypoint_model(engine):
    true = camera()
    twenty = true.to_image(position_of(Score(20, Bed.OUTER_SINGLE)))
    assert engine.status()["calibration"]["model_problem"] is None
    wait_for(lambda: engine.latest_frame(0))
    with pytest.raises(CalibrationError, match="weren't found"):
        engine.calibrate_with_twenty(0, twenty)
    with pytest.raises(EngineError, match="no image"):
        engine.calibrate_with_twenty(2, twenty)

    engine.fake_cameras.by_device("cam-a").image = draw(true)
    first = engine.calibrate_with_twenty(0, twenty)
    assert calibration_error(true, first.calibration) < 0.5
    engine.calibrate_now()
    current = wait_for(lambda: (now := engine.calibration(0)) is not first and now)
    assert calibration_error(true, current.calibration) < 0.5
    assert engine.calibrate_by_hand(0, HALF).source == "manual"


def test_adjusting_a_camera(engine, tmp_path):
    a, b = (engine.fake_cameras.by_device(d) for d in ("cam-a", "cam-b"))
    assert a.adjusted == []
    controls = engine.adjust_camera(0, {"exposure": 150, "gain": 20})
    assert [(c.name, c.value, c.automatic) for c in controls] == [("exposure", 150, False), ("gain", 20, None)]
    engine.adjust_camera(0, {"exposure": None})
    assert a.adjusted == [({"exposure": 150, "gain": 20}, set()), ({"gain": 20}, {"exposure"})]
    assert b.adjusted == []
    assert load(tmp_path / "data" / "settings.toml").adjustments == {"cam-a": {"gain": 20}}

    # They belong to the camera, whatever its slot, and are applied when it's opened again.
    settings = engine.settings
    engine.update_settings(replace(settings, cameras=("cam-b", "cam-a", "")))
    assert engine.fake_cameras.by_device("cam-a").adjusted == [({"gain": 20}, set())]
    assert engine.fake_cameras.by_device("cam-b").adjusted == []

    with pytest.raises(SettingsError, match="exposure must be from 3 to 1000"):
        engine.adjust_camera(1, {"exposure": 5000})
    with pytest.raises(SettingsError, match="camera 2 has no adjustable focus"):
        engine.adjust_camera(1, {"focus": None})
    with pytest.raises(SettingsError, match="whole number"):
        engine.adjust_camera(1, {"exposure": "long"})
    with pytest.raises(EngineError, match="no camera 3"):
        engine.adjust_camera(2, {"exposure": 100})
    engine.start_recording()
    with pytest.raises(EngineError, match="stop the Recording"):
        engine.adjust_camera(1, {"exposure": 100})
    assert engine.settings.adjustments == {"cam-a": {"gain": 20}}


def test_adjusting_a_camera_isnt_a_change_on_the_board(engine, monkeypatch):
    monkeypatch.setattr("leagueling_darts_autoscore.engine.ADJUST_TIME", 0.5)
    seen = []
    engine.on_change(seen.append)
    time.sleep(0.3)
    engine.adjust_camera(0, {"exposure": 150})
    show(engine, with_dart)  # would be a Throw at any other time
    time.sleep(1.2)
    assert seen == []
    show(engine, lambda image: cv2.flip(with_dart(cv2.flip(image, 1)), 1))
    wait_for(lambda: seen)  # detecting again
    assert seen[0].kind == ChangeKind.THROW


def test_recent_changes_dont_keep_their_images(engine):
    seen = []
    engine.on_change(lambda change: seen.append(weakref.ref(change.before.frames[0].image)))
    time.sleep(0.3)
    show(engine, with_dart)
    wait_for(lambda: engine.status()["changes"])
    wait_for(lambda: gc.collect() is not None and seen[0]() is None)


# Recording automatically, and in parts


@pytest.fixture
def unattended(tmp_path):
    """Starts an engine that records automatically, as after switching the computer on."""
    from conftest import FakeCameras

    from leagueling_darts_autoscore.engine import Engine

    engines = []

    def start(factory=None, **settings):
        settings = {"board_number": 5, "cameras": ("cam-a", "cam-b", ""), "compact_recordings": False, **settings}
        engine = Engine(Settings(**settings), tmp_path / "data", tmp_path / "data" / "settings.toml",
                        camera_factory=factory or FakeCameras())
        engine.fake_cameras = engine._camera_factory
        engine.start()
        engines.append(engine)
        return engine

    yield start
    for engine in engines:
        engine.stop()


def recording(engine):
    return engine.status()["recording"]


def test_recording_starts_with_the_engine(unattended):
    engine = unattended()
    name = wait_for(lambda: recording(engine))["name"]
    assert engine.stop_recording().name == name
    time.sleep(0.5)
    assert recording(engine) is None  # someone stopped it, to change a camera, say
    engine.update_settings(Settings(board_number=5, cameras=("cam-a", "cam-c", "")))
    time.sleep(0.5)
    assert recording(engine) is None


def test_recording_only_starts_automatically_if_wanted_and_possible(unattended):
    off = unattended(record_automatically=False)
    empty = unattended(cameras=("", "", ""))
    time.sleep(0.5)
    assert recording(off) is None
    # Cameras can't be adjusted while recording, so setting up a new Board doesn't start it.
    empty.update_settings(Settings(board_number=5, cameras=("cam-a", "", "")))
    time.sleep(0.5)
    assert recording(empty) is None


def test_recording_waits_for_a_camera_to_give_images(unattended):
    from conftest import FakeCamera

    connected = threading.Event()

    class SlowCamera(FakeCamera):
        def latest(self):
            return super().latest() if connected.is_set() else None

    engine = unattended(lambda device, resolution: SlowCamera(device, resolution) if device else None)
    time.sleep(0.5)
    assert recording(engine) is None and engine.recordings() == []
    connected.set()
    wait_for(lambda: recording(engine))


def test_automatic_recording_is_tried_again(unattended, monkeypatch):
    monkeypatch.setattr(engine_module, "AUTOMATIC_RETRY", 0.3)
    monkeypatch.setattr(engine_module, "AUTOMATIC_FREE_BYTES", 1 << 62)
    engine = unattended()
    time.sleep(0.5)
    assert recording(engine) is None and engine.recordings() == []
    monkeypatch.setattr(engine_module, "AUTOMATIC_FREE_BYTES", 0)
    first = wait_for(lambda: recording(engine))["name"]

    time.sleep(1)  # Recordings are named after the second they start in
    engine._recorder._min_free = 1 << 62  # the disk "fills up"; that's checked every 20 frames
    engine._recorder._frames = 19
    second = wait_for(lambda: (r := recording(engine)) and r["name"] != first and r)["name"]
    assert metadata(engine, first)["stop_reason"] == "disk almost full"
    assert second != first


def frame_lines(engine, name):
    return [json.loads(line) for line in (engine.recordings_dir / name / "frames.jsonl").read_text().splitlines()]


def test_a_new_recording_takes_over_without_missing_frames(unattended, monkeypatch):
    monkeypatch.setattr(engine_module, "MAX_RECORDING", 2.0)
    monkeypatch.setattr(engine_module, "EMPTY_BOARD_WINDOW", 0.0)
    write = Recorder._write_frames

    def slow_write(self, *args):  # as to an SD card: there's a queue when the next Recording takes over
        time.sleep(0.2)
        return write(self, *args)

    monkeypatch.setattr(Recorder, "_write_frames", slow_write)
    engine = unattended(compact_recordings=True)
    wait_for(lambda: len(engine.recordings()) >= 3, timeout=10)
    wait_for(lambda: recording(engine)["frames"])
    engine.stop_recording()
    wait_for(lambda: not engine.compacting() and not engine.saving())
    infos = engine.recordings()[::-1]
    assert [i.metadata["stop_reason"] for i in infos] == ["maximum length"] * (len(infos) - 1) + ["stopped"]
    assert all(i.complete and i.metadata["dropped"] == 0 and "compacted" in i.metadata for i in infos)
    for info in infos[:-1]:  # 2 seconds at 4 frames per second, before compacting
        m = info.metadata
        assert 8 <= m["frames"] + m["skipped"] + m["compacted"]["removed"] <= 9
    # Compacting keeps the first and last frame, so these are the frames on either side of each split.
    times = [[datetime.fromisoformat(line["time"]) for line in frame_lines(engine, i.name)] for i in infos]
    for old, new in zip(times, times[1:], strict=False):
        assert 0 < (new[0] - old[-1]).total_seconds() < 0.4
    numbers = [[line["frame"] for line in frame_lines(engine, i.name)] for i in infos]
    assert numbers[0][0] == 1
    assert all(new[0] == old[-1] + 1 for old, new in zip(numbers, numbers[1:], strict=False))
    assert engine.status()["detector"]["processing_fps"] > 8  # and change detection wasn't held up


def test_a_new_recording_preferably_starts_with_an_empty_board(unattended, monkeypatch):
    monkeypatch.setattr(engine_module, "MAX_RECORDING", 60.0)
    monkeypatch.setattr(engine_module, "EMPTY_BOARD_WINDOW", 60.0)  # so from the start
    engine = unattended()
    first = wait_for(lambda: recording(engine))["name"]
    time.sleep(0.5)
    originals = {d: engine.fake_cameras.by_device(d).image for d in ("cam-a", "cam-b")}
    show(engine, with_dart)
    time.sleep(1.5)
    assert recording(engine)["name"] == first  # there's a dart in the board
    show(engine, with_hand)
    time.sleep(0.4)
    for device, image in originals.items():
        engine.fake_cameras.by_device(device).image = image
    wait_for(lambda: engine.status()["changes"][0]["kind"] == "takeout")
    assert recording(engine)["name"] == first  # the frame after the Takeout has yet to be recorded
    wait_for(lambda: recording(engine)["name"] != first)
    wait_for(lambda: not engine.saving())
    changes = (engine.recordings_dir / first / "changes.jsonl").read_text().splitlines()
    assert [json.loads(c)["kind"] for c in changes] == ["throw", "takeout"]
    assert frame_lines(engine, first)[-1]["t"] >= json.loads(changes[-1])["t_after"]


def test_a_recording_goes_on_if_the_next_one_cant_start(unattended, monkeypatch):
    monkeypatch.setattr(engine_module, "MAX_RECORDING", 0.5)
    engine = unattended()
    first = wait_for(lambda: recording(engine))["name"]

    def fails(*args, **kwargs):
        raise RecordingError("no")

    monkeypatch.setattr(engine_module, "Recorder", fails)
    time.sleep(1)
    assert recording(engine)["name"] == first and engine.recordings()[0].name == first


def test_a_recording_that_is_still_being_saved_is_left_alone(unattended, monkeypatch):
    release = threading.Event()
    write = Recorder._write_frames
    monkeypatch.setattr(Recorder, "_write_frames", lambda self, *args: release.wait(5) and write(self, *args))
    engine = unattended()
    name = wait_for(lambda: recording(engine))["name"]
    time.sleep(0.4)
    stopping = threading.Thread(target=engine.stop_recording)
    stopping.start()
    wait_for(lambda: engine.status()["saving"] == [name])
    for refused in (engine.recording_path, engine.delete_recording, engine.compact_recording):
        with pytest.raises(EngineError, match="still being saved"):
            refused(name)
    release.set()
    stopping.join()
    assert engine.saving() == [] and engine.recording_path(name)


# Cleaning up what was left behind


def left_behind_recording(root, name, **changes):
    write_recording(root / name)
    path = root / name / "recording.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "compacted": None, **changes}))


def test_recordings_left_behind_are_finished_and_compacted(unattended, tmp_path):
    root = tmp_path / "data" / "recordings"
    left_behind_recording(root, "interrupted", stopped=None)
    left_behind_recording(root, "waiting", to_compact=True)
    left_behind_recording(root, "kept", started="2026-12-19T20:00:00.000Z")  # made with compacting switched off
    engine = unattended(compact_recordings=True)
    name = wait_for(lambda: recording(engine))["name"]
    wait_for(lambda: not engine.saving() and not engine.compacting())
    infos = {i.name: i for i in engine.recordings()}
    assert infos["interrupted"].metadata["stop_reason"] == "interrupted"
    for cleaned in ("interrupted", "waiting"):
        assert infos[cleaned].complete and infos[cleaned].metadata["compacted"]["removed"] > 0
        assert "to_compact" not in infos[cleaned].metadata
        assert engine.recording_path(cleaned)
    assert infos["kept"].metadata["compacted"] is None and infos["kept"].metadata["frames"] == 12
    assert not infos[name].complete  # the one being made is left alone


def test_recordings_left_behind_are_only_finished_if_compacting_is_off(unattended, tmp_path):
    root = tmp_path / "data" / "recordings"
    left_behind_recording(root, "interrupted", stopped=None)
    left_behind_recording(root, "waiting", to_compact=True)
    engine = unattended(record_automatically=False)
    wait_for(lambda: not engine.saving())
    assert all(i.complete and not i.metadata["compacted"] for i in engine.recordings())


def test_a_recording_is_left_alone_until_its_finished(unattended, tmp_path, monkeypatch):
    left_behind_recording(tmp_path / "data" / "recordings", "interrupted", stopped=None)
    release = threading.Event()
    finish = engine_module.finish_interrupted
    monkeypatch.setattr(engine_module, "finish_interrupted", lambda *args: release.wait(5) and finish(*args))
    engine = unattended(record_automatically=False)
    assert engine.status()["saving"] == ["interrupted"]
    for refused in (engine.recording_path, engine.delete_recording, engine.compact_recording):
        with pytest.raises(EngineError, match="still being saved"):
            refused("interrupted")
    release.set()
    wait_for(lambda: not engine.saving())
    engine.delete_recording("interrupted")


def test_a_recording_stopped_by_a_restart_is_compacted_after_it(unattended):
    engine = unattended(compact_recordings=True)
    name = wait_for(lambda: (r := recording(engine)) and r["skipped"] and r)["name"]
    engine.stop()
    assert metadata(engine, name)["to_compact"] is True and "compacted" not in metadata(engine, name)
    again = unattended(compact_recordings=True, record_automatically=False)
    wait_for(lambda: not again.compacting())
    assert metadata(again, name)["compacted"]["removed"] > 0
