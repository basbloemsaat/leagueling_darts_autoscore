import time

import pytest
from conftest import wait_for
from test_change import with_dart, with_hand

from ochewatch.change import ChangeKind
from ochewatch.engine import EngineError
from ochewatch.recording import read_frames
from ochewatch.settings import Settings, load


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

    directory = engine.recording_path(name)
    assert (directory / "changes.jsonl").read_text().count('"kind": "throw"') == 1
    frames = list(read_frames(directory))
    assert frames[0].frames[2] is None and frames[0].frames[0] is not None

    engine.delete_recording(name)
    assert engine.recordings() == []
    with pytest.raises(EngineError):
        engine.recording_path(name)


def test_cannot_record_without_cameras(tmp_path):
    from ochewatch.engine import Engine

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
    assert info.metadata["stop_reason"] == "ochewatch stopped"
    assert all(c.closed for c in engine.fake_cameras.made)
