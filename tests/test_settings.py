import pytest

from leagueling_darts_autoscore.settings import Settings, SettingsError, load, save


def test_defaults():
    s = Settings()
    assert s.scorekeeper_url == "http://localhost:12344/score/{boardid}"
    assert s.resolution == (1280, 720)
    assert s.cameras == ("", "", "")
    assert s.compact_recordings is True
    assert s.calibrate_automatically is True


def test_missing_file_gives_defaults(tmp_path):
    assert load(tmp_path / "settings.toml") == Settings()


def test_round_trip_through_toml(tmp_path):
    path = tmp_path / "sub" / "settings.toml"
    settings = Settings("http://10.0.0.5/throws/{boardid}", (640, 480), ("/dev/video0", "", "synthetic"))
    save(path, settings)
    assert load(path) == settings
    text = path.read_text()
    assert 'resolution = "640x480"' in text
    assert "[recordings]\nautomatic = true\ncompact = true" in text
    off = Settings(compact_recordings=False)
    save(path, off)
    assert load(path) == off
    assert not list(path.parent.glob("*.tmp"))


def test_partial_file_keeps_defaults_for_the_rest(tmp_path):
    path = tmp_path / "settings.toml"
    path.write_text("[cameras]\ndevices = ['synthetic', 'synthetic', '']\n")
    assert load(path) == Settings(cameras=("synthetic", "synthetic", ""))


def test_settings_from_before_the_board_id_still_load(tmp_path):
    path = tmp_path / "settings.toml"
    path.write_text('board_number = 3\n[scorekeeper]\nurl = "http://10.0.0.5/score/{boardnumber}"\n')
    settings = load(path)
    assert settings == Settings("http://10.0.0.5/score/{boardid}")
    save(path, settings)
    assert "number" not in path.read_text()
    assert load(path) == settings


@pytest.mark.parametrize("placeholder", ["{boardnumber}", "{boardid}"])
def test_the_old_default_scorekeeper_url_becomes_the_new_one(tmp_path, placeholder):
    path = tmp_path / "settings.toml"
    path.write_text(f'[scorekeeper]\nurl = "http://localhost:12345/score/{placeholder}"\n')
    assert load(path) == Settings()
    path.write_text('[scorekeeper]\nurl = "http://10.0.0.5:12345/score/{boardid}"\n')  # on another computer
    assert load(path).scorekeeper_url == "http://10.0.0.5:12345/score/{boardid}"


def test_from_dict_fills_in_from_a_base():
    base = Settings(compact_recordings=False, cameras=("/dev/video0", "", ""))
    assert Settings.from_dict({"calibration": {"automatic": False}}, base=base) == Settings(
        compact_recordings=False, calibrate_automatically=False, cameras=("/dev/video0", "", ""))


def test_device_names_are_trimmed():
    assert Settings(cameras=(" /dev/video0 ", "", "")).cameras == ("/dev/video0", "", "")


@pytest.mark.parametrize(
    "data",
    [
        {"board_number": 3},
        {"board_id": "3f2a9c1e-5b7d-4e08-9a61-c4d2e8f07b35"},
        {"recordings": {"compact": "yes"}},
        {"recordings": {"automatic": 1}},
        {"recordings": {"compress": True}},
        {"scorekeeper": {"url": "https://league.example/score"}},
        {"scorekeeper": {"url": 5}},
        {"scorekeeper": "http://x"},
        {"cameras": {"resolution": "1920x1080"}},
        {"cameras": {"resolution": "big"}},
        {"cameras": {"devices": ["", ""]}},
        {"cameras": {"devices": "/dev/video0"}},
        {"cameras": {"devices": ["/dev/video0", "/dev/video0", ""]}},
        {"scorekeper": {}},
        {"cameras": {"fps": 30}},
        [],
    ],
)
def test_rejects_bad_settings(data):
    with pytest.raises(SettingsError):
        Settings.from_dict(data)


def test_synthetic_may_be_used_more_than_once():
    assert Settings(cameras=("synthetic",) * 3).cameras == ("synthetic",) * 3


def test_bad_file_names_the_file(tmp_path):
    path = tmp_path / "settings.toml"
    path.write_text("[cameras\n")
    with pytest.raises(SettingsError, match="settings.toml"):
        load(path)
    path.write_text("scorekeeper = 3\n")
    with pytest.raises(SettingsError, match="settings.toml"):
        load(path)


def test_automatic_calibration_can_be_switched_off(tmp_path):
    path = tmp_path / "settings.toml"
    save(path, Settings(calibrate_automatically=False))
    assert "[calibration]\nautomatic = false" in path.read_text()
    assert load(path).calibrate_automatically is False
    assert Settings.from_dict({"calibration": {"automatic": False}}).calibrate_automatically is False
    with pytest.raises(SettingsError, match="automatic Calibration must be true or false"):
        Settings.from_dict({"calibration": {"automatic": "yes"}})
    with pytest.raises(SettingsError, match=r"unknown setting in \[calibration\]: manual"):
        Settings.from_dict({"calibration": {"manual": True}})


def test_camera_adjustments(tmp_path):
    path = tmp_path / "settings.toml"
    device = "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:2:1.0-video-index0"
    settings = Settings(adjustments={device: {"exposure": 150, "focus": 0}, "/dev/video1": {}})
    save(path, settings)
    assert load(path) == settings
    assert load(path).adjustments == {device: {"exposure": 150, "focus": 0}}
    assert Settings.from_dict({"recordings": {"compact": False}}, base=settings).adjustments == settings.adjustments
    assert "adjustments" not in Settings().to_dict()["cameras"]
    for bad in ("bright", {device: 5}, {device: {"zoom": 3}}, {device: {"focus": 1.5}}, {device: {"focus": True}}):
        with pytest.raises(SettingsError):
            Settings.from_dict({"cameras": {"adjustments": bad}})


def test_automatic_recording_can_be_switched_off(tmp_path):
    assert Settings().record_automatically is True
    assert Settings.from_dict({"recordings": {"compact": True}}).record_automatically is True  # from before it existed
    path = tmp_path / "settings.toml"
    save(path, Settings(record_automatically=False))
    assert load(path).record_automatically is False
