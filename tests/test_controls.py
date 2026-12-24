import errno
import struct

import pytest

from leagueling_darts_autoscore import controls
from leagueling_darts_autoscore.controls import Control, V4L2Controls

EXPOSURE_AUTO, EXPOSURE = 0x9A0901, 0x9A0902
WHITE_AUTO, WHITE = 0x98090C, 0x98091A
FOCUS_AUTO, FOCUS = 0x9A090C, 0x9A090A
BRIGHTNESS, GAIN = 0x980900, 0x980913


class FakeDriver:
    """Answers ioctls like the kernel's driver for a typical webcam, which refuses a value while it's automatic."""

    def __init__(self):
        # control: [minimum, maximum, step, default, value]
        self.values = {
            EXPOSURE_AUTO: [0, 3, 1, 3, 3], EXPOSURE: [3, 2047, 1, 250, 120],
            WHITE_AUTO: [0, 1, 1, 1, 1], WHITE: [2800, 6500, 10, 4000, 5130],
            FOCUS_AUTO: [0, 1, 1, 1, 1], FOCUS: [0, 250, 5, 0, 35],
            BRIGHTNESS: [-64, 64, 1, 0, 0],
        }
        self.automatic = {EXPOSURE: lambda v: v[EXPOSURE_AUTO][4] != 1, WHITE: lambda v: v[WHITE_AUTO][4],
                          FOCUS: lambda v: v[FOCUS_AUTO][4]}
        self.flags = {}
        self.menu = {1, 3}
        self.written = []

    def __call__(self, fd, request, data):
        control = struct.unpack_from("=I", data)[0]
        if control not in self.values:
            raise OSError(errno.EINVAL, "Invalid argument")
        entry = self.values[control]
        if request == 0xC0445624:  # VIDIOC_QUERYCTRL
            assert len(data) == 68
            return struct.pack("=II32siiiiI8x", control, 1, b"name", *entry[:4], self.flags.get(control, 0))
        if request == 0xC02C5625:  # VIDIOC_QUERYMENU
            assert len(data) == 44
            if struct.unpack_from("=II", data)[1] not in self.menu:
                raise OSError(errno.EINVAL, "Invalid argument")
            return data
        assert len(data) == 8
        if request == 0xC008561B:  # VIDIOC_G_CTRL
            return struct.pack("=Ii", control, entry[4])
        assert request == 0xC008561C  # VIDIOC_S_CTRL
        value = struct.unpack("=Ii", data)[1]
        if control in self.automatic and self.automatic[control](self.values):
            raise OSError(errno.EACCES, "Permission denied")
        assert entry[0] <= value <= entry[1]
        entry[4] = value
        self.written.append((control, value))
        return data


@pytest.fixture
def driver():
    return FakeDriver()


@pytest.fixture
def camera(driver, tmp_path):
    node = tmp_path / "video0"
    node.touch()
    return V4L2Controls(str(node), driver)


def now(camera):
    return {c.name: (c.value, c.automatic) for c in camera.read()}


def test_reads_what_the_camera_has(camera, driver):
    found = {c.name: c for c in camera.read()}
    assert list(found) == ["exposure", "white_balance", "focus", "brightness"]  # no gain or contrast
    assert found["exposure"] == Control("exposure", 3, 1000, 1, 250, 120, True)  # not longer than 0.1 s
    assert found["focus"] == Control("focus", 0, 250, 5, 0, 35, True)
    assert found["brightness"].automatic is None
    driver.flags[BRIGHTNESS] = 0x1  # disabled
    assert "brightness" not in now(camera)
    assert driver.written == []  # reading changes nothing


def test_fixes_a_value_after_switching_automatic_off(camera, driver):
    camera.apply({"exposure": 150, "white_balance": 4500, "brightness": -5})
    assert now(camera) == {"exposure": (150, False), "white_balance": (4500, False), "focus": (35, True),
                           "brightness": (-5, None)}
    assert driver.written[:2] == [(EXPOSURE_AUTO, 1), (EXPOSURE, 150)]


def test_a_value_the_camera_cant_take_becomes_the_nearest(camera):
    camera.apply({"focus": 37, "white_balance": 9999, "exposure": 0})
    assert now(camera)["focus"] == (35, False)
    assert now(camera)["white_balance"] == (6500, False)
    assert now(camera)["exposure"] == (3, False)


def test_gives_adjustments_back_to_the_camera(camera, driver):
    camera.apply({"exposure": 150, "focus": 40, "brightness": 20})
    camera.apply({"focus": 45}, reset=["exposure", "brightness", "focus", "gain"])
    assert now(camera) == {"exposure": (150, True), "white_balance": (5130, True), "focus": (45, False),
                           "brightness": (0, None)}
    driver.menu = {0, 1}  # another camera, with another kind of automatic exposure
    camera.apply({"exposure": 100})
    camera.apply({}, reset=["exposure"])
    assert driver.values[EXPOSURE_AUTO][4] == 0


def test_one_that_fails_doesnt_stop_the_others(camera, driver, caplog):
    driver.automatic[WHITE] = lambda values: True  # always refuses
    camera.apply({"gain": 5, "white_balance": 4500, "brightness": 9})
    assert now(camera)["brightness"] == (9, None)
    assert "no adjustable gain" in caplog.text and "can't adjust white balance" in caplog.text


def test_a_camera_that_isnt_there(tmp_path, driver):
    with pytest.raises(OSError):
        V4L2Controls(str(tmp_path / "video1"), driver).read()


def test_the_layout_is_that_of_the_kernel():
    assert struct.calcsize(controls._QUERYCTRL_FORMAT) == (controls._QUERYCTRL >> 16) & 0x3FFF == 68
    assert struct.calcsize(controls._CTRL_FORMAT) == (controls._G_CTRL >> 16) & 0x3FFF == 8
    assert struct.calcsize(controls._QUERYMENU_FORMAT) == (controls._QUERYMENU >> 16) & 0x3FFF == 44
