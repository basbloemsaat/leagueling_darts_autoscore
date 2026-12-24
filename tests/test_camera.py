import os
import time

import cv2
import numpy as np
import pytest

from leagueling_darts_autoscore.camera import (
    CameraState,
    OpenCVCamera,
    ThreadedCamera,
    _port,
    check_device,
    list_devices,
    open_camera,
)
from leagueling_darts_autoscore.synthetic import SyntheticBoard, SyntheticCamera


def wait_for(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


def test_empty_slot_has_no_camera():
    assert open_camera("", (640, 480)) is None


def test_lists_cameras_by_usb_port(tmp_path):
    dev, sys_class = tmp_path / "dev", tmp_path / "sys"
    (dev / "v4l" / "by-path").mkdir(parents=True)
    for node, name, index in [("video0", "HD Webcam", 0), ("video1", "HD Webcam", 1),
                              ("video2", "HD Webcam", 0), ("video3", "HD Webcam", 1), ("video4", "Other", 0)]:
        (dev / node).touch()
        (sys_class / node).mkdir(parents=True)
        (sys_class / node / "name").write_text(name + "\n")
        (sys_class / node / "index").write_text(f"{index}\n")
    by_path = dev / "v4l" / "by-path"
    (by_path / "platform-xhci-hcd.0-usb-0:1:1.0-video-index0").symlink_to(dev / "video0")
    (by_path / "platform-xhci-hcd.0-usb-0:1:1.0-video-index1").symlink_to(dev / "video1")
    (by_path / "platform-xhci-hcd.1-usb-0:2:1.0-video-index0").symlink_to(dev / "video2")
    # Newer udev adds a second link to the same camera.
    (by_path / "platform-xhci-hcd.0-usbv2-0:1:1.0-video-index0").symlink_to(dev / "video0")
    (by_path / "platform-xhci-hcd.1-usbv2-0:2:1.0-video-index0").symlink_to(dev / "video2")

    devices = list_devices(dev, sys_class)
    assert [(d.path.replace(str(dev), "/dev"), d.name) for d in devices] == [
        ("/dev/v4l/by-path/platform-xhci-hcd.0-usb-0:1:1.0-video-index0", "HD Webcam (USB port 1)"),
        ("/dev/v4l/by-path/platform-xhci-hcd.1-usb-0:2:1.0-video-index0", "HD Webcam (USB port 2)"),
        ("/dev/video4", "Other"),
        ("synthetic", "Synthetic board, for development"),
    ]


def test_port_names():
    assert _port("platform-xhci-hcd.0-usb-0:1.3:1.0-video-index0") == "USB port 1.3"
    assert _port("platform-vhci_hcd.0-usbv2-0:3:1.0-video-index0") == "USB port 3"
    assert _port("pci-0000:00:14.0-usb-0:2:1.0-video-index0") == "USB port 2"  # x86, such as a NUC
    assert _port("platform-fe801000.csi-video-index0") == "platform-fe801000.csi"


@pytest.mark.skipif(os.geteuid() == 0, reason="root can open anything")
def test_device_without_permission_says_so(tmp_path):
    node = tmp_path / "video9"
    node.touch(mode=0o000)
    with pytest.raises(OSError, match="'video' group"):
        check_device(str(node))
    with pytest.raises(OSError, match="not connected"):
        check_device(str(tmp_path / "video10"))


def test_missing_device_reports_an_error():
    camera = OpenCVCamera("/dev/does-not-exist", (640, 480))
    try:
        assert wait_for(lambda: camera.status().state == CameraState.ERROR)
        assert camera.status().error == "not connected"
        assert camera.latest() is None
    finally:
        camera.close()
    assert camera.status().state == CameraState.STOPPED


def test_plays_a_video_file_in_a_loop(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for i in range(5):
        writer.write(np.full((240, 320, 3), i * 50, np.uint8))
    writer.release()

    camera = open_camera(str(path), (640, 480))
    try:
        assert wait_for(lambda: (f := camera.latest()) is not None and f.number > 8)  # more than the file holds
        status = camera.status()
        assert status.state == CameraState.RUNNING
        assert (status.width, status.height) == (320, 240)
        assert 15 < status.fps < 45
    finally:
        camera.close()


def test_synthetic_board_cycle():
    board = SyntheticBoard(seed=1, start=0)
    assert board.state(1) == (0, 0, False)
    assert board.state(3.5) == (0, 1, False)
    assert board.state(7.5) == (0, 3, False)
    assert board.state(11) == (0, 3, True)
    assert board.state(12) == (0, 0, True)
    assert board.state(16) == (1, 0, False)
    assert board.darts(0) == SyntheticBoard(seed=1).darts(0)
    assert board.darts(0) != board.darts(1)


def test_synthetic_cameras_see_the_board_from_different_sides():
    board = SyntheticBoard(start=0)
    cameras = [SyntheticCamera("synthetic:test", (640, 480), board) for _ in range(2)]
    try:
        assert wait_for(lambda: all(c.latest() is not None for c in cameras))
        a, b = (c.render(1.0) for c in cameras)
        assert a.shape == (480, 640, 3)
        assert np.mean(cv2.absdiff(a, b)) > 10
        with_dart = cameras[0].render(3.5)
        assert np.count_nonzero(cv2.absdiff(a, with_dart) > 40) > 100
    finally:
        for c in cameras:
            c.close()


def test_adjustments_are_applied_when_a_camera_is_opened_and_when_they_change():
    applied = []

    class Adjustable(ThreadedCamera):
        fail = False

        def _open(self):
            pass

        def _read(self):
            time.sleep(0.01)
            if self.fail:
                self.fail = False
                raise OSError("unplugged")
            return np.zeros((4, 4, 3), np.uint8)

        def _apply(self, values, reset):
            applied.append((dict(values), set(reset)))

    camera = Adjustable("x", (4, 4))
    try:
        assert wait_for(lambda: camera.latest() is not None)
        assert applied == []  # a camera nobody adjusted is left alone
        camera.adjust({"focus": 5, "gain": 3})
        camera.adjust({"gain": 3}, reset=["exposure"])
        assert applied == [({"focus": 5, "gain": 3}, set()), ({"gain": 3}, {"focus", "exposure"})]
        camera.fail = True
        assert wait_for(lambda: len(applied) == 3)  # opened again
        assert applied[2] == ({"gain": 3}, set())
    finally:
        camera.close()


def test_the_synthetic_board_can_be_adjusted():
    camera = SyntheticCamera("synthetic:adjust", (320, 240), SyntheticBoard())
    try:
        assert wait_for(lambda: camera.latest() is not None)
        normal = camera.latest().image.mean()
        camera.adjust({"exposure": 50})
        assert {c.name: (c.value, c.automatic) for c in camera.controls()} == {
            "exposure": (50, False), "brightness": (0, None)}
        assert wait_for(lambda: camera.latest().image.mean() < normal / 2)
    finally:
        camera.close()


class FakeCapture:
    """A camera that gives 50 frames per second, whatever it's asked for."""

    def __init__(self, *args):
        self.asked = {}
        self.grabbed = self.decoded = 0
        self.unplugged = False

    def isOpened(self):
        return True

    def set(self, prop, value):
        self.asked[prop] = value

    def get(self, prop):
        return self.asked.get(prop, 0)

    def grab(self):
        time.sleep(0.02)
        self.grabbed += 1
        return not self.unplugged

    def retrieve(self):
        self.decoded += 1
        return True, np.full((4, 4, 3), self.grabbed % 256, np.uint8)

    def release(self):
        pass


def test_only_as_many_frames_as_are_used_are_decoded(monkeypatch):
    capture = FakeCapture()
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: capture)
    monkeypatch.setattr("leagueling_darts_autoscore.camera.check_device", lambda path: None)
    camera = open_camera("/dev/video0", (1280, 720))
    try:
        assert wait_for(lambda: camera.latest() is not None)
        assert capture.asked[cv2.CAP_PROP_FPS] == 10
        assert (capture.asked[cv2.CAP_PROP_FRAME_WIDTH], capture.asked[cv2.CAP_PROP_FRAME_HEIGHT]) == (1280, 720)
        time.sleep(1.5)
        assert 10 <= capture.decoded <= 18  # 16 at 10 per second, of about 75
        assert capture.grabbed > 2 * capture.decoded
        assert capture.grabbed - int(camera.latest().image[0, 0, 0]) <= 6  # never an old frame
        capture.unplugged = True
        assert wait_for(lambda: camera.status().state == CameraState.ERROR)
        assert camera.status().error == "stopped delivering frames"
    finally:
        camera.close()
