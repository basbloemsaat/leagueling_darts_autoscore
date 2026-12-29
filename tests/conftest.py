import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from leagueling_darts_autoscore import Throw

BOARD = "3f2a9c1e-5b7d-4e08-9a61-c4d2e8f07b35"


class Mock:
    """Answers each POST with the next scripted status (204 once the script
    runs out, or always ``fallback`` if set) and records every request."""

    def __init__(self, script=(), fallback=None):
        # Each entry is a status, or (status, delay in seconds).
        self.script = deque(s if isinstance(s, tuple) else (s, 0.0) for s in script)
        self.fallback = fallback
        self.requests = []  # (Throw, status, headers)
        self.lock = threading.Lock()

    def next_response(self, throw, headers):
        with self.lock:
            status, delay = self.script.popleft() if self.script else (self.fallback or 204, 0.0)
            self.requests.append((throw, status, headers))
        return status, delay

    def attempts(self):
        """Sequence numbers of every request, in arrival order."""
        with self.lock:
            return [t.sequence for t, _, _ in self.requests]

    def accepted(self):
        """Sequence numbers of the requests that were answered with success."""
        with self.lock:
            return [t.sequence for t, s, _ in self.requests if 200 <= s < 300]


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        throw = Throw.from_json(json.loads(body))
        status, delay = self.server.mock.next_response(throw, dict(self.headers))
        time.sleep(delay)
        message = b"" if status == 204 else f"scripted {status}".encode()
        try:
            self.send_response(status)
            self.send_header("Content-Length", str(len(message)))
            self.end_headers()
            self.wfile.write(message)
        except OSError:
            pass  # the client gave up waiting

    def log_message(self, *args):
        pass


@pytest.fixture
def serve():
    """Starts a Mock Scorekeeper; returns it and its base URL."""
    servers = []

    def start(mock):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        server.daemon_threads = True
        server.mock = mock
        threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
        servers.append(server)
        return mock, f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


class FakeCamera:
    """Shows whatever image a test gives it; every call to ``latest`` is a new frame."""

    def __init__(self, device, resolution):
        from test_change import board

        self.device = device
        self.resolution = resolution
        self.image = board(hash(device) % 1000)
        self.number = 0
        self.closed = False
        self.adjusted = []
        self.lock = threading.Lock()

    def latest(self):
        from leagueling_darts_autoscore.camera import Frame

        with self.lock:
            self.number += 1
            return Frame(self.image, time.monotonic(), self.number)

    def status(self):
        from leagueling_darts_autoscore.camera import CameraState, CameraStatus

        h, w = self.image.shape[:2]
        return CameraStatus(self.device, CameraState.STOPPED if self.closed else CameraState.RUNNING, w, h, 30.0)

    def controls(self):
        from leagueling_darts_autoscore.controls import Control

        fixed = self.adjusted[-1][0] if self.adjusted else {}
        return [Control("exposure", 3, 1000, 1, 250, fixed.get("exposure", 120), "exposure" not in fixed),
                Control("gain", 0, 100, 1, 10, fixed.get("gain", 10))]

    def adjust(self, values, reset=()):
        self.adjusted.append((dict(values), set(reset)))

    def close(self):
        self.closed = True


class FakeCameras:
    """A camera factory that remembers what it made."""

    def __init__(self):
        self.made = []

    def __call__(self, device, resolution):
        if not device:
            return None
        camera = FakeCamera(device, resolution)
        self.made.append(camera)
        return camera

    def by_device(self, device):
        return [c for c in self.made if c.device == device and not c.closed][-1]


def wait_for(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := condition():
            return result
        time.sleep(0.02)
    raise AssertionError("timed out")


@pytest.fixture
def engine(tmp_path):
    from leagueling_darts_autoscore.engine import Engine
    from leagueling_darts_autoscore.settings import Settings

    cameras = FakeCameras()
    settings = Settings(cameras=("cam-a", "cam-b", ""), record_automatically=False)
    engine = Engine(settings, BOARD, tmp_path / "data", tmp_path / "data" / "settings.toml", camera_factory=cameras)
    engine.fake_cameras = cameras
    engine.start()
    yield engine
    engine.stop()


def write_recording(directory, frames=12, slots=(True, True, False), changes=(), size=(64, 48), dart_from=7,
                    noise=0):
    """Writes a small Recording by hand: frame n is at t = (n - 1) / 4, and
    from frame ``dart_from`` on, camera 1 shows a dart. ``changes`` are
    written to changes.jsonl as given (kind, t_before, t_after). ``noise``
    adds up to that many grey levels of sensor noise to every image."""
    import cv2
    import numpy as np

    width, height = size
    directory.mkdir(parents=True)
    for slot in range(len(slots)):
        (directory / f"cam{slot + 1}").mkdir()
    lines = []
    for number in range(1, frames + 1):
        t = (number - 1) / 4
        cameras = []
        for slot, present in enumerate(slots):
            if not present:
                cameras.append(None)
                continue
            image = np.full((height, width, 3), 40 + 30 * slot, np.uint8)
            if slot == 0 and number >= dart_from:
                cv2.line(image, (20, 20), (40, 30), (230, 230, 230), 2)
            if noise:
                rng = np.random.default_rng(number * 10 + slot)
                image = cv2.add(image, rng.integers(0, noise + 1, image.shape, np.uint8))
            cv2.imwrite(str(directory / f"cam{slot + 1}" / f"{number:06d}.jpg"), image)
            cameras.append(t)
        lines.append({"frame": number, "t": t, "time": f"2026-12-20T20:00:{t:06.3f}Z", "cameras": cameras})
    (directory / "frames.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    (directory / "changes.jsonl").write_text("".join(
        json.dumps({"kind": kind, "started": "2026-12-20T20:00:01.000Z", "settled": "2026-12-20T20:00:02.000Z",
                    "t_before": before, "t_after": after,
                    "cameras": [{"changed": 0.01, "motion": 0.01, "box": [18, 18, 24, 14]} if p else None
                                for p in slots]}) + "\n"
        for kind, before, after in changes))
    (directory / "recording.json").write_text(json.dumps({
        "format": 1, "leagueling_darts_autoscore_version": "0.1.0", "board_id": BOARD,
        "resolution": f"{width}x{height}",
        "cameras": ["a", "b", ""][:len(slots)], "fps": 4.0, "started": "2026-12-20T20:00:00.000Z",
        "stopped": "2026-12-20T20:00:03.000Z", "frames": frames, "dropped": 0, "bytes": 0, "stop_reason": "stopped",
    }))
    return directory
