import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ochewatch import Throw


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
        self.lock = threading.Lock()

    def latest(self):
        from ochewatch.camera import Frame

        with self.lock:
            self.number += 1
            return Frame(self.image, time.monotonic(), self.number)

    def status(self):
        from ochewatch.camera import CameraState, CameraStatus

        h, w = self.image.shape[:2]
        return CameraStatus(self.device, CameraState.STOPPED if self.closed else CameraState.RUNNING, w, h, 30.0)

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
    from ochewatch.engine import Engine
    from ochewatch.settings import Settings

    cameras = FakeCameras()
    settings = Settings(board_number=5, cameras=("cam-a", "cam-b", ""))
    engine = Engine(settings, tmp_path / "data", tmp_path / "data" / "settings.toml", camera_factory=cameras)
    engine.fake_cameras = cameras
    engine.start()
    yield engine
    engine.stop()
