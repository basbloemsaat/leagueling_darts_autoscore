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
