import io
import json
import tarfile
import threading
import time
import urllib.request
from http.cookiejar import CookieJar
from urllib.error import HTTPError

import cv2
import numpy as np
import pytest
from conftest import wait_for

from leagueling_darts_autoscore.web import auth
from leagueling_darts_autoscore.web import server as web
from leagueling_darts_autoscore.web.auth import Admin


class Client:
    def __init__(self, base):
        self.base = base
        self.cookies = CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.cookies))

    def request(self, method, path, body=None, headers=None):
        data = None
        headers = dict(headers or {})
        if body is not None:
            data = json.dumps(body).encode()
            headers.setdefault("Content-Type", "application/json")
        request = urllib.request.Request(self.base + path, data, headers, method=method)
        try:
            with self.opener.open(request, timeout=5) as response:
                return response.status, response.headers, response.read()
        except HTTPError as e:
            return e.code, e.headers, e.read()

    def json(self, method, path, body=None, **kwargs):
        status, _, data = self.request(method, path, body, **kwargs)
        return status, (json.loads(data) if data else None)

    def admin(self, password="darts1234"):
        status, _ = self.json("POST", "/api/admin/setup", {"password": password})
        assert status == 200
        return self


@pytest.fixture
def client(engine, tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "FAILED_LOGIN_DELAY", 0)
    admin = Admin(tmp_path / "data" / "admin-password")
    server = web.make_server("127.0.0.1", 0, engine, admin)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    yield Client(f"http://127.0.0.1:{server.server_address[1]}")
    server.shutdown()
    server.server_close()


def test_page(client):
    status, headers, body = client.request("GET", "/")
    assert status == 200
    assert headers["Content-Type"] == "text/html; charset=utf-8"
    assert b"<title>leagueling darts autoscore</title>" in body


def test_status_is_public(client):
    status, data = client.json("GET", "/api/status")
    assert status == 200
    assert data["board_number"] == 5
    assert data["admin"] == {"password_set": False, "logged_in": False}
    assert len(data["cameras"]) == 3


def test_settings_are_public_but_changing_them_is_not(client):
    status, data = client.json("GET", "/api/settings")
    assert status == 200
    assert data["board_number"] == 5
    assert data["cameras"]["devices"] == ["cam-a", "cam-b", ""]
    assert "1280x720" in data["choices"]["resolutions"]
    assert client.json("PUT", "/api/settings", {"board_number": 8})[0] == 401


def test_admin_flow(client, tmp_path):
    assert client.json("POST", "/api/admin/setup", {"password": "short"})[0] == 400
    client.admin()
    assert client.json("GET", "/api/status")[1]["admin"] == {"password_set": True, "logged_in": True}
    assert client.json("POST", "/api/admin/setup", {"password": "takeover123"})[0] == 400

    stranger = Client(client.base)
    assert stranger.json("GET", "/api/status")[1]["admin"] == {"password_set": True, "logged_in": False}
    wrong = stranger.json("POST", "/api/admin/login", {"password": "wrong-password"})
    assert wrong == (401, {"error": "wrong password"})
    assert stranger.json("POST", "/api/admin/login", {"password": "darts1234"})[0] == 200
    assert stranger.json("GET", "/api/status")[1]["admin"]["logged_in"]
    assert stranger.json("POST", "/api/admin/logout")[0] == 200
    assert not stranger.json("GET", "/api/status")[1]["admin"]["logged_in"]

    status, _ = client.json("POST", "/api/admin/password", {"current": "darts1234", "new": "newpassword"})
    assert status == 200
    assert client.json("GET", "/api/status")[1]["admin"]["logged_in"]
    assert stranger.json("POST", "/api/admin/login", {"password": "darts1234"})[0] == 401


def test_session_cookie_is_strict(client):
    status, headers, _ = client.request("POST", "/api/admin/setup", {"password": "darts1234"})
    cookie = headers["Set-Cookie"]
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie


def test_change_settings(client, engine):
    client.admin()
    status, data = client.json("PUT", "/api/settings", {"board_number": 8, "scorekeeper": {"url": "http://10.1.1.1/s"}})
    assert status == 200
    assert data["board_number"] == 8
    assert data["cameras"]["devices"] == ["cam-a", "cam-b", ""]  # left as they were
    assert engine.settings.board_number == 8
    assert engine.settings.scorekeeper_url == "http://10.1.1.1/s"

    status, data = client.json("PUT", "/api/settings", {"scorekeeper": {"url": "https://x"}})
    assert status == 400
    assert "only http://" in data["error"]
    assert client.json("PUT", "/api/settings", {"board_number": 8}, headers={"Content-Type": "text/plain"})[0] == 415


def test_other_sites_cannot_make_changes(client):
    client.admin()
    status, data = client.json("PUT", "/api/settings", {"board_number": 9}, headers={"Origin": "http://evil.example"})
    assert status == 403
    status, _ = client.json("PUT", "/api/settings", {"board_number": 9}, headers={"Origin": client.base})
    assert status == 200


def test_other_domain_names_are_refused(client):
    # DNS rebinding: the browser believes evil.example is this server, so Origin and Host agree.
    headers = {"Host": "evil.example:8080", "Origin": "http://evil.example:8080"}
    assert client.json("POST", "/api/admin/setup", {"password": "takeover123"}, headers=headers)[0] == 403
    assert client.json("GET", "/api/status", headers=headers)[0] == 403
    assert client.json("GET", "/api/status")[1]["admin"]["password_set"] is False


def test_local_host_names(monkeypatch):
    monkeypatch.setattr(web.socket, "gethostname", lambda: "Board3.venue.example")
    for host in ("192.168.1.20:8080", "10.0.0.5", "[fe80::1]:8080", "localhost:8080", "board3", "Board3.local:8080",
                 "board3.lan", "board3.home.arpa", "board3.local.", "board3.venue.example:8080"):
        assert web.is_local_host(host), host
    for host in ("evil.example", "board3.evil.example:8080", "192.168.1.20.evil.example", "local.example",
                 "[::1", ":8080"):
        assert not web.is_local_host(host), host


def test_busy_login(client, monkeypatch):
    client.admin()
    monkeypatch.setattr(auth, "CHECK_TIMEOUT", 0.05)
    monkeypatch.setattr(auth, "FAILED_LOGIN_DELAY", 0.5)
    statuses = []

    def guess():
        statuses.append(Client(client.base).json("POST", "/api/admin/login", {"password": "wrong-password"})[0])

    threads = [threading.Thread(target=guess) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(statuses) == [401, 429, 429, 429]


def test_preview(client, engine):
    status, headers, body = client.request("GET", "/api/cameras/1/preview.jpg")
    assert status == 200
    assert headers["Content-Type"] == "image/jpeg"
    image = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (480, 640, 3)  # at full resolution
    assert client.json("GET", "/api/cameras/3/preview.jpg")[0] == 503  # no camera assigned
    assert client.json("GET", "/api/cameras/4/preview.jpg")[0] == 404


def test_devices(client):
    status, data = client.json("GET", "/api/devices")
    assert status == 200
    assert {"path": "synthetic", "name": "Synthetic board, for development"} in data


def test_recordings(client):
    assert client.json("POST", "/api/recordings")[0] == 401
    client.admin()
    status, data = client.json("POST", "/api/recordings")
    assert status == 201
    name = data["name"]
    assert client.json("POST", "/api/recordings")[0] == 409
    assert client.json("GET", "/api/status")[1]["recording"]["name"] == name
    assert client.request("GET", f"/api/recordings/{name}.tar")[0] == 409
    time.sleep(0.8)
    status, data = client.json("POST", "/api/recordings/stop")
    assert status == 200 and data["complete"] and data["frames"] >= 2

    wait_for(lambda: client.json("GET", "/api/status")[1]["compacting"] == [])  # it's compacted when it stops
    status, listing = client.json("GET", "/api/recordings")
    assert [r["name"] for r in listing] == [name]
    assert listing[0]["bytes"] > 0
    assert listing[0]["compacted"]["keep"] == 4 and listing[0]["compacting"] is False

    assert Client(client.base).json("POST", f"/api/recordings/{name}/compact")[0] == 401
    status, data = client.json("POST", f"/api/recordings/{name}/compact")
    assert status == 202
    wait_for(lambda: client.json("GET", "/api/status")[1]["compacting"] == [])
    assert client.json("POST", "/api/recordings/board5-nope/compact")[0] == 404

    stranger = Client(client.base)
    assert stranger.request("GET", f"/api/recordings/{name}.tar")[0] == 401
    status, headers, body = client.request("GET", f"/api/recordings/{name}.tar")
    assert status == 200
    assert headers["Content-Disposition"] == f'attachment; filename="leagueling_darts_autoscore-{name}.tar"'
    with tarfile.open(fileobj=io.BytesIO(body)) as tar:
        assert f"{name}/recording.json" in tar.getnames()

    assert client.request("DELETE", f"/api/recordings/{name}")[0] == 204
    assert client.json("GET", "/api/recordings") == (200, [])
    assert client.json("DELETE", f"/api/recordings/{name}")[0] == 404
    assert client.json("DELETE", "/api/recordings/..%2Fdata")[0] == 404


def test_unknown_paths_and_methods(client):
    assert client.json("GET", "/nope")[0] == 404
    status, data = client.json("POST", "/api/status")
    assert status == 405
    assert data["error"] == "use GET"


def test_calibration(client, engine):
    from test_engine import HALF

    points = [list(p) if i % 5 == 0 else None for i, p in enumerate(HALF)]
    status, data = client.json("PUT", "/api/cameras/1/calibration", {"points": points})
    assert status == 401
    client.admin()
    wait_for(lambda: engine.latest_frame(0))
    status, data = client.json("PUT", "/api/cameras/1/calibration", {"points": points})
    assert status == 200
    assert data["source"] == "manual" and data["size"] == [640, 480] and len(data["matrix"]) == 3
    status, data = client.json("GET", "/api/status")
    assert data["cameras"][0]["calibration"]["current"]["source"] == "manual"
    assert data["calibration"]["model_problem"] == "there's no keypoint model"

    status, data = client.json("PUT", "/api/cameras/1/calibration", {"points": points[:10] + [None] * 10})
    assert status == 400 and "at least 4" in data["error"]
    status, data = client.json("PUT", "/api/cameras/1/calibration", {"points": [[1, "x"]] + [None] * 19})
    assert status == 400 and "a point must be" in data["error"]
    status, data = client.json("PUT", "/api/cameras/3/calibration", {"points": points})
    assert status == 409 and "no image" in data["error"]
    status, data = client.json("PUT", "/api/cameras/4/calibration", {"points": points})
    assert status == 404

    status, _ = client.json("DELETE", "/api/cameras/1/calibration")
    assert status == 204
    assert engine.calibration(0) is None

    status, data = client.json("POST", "/api/calibration")
    assert status == 409 and "no keypoint model" in data["error"]


def test_adjusting_a_camera(client, engine):
    path = "/api/cameras/1/adjustments"
    status, controls = client.json("GET", path)
    assert status == 200
    assert controls[0] == {"name": "exposure", "minimum": 3, "maximum": 1000, "step": 1, "default": 250, "value": 120,
                           "automatic": True}
    assert client.json("PUT", path, {"exposure": 150})[0] == 401
    client.admin()
    status, controls = client.json("PUT", path, {"exposure": 150})
    assert status == 200 and (controls[0]["value"], controls[0]["automatic"]) == (150, False)
    # Saving the settings form, which knows nothing of adjustments, leaves them alone.
    assert client.json("PUT", "/api/settings", {"board_number": 8})[0] == 200
    assert engine.settings.adjustments == {"cam-a": {"exposure": 150}}
    assert client.json("PUT", path, {"exposure": 9999})[0] == 400
    assert client.json("PUT", path, {"zoom": 1})[0] == 400
    assert client.json("PUT", path, [1])[0] == 400
    assert client.json("GET", "/api/cameras/3/adjustments")[0] == 409
    assert client.json("GET", "/api/cameras/4/adjustments")[0] == 404
