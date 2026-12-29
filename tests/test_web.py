import http.client
import io
import json
import socket
import tarfile
import threading
import time
import urllib.request
from http.cookiejar import CookieJar
from urllib.error import HTTPError

import cv2
import numpy as np
import pytest
from conftest import BOARD, wait_for, write_recording
from drawn_board import camera, draw

from leagueling_darts_autoscore.web import auth, base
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
    assert data["board_id"] == BOARD
    assert data["admin"] == {"password_set": False, "logged_in": False}
    assert len(data["cameras"]) == 3


def test_settings_are_public_but_changing_them_is_not(client):
    status, data = client.json("GET", "/api/settings")
    assert status == 200
    assert "board_id" not in data  # only the installer changes it
    assert data["cameras"]["devices"] == ["cam-a", "cam-b", ""]
    assert "1280x720" in data["choices"]["resolutions"]
    assert client.json("PUT", "/api/settings", {"recordings": {"compact": False}})[0] == 401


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
    status, data = client.json("PUT", "/api/settings", {"recordings": {"compact": False}, "scorekeeper": {"url": "http://10.1.1.1/s"}})
    assert status == 200
    assert data["recordings"]["compact"] is False
    assert data["cameras"]["devices"] == ["cam-a", "cam-b", ""]  # left as they were
    assert engine.settings.compact_recordings is False
    assert engine.settings.scorekeeper_url == "http://10.1.1.1/s"

    status, data = client.json("PUT", "/api/settings", {"scorekeeper": {"url": "https://x"}})
    assert status == 400
    assert "only http://" in data["error"]
    assert client.json("PUT", "/api/settings", {"recordings": {"compact": True}},
                       headers={"Content-Type": "text/plain"})[0] == 415


def test_other_sites_cannot_make_changes(client):
    client.admin()
    status, data = client.json("PUT", "/api/settings", {"recordings": {"compact": False}}, headers={"Origin": "http://evil.example"})
    assert status == 403
    status, _ = client.json("PUT", "/api/settings", {"recordings": {"compact": False}}, headers={"Origin": client.base})
    assert status == 200


def test_other_domain_names_are_refused(client):
    # DNS rebinding: the browser believes evil.example is this server, so Origin and Host agree.
    headers = {"Host": "evil.example:12345", "Origin": "http://evil.example:12345"}
    assert client.json("POST", "/api/admin/setup", {"password": "takeover123"}, headers=headers)[0] == 403
    assert client.json("GET", "/api/status", headers=headers)[0] == 403
    assert client.json("GET", "/api/status")[1]["admin"]["password_set"] is False


def test_local_host_names(monkeypatch):
    monkeypatch.setattr(base.socket, "gethostname", lambda: "Board3.venue.example")
    for host in ("192.168.1.20:12345", "10.0.0.5", "[fe80::1]:12345", "localhost:12345", "board3", "Board3.local:12345",
                 "board3.lan", "board3.home.arpa", "board3.local.", "board3.venue.example:12345"):
        assert web.is_local_host(host), host
    for host in ("evil.example", "board3.evil.example:12345", "192.168.1.20.evil.example", "local.example",
                 "[::1", ":12345"):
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
    assert status == 200 and int(headers["Content-Length"]) == len(body)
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
    assert status == 202 and data == {"calibrating": True}


def test_clicking_the_20(client, engine):
    true = camera()
    path = "/api/cameras/1/twenty"
    body = {"point": list(true.to_image((0, 134)))}
    assert client.json("PUT", path, body)[0] == 401
    client.admin()
    wait_for(lambda: engine.latest_frame(0))
    engine.fake_cameras.by_device("cam-a").image = draw(true)
    status, data = client.json("PUT", path, body)
    assert status == 200 and data["method"] == "colours" and data["size"] == [1280, 720]
    status, data = client.json("GET", "/api/status")
    assert data["cameras"][0]["calibration"]["twenty_known"]

    status, data = client.json("PUT", path, {"point": list(true.to_image((41, 127)))})  # that's 1
    assert status == 400 and "black Segment" in data["error"]
    assert client.json("PUT", path, {})[0] == 400
    assert client.json("PUT", path, {"point": [1, "x"]})[0] == 400
    assert client.json("PUT", "/api/cameras/3/twenty", body)[0] == 409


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
    assert client.json("PUT", "/api/settings", {"recordings": {"compact": False}})[0] == 200
    assert engine.settings.adjustments == {"cam-a": {"exposure": 150}}
    assert client.json("PUT", path, {"exposure": 9999})[0] == 400
    assert client.json("PUT", path, {"zoom": 1})[0] == 400
    assert client.json("PUT", path, [1])[0] == 400
    assert client.json("GET", "/api/cameras/3/adjustments")[0] == 409
    assert client.json("GET", "/api/cameras/4/adjustments")[0] == 404


# Clients that misbehave


def connect(client):
    host, port = client.base.removeprefix("http://").split(":")
    return socket.create_connection((host, int(port)), timeout=5)


def read_all(connection):
    """Everything the server sends until it closes the connection; times out if it doesn't."""
    data = b""
    while chunk := connection.recv(65536):
        data += chunk
    return data


def post(length):
    return (f"POST /api/admin/login HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
            f"Content-Length: {length}\r\n\r\n").encode()


@pytest.mark.parametrize("length, status", [("-1", 400), ("abc", 400), ("+5", 400), ("65537", 413), ("9" * 5000, 413)])
def test_a_body_of_unusable_length_is_never_read(client, length, status):
    for request in (post(length), post(length).replace(b"/login", b"/logout")):  # logging out doesn't look at the body
        with connect(client) as connection:
            connection.sendall(request)
            answer = read_all(connection)  # without sending a body, or closing our side
        if b"/login" in request:
            assert answer.startswith(f"HTTP/1.1 {status} ".encode())
        assert b"\r\nConnection: close\r\n" in answer


def test_a_connection_can_be_used_again_after_a_body_that_wasnt_needed(client):
    connection = http.client.HTTPConnection(client.base.removeprefix("http://"), timeout=5)
    for _ in range(2):
        connection.request("POST", "/api/recordings", b"x" * 1000, {"Content-Type": "application/json"})
        response = connection.getresponse()
        assert response.status == 401 and response.read()
        assert response.getheader("Connection") is None
    connection.close()


def test_clients_that_keep_the_server_waiting_are_disconnected(client, monkeypatch):
    assert web.Handler.timeout == base.IDLE_TIMEOUT
    monkeypatch.setattr(web.Handler, "timeout", 0.2)
    for sent in (b"", b"GET / HT", post(10) + b"half"):
        with connect(client) as connection:
            connection.sendall(sent)
            assert read_all(connection) == b""


def test_only_so_many_connections_at_once(engine, tmp_path, monkeypatch):
    monkeypatch.setattr(base, "MAX_CONNECTIONS", 2)
    server = web.make_server("127.0.0.1", 0, engine, Admin(tmp_path / "admin-password"))
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    client = Client(f"http://127.0.0.1:{server.server_address[1]}")
    try:
        first, second = connect(client), connect(client)
        with connect(client) as third:
            assert read_all(third) == b""
        first.close()
        second.close()

        def answers():
            try:
                return client.request("GET", "/api/status")[0] == 200
            except OSError:
                return False
        wait_for(answers)  # there's room again
    finally:
        server.shutdown()
        server.server_close()


def test_a_recording_cant_be_deleted_or_compacted_during_a_download(client, engine, monkeypatch):
    client.admin()
    directory = write_recording(engine.recordings_dir / "board3-test")
    started, go_on = threading.Event(), threading.Event()
    write = web.RecordingTar.write

    def slow_write(self, out):
        started.set()
        assert go_on.wait(5)
        write(self, out)

    monkeypatch.setattr(web.RecordingTar, "write", slow_write)
    result = []
    download = threading.Thread(target=lambda: result.append(client.request("GET", "/api/recordings/board3-test.tar")))
    download.start()
    assert started.wait(5)
    status, data = client.json("DELETE", "/api/recordings/board3-test")
    assert status == 409 and "being downloaded" in data["error"]
    status, data = client.json("POST", "/api/recordings/board3-test/compact")
    assert status == 409 and "being downloaded" in data["error"]
    go_on.set()
    download.join()

    status, _, body = result[0]
    assert status == 200
    with tarfile.open(fileobj=io.BytesIO(body)) as tar:
        files = set(tar.getnames())
    assert files == {f"board3-test/{p.relative_to(directory)}" for p in directory.rglob("*")
                     if p.is_file() and p.name != "downloaded"}
    wait_for(lambda: client.request("DELETE", "/api/recordings/board3-test")[0] == 204)


def test_a_download_that_fails_halfway_is_seen_to_be_incomplete(client, engine, monkeypatch):
    client.admin()
    write_recording(engine.recordings_dir / "board3-test")

    def broken_write(self, out):
        out.write(b"x" * 1000)
        raise OSError("the disk broke")

    monkeypatch.setattr(web.RecordingTar, "write", broken_write)
    with pytest.raises(http.client.IncompleteRead) as e:
        client.request("GET", "/api/recordings/board3-test.tar")
    assert e.value.partial == b"x" * 1000  # and no error message in the middle of the file
    wait_for(lambda: client.json("GET", "/api/status")[1]["downloading"] == [])
    assert client.json("GET", "/api/recordings")[1][0]["downloaded"] is None
    wait_for(lambda: client.request("DELETE", "/api/recordings/board3-test")[0] == 204)


def test_a_downloaded_recording_is_marked(client, engine):
    client.admin()
    write_recording(engine.recordings_dir / "board3-test")
    write_recording(engine.recordings_dir / "board3-other")

    def downloaded():
        return {r["name"]: r["downloaded"] for r in client.json("GET", "/api/recordings")[1]}

    assert downloaded() == {"board3-test": None, "board3-other": None}
    revision = client.json("GET", "/api/status")[1]["recordings_revision"]
    first = client.request("GET", "/api/recordings/board3-test.tar")[2]
    wait_for(lambda: client.json("GET", "/api/status")[1]["recordings_revision"] > revision)
    assert downloaded()["board3-test"] and downloaded()["board3-other"] is None
    assert client.json("GET", "/api/status")[1]["downloading"] == []
    assert client.request("GET", "/api/recordings/board3-test.tar")[2] == first  # the mark isn't in it

    wait_for(lambda: not engine.downloads())
    engine.compact_recording("board3-test")
    wait_for(lambda: not engine.compacting())
    assert downloaded()["board3-test"]
