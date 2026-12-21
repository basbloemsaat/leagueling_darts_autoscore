"""The engine's local web interface (ADR 0009): status for anyone on the
venue network, and settings and Recordings for whoever knows the admin
password.

    GET    /                                the page itself
    GET    /api/status                      engine status, as JSON
    GET    /api/settings                    current settings
    PUT    /api/settings                    change settings; omitted ones stay as they are (admin)
    GET    /api/devices                     cameras that can be assigned
    GET    /api/cameras/{slot}/preview.jpg  latest frame of camera 1-3
    GET    /api/recordings                  every Recording
    POST   /api/recordings                  start a Recording         (admin)
    POST   /api/recordings/stop             stop it                   (admin)
    GET    /api/recordings/{name}.tar       download a Recording      (admin)
    DELETE /api/recordings/{name}           delete a Recording        (admin)
    POST   /api/admin/setup                 choose the first password
    POST   /api/admin/login
    POST   /api/admin/logout
    POST   /api/admin/password              change the password       (admin)

Requests that change something must send JSON (if they have a body) and
must not come from another site; together with a SameSite=Strict cookie that
stops other web pages from making changes on an admin's behalf. Requests must
also be addressed to an IP address or a local name, so another site can't
pose as this one by pointing its own domain name here (DNS rebinding).
"""

from __future__ import annotations

import ipaddress
import json
import logging
import re
import socket
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from typing import Any
from urllib.parse import parse_qs, urlsplit

import cv2

from ochewatch.camera import list_devices
from ochewatch.engine import Engine, EngineError, NotFound
from ochewatch.recording import write_tar
from ochewatch.settings import CAMERA_SLOTS, RESOLUTIONS, Settings, SettingsError, format_resolution
from ochewatch.web.auth import SESSION_TTL, Admin, AuthError, TooManyAttempts

log = logging.getLogger(__name__)

COOKIE = "ochewatch_session"
MAX_BODY = 64 * 1024
PREVIEW_WIDTH = 640
LOCAL_DOMAINS = (".local", ".localhost", ".lan", ".home", ".home.arpa", ".internal")
"""Domains that nobody can register on the internet."""


class HTTPError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


Route = tuple[str, re.Pattern[str], str, bool]  # method, path, handler name, admin only

ROUTES: list[Route] = [
    ("GET", re.compile(r"/"), "route_page", False),
    ("GET", re.compile(r"/api/status"), "route_get_status", False),
    ("GET", re.compile(r"/api/settings"), "route_get_settings", False),
    ("PUT", re.compile(r"/api/settings"), "route_put_settings", True),
    ("GET", re.compile(r"/api/devices"), "route_get_devices", False),
    ("GET", re.compile(r"/api/cameras/(\d+)/preview\.jpg"), "route_get_preview", False),
    ("GET", re.compile(r"/api/recordings"), "route_get_recordings", False),
    ("POST", re.compile(r"/api/recordings"), "route_start_recording", True),
    ("POST", re.compile(r"/api/recordings/stop"), "route_stop_recording", True),
    ("GET", re.compile(r"/api/recordings/([^/]+)\.tar"), "route_download_recording", True),
    ("DELETE", re.compile(r"/api/recordings/([^/]+)"), "route_delete_recording", True),
    ("POST", re.compile(r"/api/admin/setup"), "route_setup", False),
    ("POST", re.compile(r"/api/admin/login"), "route_login", False),
    ("POST", re.compile(r"/api/admin/logout"), "route_logout", False),
    ("POST", re.compile(r"/api/admin/password"), "route_change_password", True),
]


class Handler(BaseHTTPRequestHandler):
    server: WebServer
    server_version = "ochewatch"
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_PUT(self) -> None:
        self._dispatch("PUT")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")

    # Plumbing

    def _dispatch(self, method: str) -> None:
        url = urlsplit(self.path)
        self.query = parse_qs(url.query)
        self._body_read = False
        try:
            self._check_host()
            allowed = []
            for route_method, pattern, name, admin_only in ROUTES:
                match = pattern.fullmatch(url.path)
                if not match:
                    continue
                if route_method != method:
                    allowed.append(route_method)
                    continue
                if method != "GET":
                    self._check_same_origin()
                if admin_only and not self._logged_in():
                    raise HTTPError(HTTPStatus.UNAUTHORIZED, "log in as admin first")
                getattr(self, name)(*match.groups())
                return
            if allowed:
                raise HTTPError(HTTPStatus.METHOD_NOT_ALLOWED, f"use {' or '.join(allowed)}")
            raise HTTPError(HTTPStatus.NOT_FOUND, "not found")
        except HTTPError as e:
            self._send_json({"error": str(e)}, e.status)
        except NotFound as e:
            self._send_json({"error": str(e)}, HTTPStatus.NOT_FOUND)
        except EngineError as e:
            self._send_json({"error": str(e)}, HTTPStatus.CONFLICT)
        except TooManyAttempts as e:
            self._send_json({"error": str(e)}, HTTPStatus.TOO_MANY_REQUESTS)
        except (SettingsError, AuthError) as e:
            self._send_json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            log.exception("%s %s failed", method, self.path)
            self._send_json({"error": "internal error, see the ochewatch log"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _check_host(self) -> None:
        host = self.headers.get("Host")
        if host and not is_local_host(host):
            raise HTTPError(HTTPStatus.FORBIDDEN, "open ochewatch by the computer's IP address or its local name")

    def _check_same_origin(self) -> None:
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            raise HTTPError(HTTPStatus.FORBIDDEN, "requests from other sites are not allowed")

    def _json_body(self) -> Any:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            raise HTTPError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request too large")
        body = self.rfile.read(length)
        self._body_read = True
        if self.headers.get_content_type() != "application/json":
            raise HTTPError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send JSON")
        try:
            return json.loads(body)
        except ValueError as e:
            raise HTTPError(HTTPStatus.BAD_REQUEST, f"invalid JSON: {e}") from None

    def _token(self) -> str | None:
        try:
            cookie = SimpleCookie(self.headers.get("Cookie", ""))
        except CookieError:
            return None
        morsel = cookie.get(COOKIE)
        return morsel.value if morsel else None

    def _logged_in(self) -> bool:
        return self.server.admin.is_logged_in(self._token())

    def _session_cookie(self, token: str | None) -> str:
        if token is None:
            return f"{COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict"
        return f"{COOKIE}={token}; Path=/; Max-Age={SESSION_TTL}; HttpOnly; SameSite=Strict"

    def _send(self, body: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK,
              headers: dict[str, str] | None = None) -> None:
        if not self._body_read and self.headers.get("Content-Length"):
            self.rfile.read(min(int(self.headers["Content-Length"]), MAX_BODY))  # keep the connection usable
            self._body_read = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, data: Any, status: HTTPStatus = HTTPStatus.OK, headers: dict[str, str] | None = None) -> None:
        self._send(json.dumps(data).encode(), "application/json", status, headers)

    def log_message(self, format: str, *args: object) -> None:
        log.debug("%s %s", self.address_string(), format % args)

    # Pages and status

    def route_page(self) -> None:
        html = files("ochewatch.web").joinpath("index.html").read_bytes()
        self._send(html, "text/html; charset=utf-8")

    def route_get_status(self) -> None:
        status = self.server.engine.status()
        status["admin"] = {"password_set": self.server.admin.password_set, "logged_in": self._logged_in()}
        self._send_json(status)

    def route_get_settings(self) -> None:
        self._send_json({
            **self.server.engine.settings.to_dict(),
            "choices": {"resolutions": [format_resolution(r) for r in RESOLUTIONS]},
        })

    def route_put_settings(self) -> None:
        data = self._json_body()
        if isinstance(data, dict):
            data.pop("choices", None)
        settings = Settings.from_dict(data, base=self.server.engine.settings)
        self.server.engine.update_settings(settings)
        self._send_json(settings.to_dict())

    def route_get_devices(self) -> None:
        self._send_json([{"path": d.path, "name": d.name} for d in list_devices()])

    def route_get_preview(self, slot: str) -> None:
        index = int(slot) - 1
        if not 0 <= index < CAMERA_SLOTS:
            raise HTTPError(HTTPStatus.NOT_FOUND, f"cameras are numbered 1 to {CAMERA_SLOTS}")
        frame = self.server.engine.latest_frame(index)
        if frame is None:
            raise HTTPError(HTTPStatus.SERVICE_UNAVAILABLE, "no image from this camera")
        image = frame.image
        try:
            width = int(self.query.get("width", [PREVIEW_WIDTH])[0])
        except ValueError:
            width = PREVIEW_WIDTH
        width = max(80, min(width, image.shape[1]))
        if width < image.shape[1]:
            height = round(image.shape[0] * width / image.shape[1])
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ok:
            raise HTTPError(HTTPStatus.INTERNAL_SERVER_ERROR, "could not encode the image")
        self._send(jpeg.tobytes(), "image/jpeg")

    # Recordings

    def route_get_recordings(self) -> None:
        self._send_json([r.to_json() for r in self.server.engine.recordings()])

    def route_start_recording(self) -> None:
        name = self.server.engine.start_recording()
        self._send_json({"name": name}, HTTPStatus.CREATED)

    def route_stop_recording(self) -> None:
        self._send_json(self.server.engine.stop_recording().to_json())

    def route_download_recording(self, name: str) -> None:
        path = self.server.engine.recording_path(name)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/x-tar")
        self.send_header("Content-Disposition", f'attachment; filename="ochewatch-{path.name}.tar"')
        self.send_header("Connection", "close")  # the length isn't known up front
        self.end_headers()
        self.close_connection = True
        write_tar(path, self.wfile)

    def route_delete_recording(self, name: str) -> None:
        self.server.engine.delete_recording(name)
        self._send(b"", "text/plain", HTTPStatus.NO_CONTENT)

    # Admin

    def route_setup(self) -> None:
        token = self.server.admin.set_first_password(_text(self._json_body_dict(), "password"))
        log.info("admin password set from %s", self.address_string())
        self._send_json({"logged_in": True}, headers={"Set-Cookie": self._session_cookie(token)})

    def route_login(self) -> None:
        password = _text(self._json_body_dict(), "password")
        token = self.server.admin.login(password)
        if token is None:
            log.warning("failed admin login from %s", self.address_string())
            raise HTTPError(HTTPStatus.UNAUTHORIZED, "wrong password")
        self._send_json({"logged_in": True}, headers={"Set-Cookie": self._session_cookie(token)})

    def route_logout(self) -> None:
        self.server.admin.logout(self._token())
        self._send_json({"logged_in": False}, headers={"Set-Cookie": self._session_cookie(None)})

    def route_change_password(self) -> None:
        body = self._json_body_dict()
        token = self.server.admin.change_password(_text(body, "current"), _text(body, "new"))
        self._send_json({"logged_in": True}, headers={"Set-Cookie": self._session_cookie(token)})

    def _json_body_dict(self) -> dict[str, Any]:
        data = self._json_body()
        if not isinstance(data, dict):
            raise HTTPError(HTTPStatus.BAD_REQUEST, "send a JSON object")
        return data


def is_local_host(host: str) -> bool:
    """Whether a Host header names this computer in a way that a website on
    the internet can't: an IP address, a name without a domain, a name in a
    local domain, or this computer's own full name."""
    try:
        name = (urlsplit(f"//{host}").hostname or "").removesuffix(".")
    except ValueError:
        return False
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        pass
    if not name:
        return False
    return "." not in name or name.endswith(LOCAL_DOMAINS) or name == socket.gethostname().lower()


def _text(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str):
        raise HTTPError(HTTPStatus.BAD_REQUEST, f"{key} is missing")
    return value


class WebServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], engine: Engine, admin: Admin) -> None:
        self.engine = engine
        self.admin = admin
        if ":" in address[0]:
            self.address_family = socket.AF_INET6
        super().__init__(address, Handler)


def make_server(host: str, port: int, engine: Engine, admin: Admin) -> WebServer:
    """Port 0 picks a free port. Call ``serve_forever`` to run it."""
    return WebServer((host, port), engine, admin)

