"""The engine's local web interface (ADR 0009): status for anyone on the
venue network, and settings and Recordings for whoever knows the admin
password.

    GET    /                                the page itself
    GET    /api/status                      engine status, as JSON
    GET    /api/settings                    current settings
    PUT    /api/settings                    change settings; omitted ones stay as they are (admin)
    GET    /api/devices                     cameras that can be assigned
    GET    /api/cameras/{slot}/preview.jpg  latest frame of camera 1-3
    GET    /api/cameras/{slot}/adjustments  what can be adjusted about its image, and how it is now
    PUT    /api/cameras/{slot}/adjustments  {"exposure": 150, "focus": null, ...}: fix at a value, or
                                            leave to the camera; omitted ones stay as they are (admin)
    PUT    /api/cameras/{slot}/calibration  {"points": [[x, y], null, ...]}, clicked by hand (admin)
    DELETE /api/cameras/{slot}/calibration  forget its Calibration          (admin)
    PUT    /api/cameras/{slot}/twenty       {"point": [x, y]}: the 20 was clicked there; calibrate by the
                                            board's colours (admin)
    POST   /api/calibration                 calibrate every camera automatically (admin)
    GET    /api/recordings                  every Recording, and whether it's being compacted
    POST   /api/recordings                  start a Recording         (admin)
    POST   /api/recordings/stop             stop it                   (admin)
    GET    /api/recordings/{name}.tar       download a Recording      (admin)
    POST   /api/recordings/{name}/compact   compact a Recording       (admin)
    DELETE /api/recordings/{name}           delete a Recording        (admin)
    POST   /api/admin/setup                 choose the first password
    POST   /api/admin/login
    POST   /api/admin/logout
    POST   /api/admin/password              change the password       (admin)

Requests that change something must send JSON and must not come from
another site (see ``leagueling_darts_autoscore.web.base``); together with a SameSite=Strict
cookie that stops other web pages from making changes on an admin's behalf.
"""

from __future__ import annotations

import logging
import math
import re
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from typing import Any

import cv2

from leagueling_darts_autoscore.calibration import CalibrationError, Pixel
from leagueling_darts_autoscore.camera import list_devices
from leagueling_darts_autoscore.engine import Engine, EngineError, NotFound
from leagueling_darts_autoscore.recording import RecordingTar
from leagueling_darts_autoscore.settings import CAMERA_SLOTS, RESOLUTIONS, Settings, SettingsError, format_resolution
from leagueling_darts_autoscore.web.auth import SESSION_TTL, Admin, AuthError, TooManyAttempts
from leagueling_darts_autoscore.web.base import BaseHandler, BaseServer, HTTPError, Route, is_local_host

__all__ = ["Handler", "WebServer", "is_local_host", "make_server"]

log = logging.getLogger(__name__)

COOKIE = "leagueling_darts_autoscore_session"
DOWNLOAD_TIMEOUT = 300.0
"""Seconds a download may stall, while someone chooses where to save it, say."""

ROUTES: list[Route] = [
    ("GET", re.compile(r"/"), "route_page", False),
    ("GET", re.compile(r"/api/status"), "route_get_status", False),
    ("GET", re.compile(r"/api/settings"), "route_get_settings", False),
    ("PUT", re.compile(r"/api/settings"), "route_put_settings", True),
    ("GET", re.compile(r"/api/devices"), "route_get_devices", False),
    ("GET", re.compile(r"/api/cameras/(\d+)/preview\.jpg"), "route_get_preview", False),
    ("GET", re.compile(r"/api/cameras/(\d+)/adjustments"), "route_get_adjustments", False),
    ("PUT", re.compile(r"/api/cameras/(\d+)/adjustments"), "route_put_adjustments", True),
    ("PUT", re.compile(r"/api/cameras/(\d+)/calibration"), "route_put_calibration", True),
    ("DELETE", re.compile(r"/api/cameras/(\d+)/calibration"), "route_delete_calibration", True),
    ("PUT", re.compile(r"/api/cameras/(\d+)/twenty"), "route_put_twenty", True),
    ("POST", re.compile(r"/api/calibration"), "route_calibrate", True),
    ("GET", re.compile(r"/api/recordings"), "route_get_recordings", False),
    ("POST", re.compile(r"/api/recordings"), "route_start_recording", True),
    ("POST", re.compile(r"/api/recordings/stop"), "route_stop_recording", True),
    ("GET", re.compile(r"/api/recordings/([^/]+)\.tar"), "route_download_recording", True),
    ("DELETE", re.compile(r"/api/recordings/([^/]+)"), "route_delete_recording", True),
    ("POST", re.compile(r"/api/recordings/([^/]+)/compact"), "route_compact_recording", True),
    ("POST", re.compile(r"/api/admin/setup"), "route_setup", False),
    ("POST", re.compile(r"/api/admin/login"), "route_login", False),
    ("POST", re.compile(r"/api/admin/logout"), "route_logout", False),
    ("POST", re.compile(r"/api/admin/password"), "route_change_password", True),
]


class Handler(BaseHandler):
    server: WebServer
    routes = ROUTES

    def error_status(self, error: Exception) -> HTTPStatus | None:
        if isinstance(error, NotFound):
            return HTTPStatus.NOT_FOUND
        if isinstance(error, EngineError):
            return HTTPStatus.CONFLICT
        if isinstance(error, TooManyAttempts):
            return HTTPStatus.TOO_MANY_REQUESTS
        if isinstance(error, (SettingsError, AuthError, CalibrationError)):
            return HTTPStatus.BAD_REQUEST
        return None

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

    # Pages and status

    def route_page(self) -> None:
        self._send_page("index.html")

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
        index = _slot(slot)
        frame = self.server.engine.latest_frame(index)
        if frame is None:
            raise HTTPError(HTTPStatus.SERVICE_UNAVAILABLE, "no image from this camera")
        ok, jpeg = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ok:
            raise HTTPError(HTTPStatus.INTERNAL_SERVER_ERROR, "could not encode the image")
        self._send(jpeg.tobytes(), "image/jpeg")

    def route_get_adjustments(self, slot: str) -> None:
        self._send_json([c.to_json() for c in self.server.engine.camera_controls(_slot(slot))])

    def route_put_adjustments(self, slot: str) -> None:
        controls = self.server.engine.adjust_camera(_slot(slot), self._json_body_dict())
        self._send_json([c.to_json() for c in controls])

    # Calibration

    def route_put_calibration(self, slot: str) -> None:
        index = _slot(slot)
        points = self._json_body_dict().get("points")
        if not isinstance(points, list):
            raise HTTPError(HTTPStatus.BAD_REQUEST, "points must be a list")
        calibration = self.server.engine.calibrate_by_hand(index, [_pixel(p) for p in points])
        self._send_json(calibration.to_json())

    def route_delete_calibration(self, slot: str) -> None:
        self.server.engine.forget_calibration(_slot(slot))
        self._send(b"", "text/plain", HTTPStatus.NO_CONTENT)

    def route_put_twenty(self, slot: str) -> None:
        index = _slot(slot)
        point = _pixel(self._json_body_dict().get("point"))
        if point is None:
            raise HTTPError(HTTPStatus.BAD_REQUEST, "point is missing")
        self._send_json(self.server.engine.calibrate_with_twenty(index, point).to_json())

    def route_calibrate(self) -> None:
        self.server.engine.calibrate_now()
        self._send_json({"calibrating": True}, HTTPStatus.ACCEPTED)

    # Recordings

    def route_get_recordings(self) -> None:
        saving = set(self.server.engine.saving())
        compacting = set(self.server.engine.compacting())
        downloading = set(self.server.engine.downloads())
        self._send_json([{**r.to_json(), "saving": r.name in saving, "compacting": r.name in compacting,
                          "downloading": r.name in downloading}
                         for r in self.server.engine.recordings()])

    def route_start_recording(self) -> None:
        name = self.server.engine.start_recording()
        self._send_json({"name": name}, HTTPStatus.CREATED)

    def route_stop_recording(self) -> None:
        self._send_json(self.server.engine.stop_recording().to_json())

    def route_download_recording(self, name: str) -> None:
        with self.server.engine.downloading(name) as path:
            tar = RecordingTar(path)
            self.connection.settimeout(DOWNLOAD_TIMEOUT)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/x-tar")
            self.send_header("Content-Disposition",
                             f'attachment; filename="leagueling_darts_autoscore-{path.name}.tar"')
            # With this, a browser can tell a download that was cut short from a complete one.
            self.send_header("Content-Length", str(tar.size))
            self.send_header("Connection", "close")
            self.end_headers()
            tar.write(self.wfile)

    def route_compact_recording(self, name: str) -> None:
        self.server.engine.compact_recording(name)
        self._send_json({"compacting": self.server.engine.compacting()}, HTTPStatus.ACCEPTED)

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


def _slot(slot: str) -> int:
    index = int(slot) - 1
    if not 0 <= index < CAMERA_SLOTS:
        raise HTTPError(HTTPStatus.NOT_FOUND, f"cameras are numbered 1 to {CAMERA_SLOTS}")
    return index


def _pixel(value: Any) -> Pixel | None:
    if value is None:
        return None
    if (isinstance(value, list) and len(value) == 2
            and all(isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) for v in value)):
        return float(value[0]), float(value[1])
    raise HTTPError(HTTPStatus.BAD_REQUEST, f"a point must be [x, y] or null, got {value!r}")


def _text(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str):
        raise HTTPError(HTTPStatus.BAD_REQUEST, f"{key} is missing")
    return value


class WebServer(BaseServer):
    def __init__(self, address: tuple[str, int], engine: Engine, admin: Admin) -> None:
        self.engine = engine
        self.admin = admin
        super().__init__(address, Handler)


def make_server(host: str, port: int, engine: Engine, admin: Admin) -> WebServer:
    """Port 0 picks a free port. Call ``serve_forever`` to run it."""
    return WebServer((host, port), engine, admin)

