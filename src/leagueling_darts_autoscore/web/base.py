"""Plumbing shared by leagueling darts autoscore's web servers: routing, JSON, and the checks
that stop other web pages from using them.

Requests that change something must send JSON (if they have a body) and
must not come from another site. Requests must also be addressed to an IP
address or a local name, so another site can't pose as this one by pointing
its own domain name here (DNS rebinding).
"""

from __future__ import annotations

import ipaddress
import json
import logging
import re
import socket
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from typing import Any, ClassVar
from urllib.parse import parse_qs, urlsplit

log = logging.getLogger(__name__)

MAX_BODY = 64 * 1024
IDLE_TIMEOUT = 30.0
"""Seconds a client may keep the server waiting, for a request or while taking the answer."""
MAX_CONNECTIONS = 200
"""Connections open at once; more are closed straight away. Each takes a thread
and a file descriptor, which the engine needs for cameras and Recordings too."""
LOCAL_DOMAINS = (".local", ".localhost", ".lan", ".home", ".home.arpa", ".internal")
"""Domains that nobody can register on the internet."""


class HTTPError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


Route = tuple[str, re.Pattern[str], str, bool]  # method, path, handler name, admin only


class BaseHandler(BaseHTTPRequestHandler):
    """Dispatches each request to the first of ``routes`` that matches it."""

    routes: ClassVar[list[Route]] = []
    server_version = "leagueling_darts_autoscore"
    protocol_version = "HTTP/1.1"
    timeout = IDLE_TIMEOUT

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_PUT(self) -> None:
        self._dispatch("PUT")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")

    # Hooks for subclasses

    def error_status(self, error: Exception) -> HTTPStatus | None:
        """The status for an exception whose message is meant for a person, or
        None for an unexpected one."""
        return None

    def _logged_in(self) -> bool:
        """Whether the request may use routes that are admin only."""
        return False

    # Plumbing

    def _dispatch(self, method: str) -> None:
        url = urlsplit(self.path)
        self.query = parse_qs(url.query)
        self._body_read = False
        self._responded = False
        try:
            self._check_host()
            allowed = []
            for route_method, pattern, name, admin_only in self.routes:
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
            self._send_failure(str(e), e.status)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):  # the client went away
            self.close_connection = True
        except Exception as e:
            status = self.error_status(e)
            if status is not None:
                self._send_failure(str(e), status)
                return
            log.exception("%s %s failed", method, self.path)
            self._send_failure("internal error, see the leagueling darts autoscore log",
                               HTTPStatus.INTERNAL_SERVER_ERROR)

    def _send_failure(self, message: str, status: HTTPStatus) -> None:
        if self._responded:
            # An answer was already under way. Cut it short, so the client can
            # tell it's incomplete, rather than adding an error message to it.
            self.close_connection = True
            return
        self._send_json({"error": message}, status)

    def send_response(self, code: int, message: str | None = None) -> None:
        self._responded = True
        super().send_response(code, message)

    def _check_host(self) -> None:
        host = self.headers.get("Host")
        if host and not is_local_host(host):
            raise HTTPError(HTTPStatus.FORBIDDEN,
                            "open leagueling darts autoscore by the computer's IP address or its local name")

    def _check_same_origin(self) -> None:
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            raise HTTPError(HTTPStatus.FORBIDDEN, "requests from other sites are not allowed")

    def _content_length(self) -> int:
        text = (self.headers.get("Content-Length") or "0").strip()
        if not (text.isascii() and text.isdigit()):  # a negative length would mean: read until the client stops
            raise HTTPError(HTTPStatus.BAD_REQUEST, "invalid Content-Length")
        if len(text) > 18 or int(text) > MAX_BODY:
            raise HTTPError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request too large")
        return int(text)

    def _skip_body(self) -> None:
        """Reads a body nobody asked for, so the connection can be used for
        the next request; if it's too large for that, the connection is closed."""
        if self._body_read:
            return
        self._body_read = True
        try:
            self.rfile.read(self._content_length())
        except HTTPError:
            self.close_connection = True

    def _json_body(self) -> Any:
        body = self.rfile.read(self._content_length())
        self._body_read = True
        if self.headers.get_content_type() != "application/json":
            raise HTTPError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send JSON")
        try:
            return json.loads(body)
        except ValueError as e:
            raise HTTPError(HTTPStatus.BAD_REQUEST, f"invalid JSON: {e}") from None

    def _json_body_dict(self) -> dict[str, Any]:
        data = self._json_body()
        if not isinstance(data, dict):
            raise HTTPError(HTTPStatus.BAD_REQUEST, "send a JSON object")
        return data

    def _send(self, body: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK,
              headers: dict[str, str] | None = None, cache_control: str = "no-store") -> None:
        self._skip_body()
        self.send_response(status)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, data: Any, status: HTTPStatus = HTTPStatus.OK, headers: dict[str, str] | None = None) -> None:
        self._send(json.dumps(data).encode(), "application/json", status, headers)

    def _send_page(self, name: str) -> None:
        html = files("leagueling_darts_autoscore.web").joinpath(name).read_bytes()
        self._send(html, "text/html; charset=utf-8")

    def log_message(self, format: str, *args: object) -> None:
        log.debug("%s %s", self.address_string(), format % args)


class BaseServer(ThreadingHTTPServer):
    """Answers each connection in a thread of its own, up to ``MAX_CONNECTIONS`` at once."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], handler: type[BaseHandler]) -> None:
        self._free = threading.BoundedSemaphore(MAX_CONNECTIONS)
        if ":" in address[0]:
            self.address_family = socket.AF_INET6
        super().__init__(address, handler)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._free.acquire(blocking=False):
            log.debug("too many connections: refused one from %s", client_address[0])
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:  # its thread didn't start
            self._free.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._free.release()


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
