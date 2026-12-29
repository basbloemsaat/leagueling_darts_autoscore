"""Test Scorekeeper: receives Throws over HTTP and prints them.

Stands in for the league software during development. It checks every Throw
against the wire format, reports gaps, duplicates and engine restarts in the
sequence numbers, and can simulate a slow or failing Scorekeeper to exercise
the reporting client's retries.

    POST /score/{boardid}   receive a Throw (see docs/scorekeeper-api.md)
    GET  /score/{boardid}   every Throw received for that Board, as JSON
"""

from __future__ import annotations

import argparse
import json
import re
import socket
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from leagueling_darts_autoscore._parsing import listen_address
from leagueling_darts_autoscore.board_id import BoardIdError, parse_board_id, short_board_id
from leagueling_darts_autoscore.throw import Throw

_PATH = re.compile(r"^/score/([^/]+)/?$")


# How a received Throw relates to the ones received since the engine last started.


@dataclass(frozen=True)
class InOrder:
    """The next sequence number, or #1 from a Board we haven't heard from."""


@dataclass(frozen=True)
class FirstSeenAt:
    """The first Throw from this Board, but not #1."""

    sequence: int


@dataclass(frozen=True)
class Gap:
    """Throws were skipped (dropped by the engine after failing to deliver)."""

    first: int
    last: int


@dataclass(frozen=True)
class Duplicate:
    """Identical to a Throw already received (a retry after a lost response)."""


@dataclass(frozen=True)
class Restarted:
    """Back to #1: the engine restarted."""


@dataclass(frozen=True)
class Unexpected:
    """A lower sequence number that isn't a duplicate or a restart."""

    last: int


Arrival = InOrder | FirstSeenAt | Gap | Duplicate | Restarted | Unexpected


def classify(run: Sequence[Throw], throw: Throw) -> Arrival:
    """How ``throw`` relates to ``run``, the Throws received since the engine last started."""
    seq = throw.sequence
    if not run:
        return InOrder() if seq == 1 else FirstSeenAt(seq)
    last = run[-1].sequence
    if seq == last + 1:
        return InOrder()
    if seq > last + 1:
        return Gap(last + 1, seq - 1)
    if throw in run:
        return Duplicate()
    if seq == 1:
        return Restarted()
    return Unexpected(last)


@dataclass
class _BoardLog:
    throws: list[Throw] = field(default_factory=list)
    run_start: int = 0
    """Index in ``throws`` where the current engine run started."""


class Scorekeeper:
    """State shared by all request handlers."""

    def __init__(self, fail_every: int | None = None, delay: float = 0.0, out=None) -> None:
        self.fail_every = fail_every if fail_every and fail_every > 0 else None
        self.delay = delay
        self.out = out if out is not None else sys.stdout
        self._lock = threading.Lock()
        self._boards: dict[str, _BoardLog] = {}
        self._posts = 0

    def print(self, line: str) -> None:
        with self._lock:
            print(line, file=self.out, flush=True)

    def next_post(self) -> int:
        with self._lock:
            self._posts += 1
            return self._posts

    def throws(self, board: str) -> list[Throw]:
        with self._lock:
            log = self._boards.get(board)
            return list(log.throws) if log else []

    def receive(self, throw: Throw) -> None:
        """Records a valid Throw and prints it, with any gap, duplicate or restart."""
        with self._lock:
            log = self._boards.setdefault(throw.board_id, _BoardLog())
            arrival = classify(log.throws[log.run_start :], throw)
            lines = [_format_throw(throw)]
            pad = " " * 10
            match arrival:
                case FirstSeenAt(seq):
                    lines.append(
                        f"{pad}(first Throw seen from this Board is #{seq}; "
                        "earlier ones were sent before we started)"
                    )
                case Gap(first, last) if first == last:
                    lines.append(f"{pad}!! missing #{first}")
                case Gap(first, last):
                    lines.append(f"{pad}!! missing #{first}-#{last}")
                case Duplicate():
                    lines.append(f"{pad}(duplicate of a Throw already received; ignored)")
                case Restarted():
                    lines.append(f"{pad}!! sequence restarted at #1: engine restarted?")
                    log.run_start = len(log.throws)
                case Unexpected(last):
                    lines.append(f"{pad}!! out of order: #{throw.sequence} after #{last}")
            if not isinstance(arrival, Duplicate):
                log.throws.append(throw)
            print("\n".join(lines), file=self.out, flush=True)


def _format_throw(throw: Throw) -> str:
    latency_ms = round((datetime.now(UTC) - throw.timestamp).total_seconds() * 1000)
    landed = throw.timestamp.astimezone().strftime("%H:%M:%S.%f")[:-3]
    score = throw.score
    return (
        f"board {short_board_id(throw.board_id)} #{throw.sequence:<4} {str(score):<5} {score.points:>3}  "
        f"{score.bed.label:<13} landed {landed}  ({latency_ms} ms ago)"
    )


class _Handler(BaseHTTPRequestHandler):
    server: _Server
    server_version = "leagueling_darts_autoscore-test-scorekeeper"

    def do_POST(self) -> None:
        sk = self.server.scorekeeper
        board = self._board()
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        if board is None:
            return

        n = sk.next_post()
        time.sleep(sk.delay)
        if sk.fail_every and n % sk.fail_every == 0:
            sk.print(f"board {short_board_id(board)} POST #{n}: simulated failure, answering 503")
            self._send(HTTPStatus.SERVICE_UNAVAILABLE)
            return

        content_type = self.headers.get_content_type()
        if content_type != "application/json":
            self._reject(board, HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                         f"expected Content-Type application/json, got {content_type}")
            return
        try:
            data = json.loads(body)
        except ValueError as e:
            self._reject(board, HTTPStatus.BAD_REQUEST, f"invalid JSON: {e}")
            return
        try:
            throw = Throw.from_json(data)
        except ValueError as e:
            self._reject(board, HTTPStatus.UNPROCESSABLE_ENTITY, f"invalid Throw: {e}")
            return
        if throw.board_id != board:
            self._reject(board, HTTPStatus.BAD_REQUEST,
                         f"board_id {throw.board_id} in body doesn't match {board} in URL")
            return

        sk.receive(throw)
        self._send(HTTPStatus.NO_CONTENT)

    def do_GET(self) -> None:
        board = self._board()
        if board is None:
            return
        throws = [t.to_json() for t in self.server.scorekeeper.throws(board)]
        self._send(HTTPStatus.OK, json.dumps(throws, indent=2) + "\n", "application/json")

    def _board(self) -> str | None:
        """The Board ID in the path, or None after answering 404."""
        if match := _PATH.match(self.path.split("?", 1)[0]):
            try:
                return parse_board_id(match.group(1))
            except BoardIdError as e:
                self._send(HTTPStatus.NOT_FOUND, f"not found: {e}\n")
                return None
        self._send(HTTPStatus.NOT_FOUND, "not found: use /score/{boardid}\n")
        return None

    def _reject(self, board: str, status: HTTPStatus, message: str) -> None:
        self.server.scorekeeper.print(f"board {short_board_id(board)} !! rejected: {message}")
        self._send(status, message + "\n")

    def _send(self, status: HTTPStatus, body: str = "", content_type: str = "text/plain") -> None:
        data = body.encode()
        self.send_response(status)
        if status != HTTPStatus.NO_CONTENT:
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if data:
            self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        pass  # every request is already reported in our own format


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], scorekeeper: Scorekeeper) -> None:
        self.scorekeeper = scorekeeper
        if ":" in address[0]:
            self.address_family = socket.AF_INET6
        super().__init__(address, _Handler)


def make_server(host: str, port: int, scorekeeper: Scorekeeper) -> ThreadingHTTPServer:
    """A server for ``scorekeeper``; call ``serve_forever`` to run it. Port 0 picks a free port."""
    return _Server((host, port), scorekeeper)


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="test-scorekeeper",
        description="Test Scorekeeper: receives Throws from leagueling darts autoscore and prints them.",
    )
    parser.add_argument(
        "--listen", type=listen_address, default=("127.0.0.1", 12344), metavar="HOST:PORT",
        help="address to listen on (default 127.0.0.1:12344); "
        "use 0.0.0.0:12344 to accept Throws from other machines",
    )
    parser.add_argument(
        "--fail-every", type=_positive, metavar="N",
        help="answer every Nth POST with 503 Service Unavailable, to exercise retries",
    )
    parser.add_argument(
        "--delay-ms", type=int, default=0, metavar="MS",
        help="wait this long before answering each POST, to simulate a slow Scorekeeper",
    )
    args = parser.parse_args(argv)

    scorekeeper = Scorekeeper(fail_every=args.fail_every, delay=max(0, args.delay_ms) / 1000)
    server = make_server(*args.listen, scorekeeper)
    host, port = server.server_address[:2]
    print(f"test Scorekeeper listening on http://{host}:{port}/score/{{boardid}}", flush=True)
    if n := scorekeeper.fail_every:
        print(f"simulating failure: POST #{n}, #{2 * n}, #{3 * n}, ... get 503", flush=True)
    if args.delay_ms > 0:
        print(f"simulating slowness: {args.delay_ms} ms per POST", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
