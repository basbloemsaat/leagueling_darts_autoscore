"""Reporting client: pushes each Throw to the Scorekeeper, best-effort.

See ADR 0006 and ``docs/scorekeeper-api.md``. Throws are POSTed one at a time,
in order, from a background thread. A Throw that can't be delivered is retried
for ``ReporterConfig.retry_window`` seconds (counted from when it was reported)
and then logged and dropped. Throws behind it wait their turn, and their own
windows keep running while they wait, so a Scorekeeper outage never produces a
burst of stale Throws once it recovers. A Throw is never retracted or amended.
"""

from __future__ import annotations

import http.client
import json
import logging
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import NamedTuple
from urllib.parse import urlsplit

from leagueling_darts_autoscore._version import __version__
from leagueling_darts_autoscore.board_id import short_board_id
from leagueling_darts_autoscore.score import Score
from leagueling_darts_autoscore.throw import Throw

log = logging.getLogger(__name__)

BOARD_ID_PLACEHOLDER = "{boardid}"
"""Placeholder in ``ReporterConfig.url`` that is replaced by the Board ID."""

DEFAULT_URL = "http://localhost:12344/score/{boardid}"
"""Default Scorekeeper URL: the test Scorekeeper on the same machine."""

USER_AGENT = f"leagueling_darts_autoscore/{__version__}"

INITIAL_BACKOFF = 0.1
MAX_BACKOFF = 1.0

# A deadline this close counts as passed: not worth another request, and it
# keeps sleep/clock jitter from producing a last attempt with a ~0 s timeout.
_DEADLINE_SLACK = 0.001

_MAX_LOGGED_BODY = 500


class ConfigError(ValueError):
    """The Reporter can't be started with this configuration."""


class _Target(NamedTuple):
    url: str
    host: str
    port: int
    path: str


@dataclass(frozen=True, slots=True)
class ReporterConfig:
    board_id: str
    url: str = DEFAULT_URL
    """Where to POST Throws. ``{boardid}`` is replaced by the Board ID."""
    retry_window: float = 5.0
    """Seconds after being reported that a Throw may still be delivered. After
    that it's stale (likely to be credited to the wrong player) and is dropped."""
    request_timeout: float = 2.0
    """Socket timeout in seconds for a single HTTP request, further capped by
    what is left of the retry window."""

    def resolved_url(self) -> str:
        """The URL with the Board ID filled in, if it's a valid ``http://`` URL."""
        return self._target().url

    def _target(self) -> _Target:
        raw = self.url.replace(BOARD_ID_PLACEHOLDER, self.board_id)
        parts = urlsplit(raw)
        try:
            host, port = parts.hostname, parts.port
        except ValueError as e:
            raise ConfigError(f"invalid Scorekeeper URL {raw!r}: {e}") from None
        if not parts.scheme or not host:
            raise ConfigError(f"invalid Scorekeeper URL {raw!r}: expected http://host[:port]/path")
        if parts.scheme != "http":
            raise ConfigError(
                f"unsupported Scorekeeper URL scheme {parts.scheme!r}: only http:// is supported"
            )
        path = parts.path or "/"
        if parts.query:
            path += "?" + parts.query
        # Always give a port: without one, http.client takes the end of an IPv6 address for it.
        return _Target(raw, host, port or http.client.HTTP_PORT, path)


@dataclass(frozen=True, slots=True)
class ReportStats:
    """Counts of Throws by what happened to them."""

    reported: int
    delivered: int
    dropped: int

    @property
    def pending(self) -> int:
        """Reported, but not yet delivered or dropped."""
        return self.reported - self.delivered - self.dropped


class _Queued(NamedTuple):
    throw: Throw
    deadline: float  # time.monotonic()


_STOP = object()


class Reporter:
    """Delivers Throws for one Board from a background thread.

    ``report`` never blocks on the network and may be called from any thread.
    Call ``shutdown`` (or use the Reporter as a context manager) to wait for
    queued Throws to be delivered or dropped; otherwise they are lost when the
    process exits.
    """

    def __init__(self, config: ReporterConfig) -> None:
        self._target = config._target()
        self._board_id = config.board_id
        self._retry_window = config.retry_window
        self._request_timeout = config.request_timeout
        self._queue: queue.SimpleQueue[_Queued | object] = queue.SimpleQueue()
        # Held while handing out a sequence number and enqueuing, so Throws
        # enter the queue in sequence order. Also guards the counters.
        self._lock = threading.Lock()
        self._last_sequence = 0
        self._delivered = 0
        self._dropped = 0
        self._stopped = False
        self._thread = threading.Thread(
            target=self._run, name=f"reporter-board-{short_board_id(config.board_id)}", daemon=True
        )
        self._thread.start()

    @property
    def url(self) -> str:
        return self._target.url

    def report(self, score: Score, landed_at: datetime) -> Throw:
        """Queues a Throw for delivery and returns it."""
        with self._lock:
            if self._stopped:
                raise RuntimeError("Reporter has been shut down")
            throw = Throw(self._board_id, self._last_sequence + 1, landed_at, score)
            self._last_sequence = throw.sequence
            if self._thread.is_alive():
                self._queue.put(_Queued(throw, time.monotonic() + self._retry_window))
            else:  # only if the worker died, which _run tries hard to prevent
                log.error("dropped Throw #%d %s: reporter is not running", throw.sequence, throw.score)
                self._dropped += 1
        return throw

    def stats(self) -> ReportStats:
        with self._lock:
            return ReportStats(self._last_sequence, self._delivered, self._dropped)

    def shutdown(self) -> ReportStats:
        """Stops accepting Throws and waits until every queued Throw has been
        delivered or dropped. This takes at most about the retry window."""
        with self._lock:
            if not self._stopped:
                self._stopped = True
                self._queue.put(_STOP)
        self._thread.join()
        return self.stats()

    def __enter__(self) -> Reporter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.shutdown()

    def _run(self) -> None:
        while (item := self._queue.get()) is not _STOP:
            assert isinstance(item, _Queued)
            try:
                delivered = self._deliver(item)
            except Exception:
                log.exception("dropped Throw #%d: unexpected error", item.throw.sequence)
                delivered = False
            with self._lock:
                if delivered:
                    self._delivered += 1
                else:
                    self._dropped += 1

    def _deliver(self, item: _Queued) -> bool:
        """Tries to deliver one Throw until it succeeds, is rejected, or its
        deadline passes. Returns whether it was delivered."""
        throw = item.throw
        body = json.dumps(throw.to_json()).encode()
        backoff = INITIAL_BACKOFF
        attempts = 0
        last_failure = "waited behind earlier Throws"

        while True:
            now = time.monotonic()
            remaining = item.deadline - now
            if remaining <= _DEADLINE_SLACK:
                log.warning(
                    "dropped Throw #%d %s: not delivered within %g s after %d attempt(s) (%s)",
                    throw.sequence, throw.score, self._retry_window, attempts, last_failure,
                )
                return False

            attempts += 1
            try:
                status, response = self._post(body, min(self._request_timeout, remaining))
            except (OSError, http.client.HTTPException) as e:
                failure = _describe(e)
            else:
                if 200 <= status < 300:
                    if attempts == 1:
                        log.debug("delivered Throw #%d %s", throw.sequence, throw.score)
                    else:
                        log.info(
                            "delivered Throw #%d %s after %d attempts",
                            throw.sequence, throw.score, attempts,
                        )
                    return True
                if not is_retryable(status):
                    text = response.decode("utf-8", "replace").strip()[:_MAX_LOGGED_BODY]
                    log.error(
                        "dropped Throw #%d %s: Scorekeeper rejected it with HTTP %d: %s",
                        throw.sequence, throw.score, status, text,
                    )
                    return False
                failure = f"HTTP {status}"

            log.debug("delivering Throw #%d failed (attempt %d), will retry: %s",
                      throw.sequence, attempts, failure)
            last_failure = failure
            time.sleep(max(0.0, min(now + backoff, item.deadline) - time.monotonic()))
            backoff = min(backoff * 2, MAX_BACKOFF)

    def _post(self, body: bytes, timeout: float) -> tuple[int, bytes]:
        target = self._target
        conn = http.client.HTTPConnection(target.host, target.port, timeout=timeout)
        try:
            conn.request(
                "POST",
                target.path,
                body=body,
                headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
            )
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()


def is_retryable(status: int) -> bool:
    """Server trouble that may go away. Other 4xx responses mean the
    Scorekeeper understood the request and refused it, so sending it again
    won't help."""
    return status >= 500 or status in (408, 429)


def _describe(e: BaseException) -> str:
    if isinstance(e, TimeoutError):
        return "timed out"
    return str(e) or type(e).__name__
