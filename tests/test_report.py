"""Reporting client against a scripted in-process Scorekeeper."""

import logging
import socket
import time
from datetime import UTC, datetime

import pytest
from conftest import BOARD, Mock

from leagueling_darts_autoscore import (
    BULL,
    Bed,
    Reporter,
    ReporterConfig,
    ReportStats,
    Score,
    __version__,
)
from leagueling_darts_autoscore.report import ConfigError, is_retryable

T20 = Score(20, Bed.TREBLE)


def config(base_url, **kwargs):
    defaults = {"retry_window": 0.5, "request_timeout": 0.2}
    return ReporterConfig(BOARD, url=base_url + "/score/{boardid}", **{**defaults, **kwargs})


def now():
    return datetime.now(UTC)


# Configuration


def test_fills_in_the_board_id():
    assert ReporterConfig(BOARD).resolved_url() == f"http://localhost:12345/score/{BOARD}"
    config = ReporterConfig(BOARD, url="http://league.local/api/boards/{boardid}/throws?v=1")
    assert config.resolved_url() == f"http://league.local/api/boards/{BOARD}/throws?v=1"


def test_url_without_placeholder_is_used_as_is():
    assert ReporterConfig(BOARD, url="http://10.0.0.5/throws").resolved_url() == "http://10.0.0.5/throws"


@pytest.mark.parametrize(
    ("url", "host", "port"),
    [
        ("http://[::1]/score", "::1", 80),
        ("http://[::1]:12345/score", "::1", 12345),
        ("http://league.local/score", "league.local", 80),
    ],
)
def test_connects_to_the_host_and_port_in_the_url(url, host, port, monkeypatch):
    connected = []

    def connect(address, *args, **kwargs):
        connected.append(address)
        raise ConnectionRefusedError

    monkeypatch.setattr(socket, "create_connection", connect)
    with Reporter(ReporterConfig(BOARD, url=url, retry_window=0.05)) as reporter:
        reporter.report(T20, now())
    assert connected[0] == (host, port)


@pytest.mark.parametrize(
    "url",
    [
        "not a url",
        "localhost:12345/score",
        "http:///score/{boardid}",
        "http://localhost:port/score",
        "https://league.example/score/{boardid}",
        "ftp://league.example/score",
    ],
)
def test_rejects_bad_urls(url):
    with pytest.raises(ConfigError):
        ReporterConfig(BOARD, url=url).resolved_url()
    with pytest.raises(ConfigError):
        Reporter(ReporterConfig(BOARD, url=url))


def test_retryable_statuses():
    for status in (500, 502, 503, 408, 429):
        assert is_retryable(status), status
    for status in (400, 401, 404, 409, 422):
        assert not is_retryable(status), status


# Delivery


def test_delivers_throws_in_order_with_sequence_numbers(serve):
    mock, url = serve(Mock())
    landed = now()
    with Reporter(config(url)) as reporter:
        first = reporter.report(T20, landed)
        reporter.report(Score(BULL, Bed.BULL), landed)
        reporter.report(T20, landed)

    assert reporter.stats() == ReportStats(3, 3, 0)
    assert mock.accepted() == [1, 2, 3]
    received, _, headers = mock.requests[0]
    assert received == first
    assert received.board_id == BOARD
    assert received.timestamp == first.timestamp
    assert headers["Content-Type"] == "application/json"
    assert headers["User-Agent"] == f"leagueling_darts_autoscore/{__version__}"


def test_retries_server_errors_until_delivered(serve):
    mock, url = serve(Mock([503, 500, 429]))
    # Backoff is 100, 200, 400 ms, so the fourth attempt is at ~700 ms.
    reporter = Reporter(config(url, retry_window=2.0))
    reporter.report(T20, now())

    assert reporter.shutdown() == ReportStats(1, 1, 0)
    assert mock.attempts() == [1, 1, 1, 1]


def test_later_throws_wait_for_earlier_ones(serve):
    mock, url = serve(Mock([503, 503]))
    reporter = Reporter(config(url))
    for _ in range(3):
        reporter.report(T20, now())

    assert reporter.shutdown() == ReportStats(3, 3, 0)
    assert mock.attempts() == [1, 1, 1, 2, 3]
    assert mock.accepted() == [1, 2, 3]


def test_drops_throws_after_retry_window(serve, caplog):
    mock, url = serve(Mock(fallback=503))
    reporter = Reporter(config(url))

    start = time.monotonic()
    reporter.report(T20, now())
    reporter.report(T20, now())
    result = reporter.shutdown()
    elapsed = time.monotonic() - start

    assert result == ReportStats(2, 0, 2)
    assert len(mock.attempts()) > 2, mock.attempts()
    # Both windows run concurrently: the second Throw doesn't get a fresh
    # window after waiting behind the first.
    assert 0.5 <= elapsed < 0.9, elapsed
    assert mock.accepted() == []
    drops = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(drops) == 2
    assert "HTTP 503" in drops[0]
    assert "waited behind earlier Throws" in drops[1]


def test_delivery_resumes_after_a_drop(serve):
    mock, url = serve(Mock([503] * 4 + [204]))
    # The first Throw uses up its window on 503s; the second gets the rest.
    reporter = Reporter(config(url, retry_window=0.6))
    reporter.report(T20, now())
    time.sleep(0.7)
    reporter.report(T20, now())

    assert reporter.shutdown() == ReportStats(2, 1, 1)
    assert mock.accepted() == [2]


def test_rejected_throws_are_not_retried(serve, caplog):
    mock, url = serve(Mock([400]))
    reporter = Reporter(config(url))
    reporter.report(T20, now())
    reporter.report(T20, now())

    assert reporter.shutdown() == ReportStats(2, 1, 1)
    assert mock.attempts() == [1, 2]
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "HTTP 400: scripted 400" in errors[0]


def test_slow_scorekeeper_is_retried_after_request_timeout(serve):
    mock, url = serve(Mock([(204, 0.4)]))
    reporter = Reporter(config(url, retry_window=2.0))
    reporter.report(T20, now())

    assert reporter.shutdown() == ReportStats(1, 1, 0)
    # The retry arrives while the slow first request is still being handled:
    # the Scorekeeper sees the same Throw twice and must de-duplicate.
    assert mock.attempts() == [1, 1]


def test_unreachable_scorekeeper_drops_after_window():
    # Grab a free port, then close it so nothing is listening.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    reporter = Reporter(config(f"http://127.0.0.1:{port}"))
    start = time.monotonic()
    reporter.report(T20, now())

    assert reporter.shutdown() == ReportStats(1, 0, 1)
    assert time.monotonic() - start >= 0.5


def test_report_never_blocks(serve):
    _, url = serve(Mock([(204, 0.3)] * 3))
    reporter = Reporter(config(url, retry_window=2.0, request_timeout=1.0))
    start = time.monotonic()
    for _ in range(3):
        reporter.report(T20, now())
    assert time.monotonic() - start < 0.1
    assert reporter.shutdown() == ReportStats(3, 3, 0)


def test_stats_track_pending_throws(serve):
    _, url = serve(Mock(fallback=503))
    reporter = Reporter(config(url))
    reporter.report(T20, now())
    reporter.report(T20, now())

    stats = reporter.stats()
    assert stats == ReportStats(2, 0, 0)
    assert stats.pending == 2
    assert reporter.shutdown().pending == 0


def test_no_reports_after_shutdown(serve):
    _, url = serve(Mock())
    reporter = Reporter(config(url))
    reporter.shutdown()
    with pytest.raises(RuntimeError):
        reporter.report(T20, now())
    assert reporter.shutdown() == ReportStats(0, 0, 0)
