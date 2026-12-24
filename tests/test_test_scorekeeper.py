import io
import json
import threading
import urllib.request
from datetime import UTC, datetime, timedelta
from urllib.error import HTTPError

import pytest

from leagueling_darts_autoscore import Bed, Reporter, ReporterConfig, ReportStats, Score, Throw
from leagueling_darts_autoscore.test_scorekeeper import (
    Duplicate,
    FirstSeenAt,
    Gap,
    InOrder,
    Restarted,
    Scorekeeper,
    Unexpected,
    classify,
    make_server,
)

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def throw(sequence, second, board=1):
    return Throw(board, sequence, EPOCH + timedelta(seconds=second), Score(20, Bed.TREBLE))


def test_classifies_arrivals():
    run = [throw(1, 0), throw(2, 1), throw(3, 2)]
    assert classify([], throw(1, 0)) == InOrder()
    assert classify([], throw(9, 0)) == FirstSeenAt(9)
    assert classify(run, throw(4, 3)) == InOrder()
    assert classify(run, throw(5, 3)) == Gap(4, 4)
    assert classify(run, throw(7, 3)) == Gap(4, 6)
    assert classify(run, throw(3, 2)) == Duplicate()
    assert classify(run, throw(1, 0)) == Duplicate()
    assert classify(run, throw(1, 60)) == Restarted()
    assert classify(run, throw(2, 60)) == Unexpected(3)


@pytest.fixture
def scorekeeper():
    out = io.StringIO()
    sk = Scorekeeper(out=out)
    server = make_server("127.0.0.1", 0, sk)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    yield sk, out, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def post(url, data, content_type="application/json"):
    body = data if isinstance(data, bytes) else json.dumps(data).encode()
    request = urllib.request.Request(url, body, {"Content-Type": content_type}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=2) as response:
            return response.status
    except HTTPError as e:
        return e.code


def get(url):
    with urllib.request.urlopen(url, timeout=2) as response:
        return json.load(response)


def test_receives_throws_from_the_reporter(scorekeeper):
    sk, out, url = scorekeeper
    landed = datetime.now(UTC)
    with Reporter(ReporterConfig(3, url=url + "/score/{boardnumber}")) as reporter:
        sent = [reporter.report(Score(20, Bed.TREBLE), landed),
                reporter.report(Score(25, Bed.BULL), landed)]
    assert reporter.stats() == ReportStats(2, 2, 0)

    assert get(url + "/score/3") == [t.to_json() for t in sent]
    assert get(url + "/score/4") == []
    lines = out.getvalue().splitlines()
    assert lines[0].startswith("board 3   #1    T20    60  treble        landed ")
    assert lines[1].startswith("board 3   #2    BULL   50  bull          landed ")


def test_flags_gaps_duplicates_and_restarts(scorekeeper):
    sk, out, url = scorekeeper
    for t in [throw(1, 0), throw(2, 1), throw(2, 1), throw(5, 2), throw(1, 60)]:
        assert post(url + "/score/1", t.to_json()) == 204
    text = out.getvalue()
    assert "(duplicate of a Throw already received; ignored)" in text
    assert "!! missing #3-#4" in text
    assert "!! sequence restarted at #1" in text
    assert [t["sequence"] for t in get(url + "/score/1")] == [1, 2, 5, 1]


def test_rejects_invalid_requests(scorekeeper):
    sk, out, url = scorekeeper
    good = throw(1, 0).to_json()
    assert post(url + "/score/1", b"{", "application/json") == 400
    assert post(url + "/score/1", json.dumps(good).encode(), "text/plain") == 415
    assert post(url + "/score/1", {**good, "points": 20}) == 422
    assert post(url + "/score/2", good) == 400
    assert post(url + "/scores/1", good) == 404
    assert sk.throws(1) == []
    assert "board_number 1 in body doesn't match 2 in URL" in out.getvalue()


def test_simulated_failures(scorekeeper):
    sk, out, url = scorekeeper
    sk.fail_every = 2
    statuses = [post(url + "/score/1", throw(n, n).to_json()) for n in (1, 2, 2)]
    assert statuses == [204, 503, 204]
    assert len(sk.throws(1)) == 2
