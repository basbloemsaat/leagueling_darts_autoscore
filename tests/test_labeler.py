import math
import threading

import cv2
import numpy as np
import pytest
from conftest import write_recording
from drawn_board import camera, draw
from test_calibration import VIEW, project, seen
from test_labels import CHANGES
from test_web import Client

from leagueling_darts_autoscore.calibration import CALIBRATION_POINTS
from leagueling_darts_autoscore.cli import main
from leagueling_darts_autoscore.geometry import position_of
from leagueling_darts_autoscore.score import Bed, Score
from leagueling_darts_autoscore.web.labeler import difference_image, make_label_server


@pytest.fixture
def serve():
    servers = []

    def start(root):
        server = make_label_server("127.0.0.1", 0, root)
        threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
        servers.append(server)
        return Client(f"http://127.0.0.1:{server.server_address[1]}")

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture
def client(tmp_path, serve):
    write_recording(tmp_path / "recordings" / "board3-a", changes=CHANGES)
    write_recording(tmp_path / "recordings" / "board3-b")
    return serve(tmp_path / "recordings")


def decode(body):
    return cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)


def test_page(client):
    status, headers, body = client.request("GET", "/")
    assert status == 200 and b"<title>leagueling darts autoscore labeling</title>" in body


def test_lists_recordings_with_their_progress(client, tmp_path):
    status, listing = client.json("GET", "/api/recordings")
    assert status == 200
    assert [r["name"] for r in listing] == ["board3-a", "board3-b"]
    assert listing[0]["progress"] == {"throws": 0, "unfinished": 0, "to_review": 3, "complete": False}
    assert listing[0]["frames"] == 12

    write_recording(tmp_path / "recordings" / "board3-c")  # unpacked while labeling
    assert len(client.json("GET", "/api/recordings")[1]) == 3


def test_info(client):
    status, info = client.json("GET", "/api/recordings/board3-a")
    assert status == 200
    assert info["slots"] == 3
    assert info["point_diameter"] == 2.0  # the page draws the circle this wide
    assert info["frames"]["count"] == 12 and info["frames"]["t"][4] == 1.0
    assert info["frames"]["numbers"] == list(range(1, 13)) and not info["compacted"]
    assert info["frames"]["missing"] == [[], [], list(range(1, 13))]
    assert [(d["before"], d["after"], d["kind"]) for d in info["detected"]] == [
        (3, 4, "throw"), (6, 8, "throw"), (9, 11, "takeout")]
    assert client.json("GET", "/api/recordings/nope")[0] == 404
    assert client.json("GET", "/api/recordings/..")[0] == 404


def test_labeling(client, tmp_path):
    name = "/api/recordings/board3-a"
    status, labels = client.json("GET", name + "/labels")
    assert status == 200 and labels["progress"]["to_review"] == 3

    change = {"before": 6, "after": 8, "kind": "throw",
              "throws": [{"segment": 20, "bed": "treble", "tips": [[30, 25], "hidden", None]}]}
    status, labels = client.json("PUT", name + "/changes", change)
    assert status == 200
    assert labels["progress"] == {"throws": 1, "unfinished": 0, "to_review": 2, "complete": False}
    assert labels["items"][1]["label"]["throws"][0]["tips"] == [[30, 25], "hidden", None]
    assert (tmp_path / "recordings" / "board3-a" / "labels.json").exists()

    status, labels = client.json("PUT", name + "/complete", {"complete": True})
    assert status == 200 and labels["complete"]
    assert client.json("PUT", name + "/complete", {"complete": "yes"})[0] == 400

    status, labels = client.json("DELETE", name + "/changes/6-8")
    assert status == 200 and labels["progress"]["throws"] == 0

    status, data = client.json("PUT", name + "/changes", {**change, "kind": "takeout"})
    assert status == 400 and "if and only if" in data["error"]
    assert client.json("PUT", name + "/changes", [1, 2])[0] == 400
    assert client.json("PUT", name + "/changes", change, headers={"Content-Type": "text/plain"})[0] == 415


def test_calibrating_and_locating(client):
    name = "/api/recordings/board3-a"
    status, labels = client.json("PUT", name + "/calibrations/1", {"frame": 1, "points": [list(p) for p in seen()]})
    assert status == 200
    assert labels["calibrations"][0][0]["problem"] is None

    x, y = project(VIEW, position_of(Score(16, Bed.DOUBLE)))
    status, located = client.json("GET", f"{name}/locate?frame=8&camera=1&x={x}&y={y}")
    assert status == 200
    assert located["score"] == {"segment": 16, "bed": "double"}
    assert client.json("GET", f"{name}/locate?frame=8&camera=1&x=1")[0] == 400
    assert client.json("GET", f"{name}/locate?frame=8&camera=1&x=nan&y=1")[0] == 400
    assert client.json("GET", f"{name}/locate?frame=99&camera=1&x=1&y=1")[0] == 400

    status, labels = client.json("DELETE", name + "/calibrations/1/1")
    assert status == 200 and labels["calibrations"][0] == []
    assert client.json("PUT", name + "/calibrations/4", {"frame": 1, "points": [None] * 20})[0] == 400


def test_calibrating_by_colours(client, tmp_path):
    true = camera()
    cv2.imwrite(str(tmp_path / "recordings" / "board3-a" / "cam1" / "000002.jpg"), draw(true, wires=1.5))
    path = "/api/recordings/board3-a/calibrations/1/find"
    twenty = list(true.to_image(position_of(Score(20, Bed.OUTER_SINGLE))))
    status, labels = client.json("POST", path, {"frame": 2, "twenty": twenty})
    assert status == 200
    [found] = labels["calibrations"][0]
    assert found["frame"] == 2 and found["accepted"] == [] and found["problem"] is None
    assert max(math.dist(p, true.to_image(q)) for p, q in zip(found["points"], CALIBRATION_POINTS, strict=True)) < 1

    # The middle of the bull, clicked as a check, stays when it's done again.
    bull = list(true.to_image((0, 0)))
    client.json("PUT", "/api/recordings/board3-a/calibrations/1", {**found, "bull": bull})
    status, labels = client.json("POST", path, {"frame": 2, "twenty": twenty})
    assert status == 200
    assert labels["calibrations"][0][0]["bull"] == bull and labels["calibrations"][0][0]["bull_off"] < 0.5

    one = list(true.to_image(position_of(Score(1, Bed.OUTER_SINGLE))))
    status, data = client.json("POST", path, {"frame": 2, "twenty": one})
    assert status == 400 and "black Segment" in data["error"]
    status, data = client.json("POST", path, {"frame": 1, "twenty": twenty})  # no board in this one
    assert status == 400 and "weren't found" in data["error"]
    assert client.json("POST", path, {"frame": 2, "twenty": [1, None]})[0] == 400
    assert client.json("POST", path, {"frame": 99, "twenty": twenty})[0] == 400
    assert client.json("POST", path.replace("/1/", "/3/"), {"frame": 2, "twenty": twenty})[0] == 400  # no images
    assert client.json("POST", path.replace("/1/", "/9/"), {"frame": 2, "twenty": twenty})[0] == 400


def test_images(client):
    name = "/api/recordings/board3-a"
    status, headers, body = client.request("GET", name + "/frames/7/1.jpg")
    assert status == 200 and headers["Content-Type"] == "image/jpeg"
    assert "max-age" in headers["Cache-Control"]
    assert decode(body).shape == (48, 64, 3)
    assert client.json("GET", name + "/frames/7/3.jpg")[0] == 400  # camera 3 recorded nothing
    assert client.json("GET", name + "/frames/99/1.jpg")[0] == 400

    status, _, body = client.request("GET", name + "/difference/6/8/1.jpg")
    assert status == 200
    image = decode(body)
    assert image[25, 30].max() > 150  # the new dart stays bright
    assert image[5, 5].max() < 30  # the rest is dimmed


def test_difference_image_tints_what_changed():
    before = np.full((10, 10, 3), 100, np.uint8)
    after = before.copy()
    after[2:4, 2:4] = 200
    out = difference_image(before, after)
    assert tuple(out[0, 0]) == (35, 35, 35)
    b, g, r = out[3, 3]
    assert b > g and r > g


def test_other_sites_cannot_change_labels(client):
    headers = {"Origin": "http://evil.example"}
    change = {"before": 3, "after": 4, "kind": "none"}
    assert client.json("PUT", "/api/recordings/board3-a/changes", change, headers=headers)[0] == 403
    rebinding = {"Host": "evil.example:12346"}
    assert client.json("GET", "/api/recordings", headers=rebinding)[0] == 403


def test_a_single_recording(tmp_path, serve):
    client = serve(write_recording(tmp_path / "board3-only", changes=CHANGES))
    assert [r["name"] for r in client.json("GET", "/api/recordings")[1]] == ["board3-only"]
    assert client.json("GET", "/api/recordings/board3-only/labels")[0] == 200
    assert client.json("GET", "/api/recordings/other/labels")[0] == 404


def test_summary_command(tmp_path, capsys):
    write_recording(tmp_path / "board3-a", changes=CHANGES)
    write_recording(tmp_path / "board3-b", changes=CHANGES[:1])
    main(["label", "--summary", str(tmp_path)])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["Recording", "Throws", "unfinished", "to", "review"]
    assert lines[1].split() == ["board3-a", "0", "0", "3"]
    assert lines[3].split() == ["total", "0", "0", "4"]
    with pytest.raises(SystemExit, match="no Recordings"):
        main(["label", "--summary", str(tmp_path / "board3-a" / "cam1")])
