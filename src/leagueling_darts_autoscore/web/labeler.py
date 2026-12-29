"""The labeling tool's web server (``leagueling_darts_autoscore label``, see ADR 0010). It runs
on the labeler's own computer and serves a Recording, or every Recording in a
directory, together with their Labels.

    GET    /                                                   the page itself
    GET    /api/recordings                                     every Recording, with labeling progress
    GET    /api/recordings/{name}                              what doesn't change: frames, detected changes
    GET    /api/recordings/{name}/labels                       the Labels and what follows from them
    PUT    /api/recordings/{name}/complete                     {"complete": true} once it's all labeled
    PUT    /api/recordings/{name}/changes                      label a change, replacing any label for its frames
    DELETE /api/recordings/{name}/changes/{before}-{after}     forget a change's label
    PUT    /api/recordings/{name}/calibrations/{camera}        {"frame": 17, "points": [[x, y], null, ...]}
    POST   /api/recordings/{name}/calibrations/{camera}/find   {"frame": 17, "twenty": [x, y]}: by the board's colours,
                                                               given where the 20 is
    DELETE /api/recordings/{name}/calibrations/{camera}/{frame}
    GET    /api/recordings/{name}/locate?frame=&camera=&x=&y=  what a tip at that pixel would be
    GET    /api/recordings/{name}/frames/{frame}/{camera}.jpg  a recorded image
    GET    /api/recordings/{name}/difference/{before}/{after}/{camera}.jpg
                                                               the after image, with what changed highlighted

Cameras are numbered from 1. Every request that changes the Labels answers
with the Labels, as ``GET .../labels`` does. There's no password, so by
default the server only listens on 127.0.0.1.
"""

from __future__ import annotations

import logging
import math
import re
import threading
from http import HTTPStatus
from pathlib import Path

import cv2
import numpy as np

from leagueling_darts_autoscore.labels import LabelError, RecordingLabels
from leagueling_darts_autoscore.recording import METADATA, RecordingError, find, list_recordings
from leagueling_darts_autoscore.web.base import BaseHandler, BaseServer, HTTPError, Route

log = logging.getLogger(__name__)

IMAGE_CACHE = "private, max-age=86400"
"""Recorded images never change."""
DIFFERENCE_THRESHOLD = 20
"""Grey levels a pixel must change by to be highlighted."""

_NAME = r"/api/recordings/([^/]+)"
ROUTES: list[Route] = [
    ("GET", re.compile(r"/"), "route_page", False),
    ("GET", re.compile(r"/api/recordings"), "route_list", False),
    ("GET", re.compile(_NAME), "route_info", False),
    ("GET", re.compile(_NAME + r"/labels"), "route_labels", False),
    ("PUT", re.compile(_NAME + r"/complete"), "route_complete", False),
    ("PUT", re.compile(_NAME + r"/changes"), "route_put_change", False),
    ("DELETE", re.compile(_NAME + r"/changes/(\d+)-(\d+)"), "route_delete_change", False),
    ("PUT", re.compile(_NAME + r"/calibrations/(\d+)"), "route_put_calibration", False),
    ("POST", re.compile(_NAME + r"/calibrations/(\d+)/find"), "route_find_calibration", False),
    ("DELETE", re.compile(_NAME + r"/calibrations/(\d+)/(\d+)"), "route_delete_calibration", False),
    ("GET", re.compile(_NAME + r"/locate"), "route_locate", False),
    ("GET", re.compile(_NAME + r"/frames/(\d+)/(\d+)\.jpg"), "route_frame", False),
    ("GET", re.compile(_NAME + r"/difference/(\d+)/(\d+)/(\d+)\.jpg"), "route_difference", False),
]


class LabelHandler(BaseHandler):
    server: LabelServer
    routes = ROUTES

    def error_status(self, error: Exception) -> HTTPStatus | None:
        if isinstance(error, LabelError):
            return HTTPStatus.BAD_REQUEST
        if isinstance(error, RecordingError):
            return HTTPStatus.NOT_FOUND
        return None

    def route_page(self) -> None:
        self._send_page("label.html")

    def route_list(self) -> None:
        listing = []
        for name in self.server.names():
            try:
                recording = self.server.recording(name)
            except (RecordingError, LabelError) as e:
                listing.append({"name": name, "error": str(e)})
                continue
            m = recording.metadata
            listing.append({"name": name, "board_number": m.get("board_number"), "started": m.get("started"),
                            "frames": len(recording.frames), "progress": recording.progress().to_json()})
        self._send_json(listing)

    def route_info(self, name: str) -> None:
        self._send_json(self.server.recording(name).info())

    def route_labels(self, name: str) -> None:
        self._send_json(self.server.recording(name).state())

    def route_complete(self, name: str) -> None:
        recording = self.server.recording(name)
        complete = self._json_body_dict().get("complete")
        if not isinstance(complete, bool):
            raise HTTPError(HTTPStatus.BAD_REQUEST, "complete must be true or false")
        recording.set_complete(complete)
        self._send_json(recording.state())

    def route_put_change(self, name: str) -> None:
        recording = self.server.recording(name)
        recording.put_change(self._json_body())
        self._send_json(recording.state())

    def route_delete_change(self, name: str, before: str, after: str) -> None:
        recording = self.server.recording(name)
        recording.delete_change(int(before), int(after))
        self._send_json(recording.state())

    def route_put_calibration(self, name: str, camera: str) -> None:
        recording = self.server.recording(name)
        recording.put_calibration(int(camera) - 1, self._json_body())
        self._send_json(recording.state())

    def route_find_calibration(self, name: str, camera: str) -> None:
        recording = self.server.recording(name)
        body = self._json_body_dict()
        twenty = body.get("twenty")
        if not (isinstance(twenty, list) and len(twenty) == 2 and all(
                isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) for v in twenty)):
            raise HTTPError(HTTPStatus.BAD_REQUEST, "twenty must be [x, y]")
        recording.find_calibration(int(camera) - 1, body.get("frame"), (float(twenty[0]), float(twenty[1])))
        self._send_json(recording.state())

    def route_delete_calibration(self, name: str, camera: str, frame: str) -> None:
        recording = self.server.recording(name)
        recording.delete_calibration(int(camera) - 1, int(frame))
        self._send_json(recording.state())

    def route_locate(self, name: str) -> None:
        recording = self.server.recording(name)
        try:
            frame, camera = (int(self.query[k][0]) for k in ("frame", "camera"))
            x, y = (float(self.query[k][0]) for k in ("x", "y"))
        except (KeyError, ValueError):
            raise HTTPError(HTTPStatus.BAD_REQUEST, "give frame, camera, x and y") from None
        if not (math.isfinite(x) and math.isfinite(y)):
            raise HTTPError(HTTPStatus.BAD_REQUEST, "x and y must be numbers")
        self._send_json(recording.locate(frame, camera - 1, x, y))

    def route_frame(self, name: str, frame: str, camera: str) -> None:
        path = self.server.recording(name).image_path(int(frame), int(camera) - 1)
        try:
            body = path.read_bytes()
        except FileNotFoundError:
            raise HTTPError(HTTPStatus.NOT_FOUND, f"{path.name} of camera {camera} is missing") from None
        self._send(body, "image/jpeg", cache_control=IMAGE_CACHE)

    def route_difference(self, name: str, before: str, after: str, camera: str) -> None:
        recording = self.server.recording(name)
        slot = int(camera) - 1
        images = [cv2.imread(str(recording.image_path(int(f), slot)), cv2.IMREAD_COLOR) for f in (before, after)]
        if any(image is None for image in images):
            raise HTTPError(HTTPStatus.NOT_FOUND, f"an image of camera {camera} is missing")
        if images[0].shape != images[1].shape:
            raise HTTPError(HTTPStatus.CONFLICT, "the two images aren't the same size")
        ok, jpeg = cv2.imencode(".jpg", difference_image(*images), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise HTTPError(HTTPStatus.INTERNAL_SERVER_ERROR, "could not encode the image")
        self._send(jpeg.tobytes(), "image/jpeg", cache_control=IMAGE_CACHE)


def difference_image(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """``after``, dimmed where it's the same as ``before`` and tinted where it
    changed, so a new dart stands out but its tip keeps its real pixels."""
    grey = [cv2.GaussianBlur(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), (3, 3), 0) for i in (before, after)]
    changed = cv2.absdiff(*grey) > DIFFERENCE_THRESHOLD
    out = (after * 0.35).astype(np.uint8)
    tint = np.array([255, 0, 255], np.float32)  # magenta, in BGR
    out[changed] = (after[changed] * 0.7 + tint * 0.3).astype(np.uint8)
    return out


class LabelServer(BaseServer):
    def __init__(self, address: tuple[str, int], root: Path) -> None:
        self.root = root
        self.single = (root / METADATA).is_file()
        """``root`` is a Recording itself, rather than a directory of them."""
        self._recordings: dict[str, RecordingLabels] = {}
        self._lock = threading.Lock()
        super().__init__(address, LabelHandler)

    def names(self) -> list[str]:
        """The Recordings, oldest first. A directory is looked at afresh every
        time, so Recordings unpacked into it while labeling show up."""
        if self.single:
            return [self.root.name]
        return [info.name for info in reversed(list_recordings(self.root))]

    def recording(self, name: str) -> RecordingLabels:
        with self._lock:
            if name in self._recordings:
                return self._recordings[name]
        if self.single:
            if name != self.root.name:
                raise RecordingError(f"no Recording called {name!r}")
            path = self.root
        else:
            path = find(self.root, name)
        recording = RecordingLabels(path)
        with self._lock:
            return self._recordings.setdefault(name, recording)


def make_label_server(host: str, port: int, root: Path) -> LabelServer:
    """Port 0 picks a free port. Call ``serve_forever`` to run it."""
    return LabelServer((host, port), root)
