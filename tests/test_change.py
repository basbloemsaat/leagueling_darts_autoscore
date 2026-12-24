from datetime import UTC, datetime, timedelta
from itertools import count

import cv2
import numpy as np
import pytest

from leagueling_darts_autoscore.camera import Frame, FrameSet
from leagueling_darts_autoscore.change import ChangeDetector, ChangeKind, DetectorConfig, DetectorState

EPOCH = datetime(2026, 12, 20, 20, 0, tzinfo=UTC)
WIDTH, HEIGHT = 640, 480
_numbers = count(1)


def board(seed=0):
    """A textured stand-in for a camera's view of the board."""
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, (HEIGHT, WIDTH, 3), np.uint8)
    return cv2.GaussianBlur(image, (31, 31), 0) * 3


def noisy(image, t):
    rng = np.random.default_rng(int(t * 1000))
    return cv2.add(image, rng.integers(0, 4, image.shape, np.uint8))


def with_dart(image, x=320, y=200, angle=0.6):
    image = image.copy()
    end = (int(x + 120 * np.cos(angle)), int(y - 120 * np.sin(angle)))
    cv2.line(image, (x, y), end, (240, 240, 240), 6)
    return image


def with_hand(image, x=200, y=150):
    image = image.copy()
    cv2.rectangle(image, (x, y), (x + 200, y + 250), (150, 170, 220), -1)
    return image


def frame_set(t, *images):
    frames = tuple(None if img is None else Frame(noisy(img, t), t, next(_numbers)) for img in images)
    return FrameSet(EPOCH + timedelta(seconds=t), t, frames)


def run(detector, script, fps=10.0, until=None):
    """Feeds ``script(t)`` → images per camera, at ``fps``. Returns the Changes, with times."""
    changes = []
    until = until or 6.0
    for i in range(int(until * fps) + 1):
        t = i / fps
        change = detector.feed(frame_set(t, *script(t)))
        if change is not None:
            changes.append((t, change))
    return changes


@pytest.fixture
def detector():
    return ChangeDetector(2)


A, B = board(1), board(2)


def test_nothing_happens_on_a_still_board(detector):
    assert run(detector, lambda t: (A, B)) == []
    assert detector.state == DetectorState.STILL


@pytest.mark.parametrize("fps", [10.0, 4.0])
def test_a_dart_is_a_throw(detector, fps):
    changes = run(detector, lambda t: (with_dart(A), with_dart(B)) if t >= 1 else (A, B), fps)
    assert len(changes) == 1
    t, change = changes[0]
    assert change.kind == ChangeKind.THROW
    assert change.started == EPOCH + timedelta(seconds=1)
    assert 1.3 <= t <= 1.0 + 0.3 + 2 / fps
    assert change.settled == EPOCH + timedelta(seconds=t)
    assert change.before.at < 1 <= change.after.at
    for camera in change.cameras:
        assert 0.0005 < camera.changed < 0.01
        # The dart runs from (320, 200) to (419, 132) and is 6 px thick.
        assert camera.box == pytest.approx((317, 129, 106, 75), abs=8)


def test_a_dart_seen_by_only_one_camera_is_a_throw(detector):
    changes = run(detector, lambda t: (with_dart(A), B) if t >= 1 else (A, B))
    assert [c.kind for _, c in changes] == [ChangeKind.THROW]
    assert changes[0][1].cameras[1].changed == 0
    assert changes[0][1].cameras[1].box is None


def test_wobble_delays_the_change_until_still(detector):
    def script(t):
        if t < 1:
            return A, B
        if t < 1.5:  # the dart flexes for half a second
            return with_dart(A, angle=0.6 + 0.1 * ((round(t * 10) + 1) % 2)), with_dart(B)
        return with_dart(A), with_dart(B)

    changes = run(detector, script)
    assert len(changes) == 1
    assert changes[0][0] == pytest.approx(1.5 + 0.3)


@pytest.mark.parametrize("fps", [10.0, 4.0])
def test_takeout(detector, fps):
    def script(t):
        darts = (with_dart(with_dart(A), 150, 300), with_dart(B))
        if t < 1:
            return darts
        if t < 3:  # a hand moves about in front of the board and pulls the darts
            x = 100 + int(t * 40) % 200
            return (with_hand(darts[0] if t < 2 else A, x), with_hand(darts[1] if t < 2 else B, x))
        return A, B

    changes = run(detector, script, fps)
    assert [c.kind for _, c in changes] == [ChangeKind.TAKEOUT]
    assert all(c.motion > 0.05 for c in changes[0][1].cameras)


def test_someone_standing_still_in_front_is_one_takeout(detector):
    def script(t):
        if t < 1:
            return with_dart(A), with_dart(B)
        if t < 3:  # still for well over the settle time, darts already gone behind the hand
            return with_hand(A), with_hand(B)
        return A, B

    changes = run(detector, script)
    assert [c.kind for _, c in changes] == [ChangeKind.TAKEOUT]
    assert changes[0][0] >= 3.3


def test_walking_past_is_no_change(detector):
    def script(t):
        if 1 <= t < 2:
            x = int((t - 1) * 400)
            return with_hand(A, x), with_hand(B, x)
        return A, B

    assert run(detector, script) == []
    assert detector.state == DetectorState.STILL


def test_lighting_change_is_a_scene_change_after_a_while(detector):
    brighter = (cv2.add(A, 60), cv2.add(B, 60))
    changes = run(detector, lambda t: brighter if t >= 1 else (A, B), until=8)
    assert [c.kind for _, c in changes] == [ChangeKind.SCENE]
    assert changes[0][0] >= 1 + DetectorConfig().scene_time
    # Afterwards the new lighting is the normal state.
    assert detector.state == DetectorState.STILL


def test_a_camera_that_goes_away_is_left_out(detector):
    def script(t):
        if t < 1:
            return A, B
        return with_dart(A), (with_dart(B) if t < 1.2 else None)

    changes = run(detector, script)
    assert len(changes) == 1
    assert changes[0][1].cameras[0] is not None
    assert changes[0][1].cameras[1] is None


def test_repeated_frames_are_not_evidence_of_stillness(detector):
    frozen = {}

    def feed(t, images):
        frames = []
        for i, image in enumerate(images):
            if i == 1 and t >= 1:  # camera 2 keeps handing out the same frame
                frozen.setdefault(i, Frame(noisy(image, t), t, next(_numbers)))
                frames.append(frozen[i])
            else:
                frames.append(Frame(noisy(image, t), t, next(_numbers)))
        return detector.feed(FrameSet(EPOCH + timedelta(seconds=t), t, tuple(frames)))

    for i in range(30):
        t = i / 10
        images = (with_dart(A), with_dart(B)) if t >= 1 else (A, B)
        assert feed(t, images) is None
    assert detector.state == DetectorState.MOVING


def test_reset_forgets_the_board(detector):
    run(detector, lambda t: (A, B), until=1)
    detector.reset()
    # After a reset the first frames are the reference, even with a dart in them.
    assert run(detector, lambda t: (with_dart(A), with_dart(B)), until=2) == []


def test_frame_set_needs_one_frame_per_slot(detector):
    with pytest.raises(ValueError):
        detector.feed(frame_set(0, A))
