"""The labeling page's own geometry, run with Node.js, against ``leagueling_darts_autoscore.calibration``."""

import json
import math
import re
import shutil
import subprocess
from importlib.resources import files

import numpy as np
import pytest
from test_calibration import HIGHER, LENS

from leagueling_darts_autoscore.calibration import Calibration
from leagueling_darts_autoscore.geometry import POINT_DIAMETER

SPOTS = [(0, 0), (60, 70), (-100, 20), (30, -103), (165, 10)]


def run(script):
    if shutil.which("node") is None:
        pytest.skip("Node.js isn't installed")
    page = files("leagueling_darts_autoscore.web").joinpath("label.html").read_text(encoding="utf-8")
    functions = [re.search(rf"^function {name}\(.*?^}}$", page, re.M | re.S).group()
                 for name in ("project", "unproject", "pointCircle")]
    done = subprocess.run(["node", "-e", "\n".join([*functions, f"console.log(JSON.stringify({script}))"])],
                          capture_output=True, text=True, timeout=20)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.parametrize("lens", [None, LENS])
def test_the_circle_is_as_wide_as_a_point_on_the_board_around_the_tip(lens):
    calibration = Calibration(HIGHER, lens)
    data = json.dumps({"matrix": calibration.to_json(), "lens": None if lens is None else lens.to_json()})
    pixels = [calibration.to_image(s) for s in SPOTS]
    circles = run(f"{json.dumps(pixels)}.map(p => pointCircle({data}, p, {POINT_DIAMETER}))")
    for spot, circle in zip(SPOTS, circles, strict=True):
        on_board = [calibration.to_board(*p) for p in circle]
        assert [math.dist(p, spot) for p in on_board] == pytest.approx([POINT_DIAMETER / 2] * len(circle), abs=1e-6)
        assert np.mean(on_board, axis=0) == pytest.approx(spot, abs=1e-6)


def test_no_circle_beyond_the_horizon():
    data = json.dumps({"matrix": Calibration(HIGHER).to_json(), "lens": None})
    assert run(f"pointCircle({data}, [640, -5000], 2)") is None
    assert Calibration(HIGHER).to_board(640, -5000) is None
