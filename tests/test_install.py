"""``deploy/install.sh``, with stand-ins for everything that would change this computer."""

import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from conftest import BOARD

from leagueling_darts_autoscore.report import DEFAULT_URL

SCRIPT = Path(__file__).parents[1] / "deploy" / "install.sh"

# Runs what the script does as root, but in ROOT instead of in /; installing and systemd are left out.
SUDO = """#!/bin/sh
echo "$*" >> "$ROOT/log"
case $1 in env | systemctl) exit ;; esac
command=$1; shift
n=$#
while [ $n -gt 0 ]; do
    case $1 in /etc/*) set -- "$@" "$ROOT$1" ;; *) set -- "$@" "$1" ;; esac
    shift; n=$((n - 1))
done
exec "$command" "$@"
"""

pytestmark = pytest.mark.skipif(not Path("/proc/sys/kernel/random/uuid").exists() or shutil.which("sh") is None,
                                reason="the installer is for Linux")


@pytest.fixture
def install(tmp_path):
    programs = tmp_path / "bin"
    programs.mkdir()
    for name, text in (("sudo", SUDO), ("uv", "#!/bin/sh\n")):
        (programs / name).write_text(text)
        (programs / name).chmod(0o755)
    (tmp_path / "etc" / "systemd" / "system").mkdir(parents=True)

    def run(*args):
        env = {**os.environ, "PATH": f"{programs}:{os.environ['PATH']}", "ROOT": str(tmp_path)}
        done = subprocess.run(["sh", str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=20)
        return done.returncode, done.stdout + done.stderr

    run.file = tmp_path / "etc" / "leagueling_darts_autoscore" / "board-id"
    run.log = tmp_path / "log"
    return run


def test_the_web_interface_isnt_on_the_default_scorekeepers_port():
    service = (SCRIPT.parent / "leagueling_darts_autoscore.service").read_text()
    port = int(re.search(r"--listen 0\.0\.0\.0:(\d+)", service)[1])
    assert port != urlsplit(DEFAULT_URL).port


def test_the_first_time_makes_a_board_id_and_updates_keep_it(install):
    code, out = install()
    made = install.file.read_text().strip()
    assert code == 0 and uuid.UUID(made).version == 4
    assert f"The Board ID is {made}." in out
    assert install.file.stat().st_mode & 0o777 == 0o644  # the service can read it

    code, out = install()
    assert code == 0 and install.file.read_text().strip() == made
    assert f"The Board ID is still {made}." in out


def test_the_board_id_can_be_changed_when_installing_again(install):
    install()
    first = install.file.read_text().strip()
    code, out = install("--board-id", BOARD.upper())
    assert code == 0 and install.file.read_text() == BOARD + "\n"
    assert f"The Board ID is now {BOARD}; it was {first}." in out
    code, out = install(f"--board-id={BOARD}")
    assert code == 0 and f"The Board ID is still {BOARD}." in out
    code, out = install("--new-board-id")
    assert code == 0 and install.file.read_text().strip() not in (first, BOARD)


def test_the_first_time_can_take_a_given_board_id(install):
    assert install("--board-id", BOARD)[0] == 0
    assert install.file.read_text() == BOARD + "\n"


@pytest.mark.parametrize("args", [["--board-id"], ["--board-id", "3"], ["--board-id", ""], ["--board-id="],
                                  ["--board-id", BOARD + "0"], ["--board-id", BOARD, "--new-board-id"], ["--board"]])
def test_mistakes_stop_it_before_anything_is_installed(install, args):
    code, out = install(*args)
    assert code == 2 and "Usage:" in out
    assert not install.log.exists() and not install.file.exists()
