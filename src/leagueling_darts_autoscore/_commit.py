"""The commit this software was made from, so one can see whether a Board is
up to date.

An installed copy has no Git history, so ``hatch_build.py`` stores the commit
in it as ``_commit.json``. When running from the source tree, Git is asked.
``hatch_build.py`` also runs this file by itself: it can only use the standard
library.
"""

from __future__ import annotations

import functools
import json
import subprocess
from pathlib import Path

FILE = "_commit.json"


def from_git(root: Path) -> dict[str, str] | None:
    """The latest commit of the repository in ``root``: its ``hash`` and ``time``. None if there's no telling."""
    if not (root / ".git").exists():
        return None
    # safe.directory: the software is installed as root, from a repository that belongs to someone else.
    command = ["git", "-c", "safe.directory=*", "-C", str(root), "log", "-1", "--no-show-signature", "--format=%H %cI"]
    try:
        output = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True).stdout
        commit, time = output.split()
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return {"hash": commit, "time": time}


@functools.cache
def latest_commit() -> dict[str, str] | None:
    """The commit that is running. It's looked up only once, as a later commit isn't what's running."""
    here = Path(__file__).resolve().parent
    try:
        return json.loads((here / FILE).read_text())
    except (OSError, ValueError):
        return from_git(here.parents[1])
