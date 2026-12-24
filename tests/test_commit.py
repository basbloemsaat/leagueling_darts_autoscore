import json
import shutil
import subprocess

import pytest

from leagueling_darts_autoscore import _commit


@pytest.fixture(autouse=True)
def fresh():
    _commit.latest_commit.cache_clear()
    yield
    _commit.latest_commit.cache_clear()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_latest_commit_of_a_repository(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=x", "-c", "user.email=x@example.org",
                        "-c", "commit.gpgsign=false", *args], check=True, capture_output=True,
                       env={"PATH": "/usr/bin:/bin", "GIT_COMMITTER_DATE": "2026-12-24T23:08:44+01:00"})

    assert _commit.from_git(tmp_path) is None
    git("init")
    assert _commit.from_git(tmp_path) is None  # nothing committed yet
    git("commit", "--allow-empty", "-m", "first")
    commit = _commit.from_git(tmp_path)
    head = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    assert commit["hash"] == head.stdout.strip()
    assert commit["time"] == "2026-12-24T23:08:44+01:00"


def test_an_installed_copy_has_the_commit_in_a_file(tmp_path, monkeypatch):
    package = tmp_path / "lib" / "leagueling_darts_autoscore"
    package.mkdir(parents=True)
    monkeypatch.setattr(_commit, "__file__", str(package / "_commit.py"))
    assert _commit.latest_commit() is None
    _commit.latest_commit.cache_clear()
    commit = {"hash": "a" * 40, "time": "2026-12-24T23:08:44+01:00"}
    (package / _commit.FILE).write_text(json.dumps(commit))
    assert _commit.latest_commit() == commit


def test_status_has_the_commit(engine, monkeypatch):
    commit = {"hash": "a" * 40, "time": "2026-12-24T23:08:44+01:00"}
    monkeypatch.setattr(engine, "_commit", commit)
    assert engine.status()["commit"] == commit
