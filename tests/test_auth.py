import stat

import pytest

from ochewatch.web import auth
from ochewatch.web.auth import Admin, AuthError, hash_password, verify_password


def test_hash_and_verify():
    stored = hash_password("correct horse")
    assert stored.startswith("scrypt$")
    assert "correct horse" not in stored
    assert verify_password("correct horse", stored)
    assert not verify_password("wrong horse", stored)
    assert hash_password("correct horse") != stored  # salted
    assert not verify_password("x", "garbage")


def test_first_password_then_login(tmp_path):
    admin = Admin(tmp_path / "admin-password")
    assert not admin.password_set
    token = admin.set_first_password("darts1234")
    assert admin.password_set
    assert admin.is_logged_in(token)
    assert stat.S_IMODE((tmp_path / "admin-password").stat().st_mode) == 0o600
    with pytest.raises(AuthError):
        admin.set_first_password("someone else")

    assert admin.login("wrong password") is None
    second = admin.login("darts1234")
    assert admin.is_logged_in(second)
    admin.logout(second)
    assert not admin.is_logged_in(second)
    assert admin.is_logged_in(token)
    assert not admin.is_logged_in(None)
    assert not admin.is_logged_in("made-up")


def test_password_survives_a_restart(tmp_path):
    Admin(tmp_path / "pw").set_first_password("darts1234")
    assert Admin(tmp_path / "pw").login("darts1234") is not None


def test_short_passwords_are_refused(tmp_path):
    with pytest.raises(AuthError):
        Admin(tmp_path / "pw").set_first_password("short")


def test_change_password_ends_other_logins(tmp_path):
    admin = Admin(tmp_path / "pw")
    first = admin.set_first_password("darts1234")
    with pytest.raises(AuthError):
        admin.change_password("not it", "newpassword")
    token = admin.change_password("darts1234", "newpassword")
    assert not admin.is_logged_in(first)
    assert admin.is_logged_in(token)
    assert admin.login("darts1234") is None
    assert admin.login("newpassword") is not None


def test_logins_expire(tmp_path, monkeypatch):
    admin = Admin(tmp_path / "pw")
    token = admin.set_first_password("darts1234")
    now = auth.time.monotonic()
    monkeypatch.setattr(auth.time, "monotonic", lambda: now + auth.SESSION_TTL + 1)
    assert not admin.is_logged_in(token)
