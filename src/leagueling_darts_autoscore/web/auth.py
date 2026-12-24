"""The local admin password (ADR 0009).

Anyone may look; changing anything needs the password, which is chosen by
whoever opens the web interface first. It's stored, hashed, in a file on the
box. It isn't an account (ADR 0004): to reset a forgotten password, delete
that file.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import threading
import time
from pathlib import Path

MIN_LENGTH = 8
SESSION_TTL = 12 * 3600
"""Seconds of inactivity after which a login expires."""

FAILED_LOGIN_DELAY = 1.0
"""Seconds before the next password can be checked after a wrong one."""
CHECK_TIMEOUT = 5.0
"""Seconds to wait for other password checks before giving up."""

_N, _R, _P = 2**14, 8, 1


class AuthError(Exception):
    """The message is meant for a person."""


class TooManyAttempts(AuthError):
    """Other password checks are in the way; this password wasn't checked."""


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    return f"scrypt${_N}${_R}${_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, digest = stored.strip().split("$")
        if scheme != "scrypt":
            return False
        actual = hashlib.scrypt(
            password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p), dklen=len(digest) // 2
        )
    except ValueError:
        return False
    return hmac.compare_digest(actual.hex(), digest)


class Admin:
    def __init__(self, password_file: Path) -> None:
        self.password_file = password_file
        self._lock = threading.Lock()
        # Held while checking a password. Each check takes about 16 MB of
        # memory, so many at once could exhaust a small computer.
        self._checking = threading.Lock()
        self._sessions: dict[str, float] = {}  # token → expiry, time.monotonic()

    @property
    def password_set(self) -> bool:
        return self.password_file.exists()

    def set_first_password(self, password: str) -> str:
        """Sets the password if there is none yet, and returns a session token."""
        _check_new(password)
        with self._lock:
            if self.password_set:
                raise AuthError("the admin password has already been set")
            self._write(password)
            return self._new_session()

    def change_password(self, current: str, new: str) -> str:
        """Changes the password, ends every login, and returns a new session token."""
        _check_new(new)
        if not self._verify(current):
            raise AuthError("the current password is wrong")
        with self._lock:
            self._write(new)
            self._sessions.clear()
            return self._new_session()

    def login(self, password: str) -> str | None:
        if not self._verify(password):
            return None
        with self._lock:
            return self._new_session()

    def logout(self, token: str | None) -> None:
        with self._lock:
            self._sessions.pop(token or "", None)

    def is_logged_in(self, token: str | None) -> bool:
        if not token:
            return False
        now = time.monotonic()
        with self._lock:
            expiry = self._sessions.get(token)
            if expiry is None or expiry < now:
                self._sessions.pop(token, None)
                return False
            self._sessions[token] = now + SESSION_TTL
            return True

    def _verify(self, password: str) -> bool:
        """Checks one password at a time. A wrong one holds up the next check
        too, so guessing in parallel is no faster."""
        if not self._checking.acquire(timeout=CHECK_TIMEOUT):
            raise TooManyAttempts("too many login attempts, try again in a moment")
        try:
            try:
                correct = verify_password(password, self.password_file.read_text())
            except FileNotFoundError:
                correct = False
            if not correct:
                time.sleep(FAILED_LOGIN_DELAY)
            return correct
        finally:
            self._checking.release()

    def _write(self, password: str) -> None:
        self.password_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.password_file.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(hash_password(password) + "\n")
        tmp.replace(self.password_file)

    def _new_session(self) -> str:
        token = secrets.token_urlsafe(32)
        self._sessions[token] = time.monotonic() + SESSION_TTL
        return token


def _check_new(password: object) -> None:
    if not isinstance(password, str) or len(password) < MIN_LENGTH:
        raise AuthError(f"the password must be at least {MIN_LENGTH} characters")
