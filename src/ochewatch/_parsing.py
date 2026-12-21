"""Small checks shared by whatever reads values from outside."""

from __future__ import annotations

import argparse


def is_int(value: object) -> bool:
    """Whether ``value`` is a whole number; ``True`` and ``False`` aren't."""
    return isinstance(value, int) and not isinstance(value, bool)


def listen_address(text: str) -> tuple[str, int]:
    """An argparse type for ``HOST:PORT``. Without a host it means every address."""
    host, sep, port = text.rpartition(":")
    if not sep or not port.isdigit():
        raise argparse.ArgumentTypeError(f"expected HOST:PORT, got {text!r}")
    return host.strip("[]") or "0.0.0.0", int(port)
