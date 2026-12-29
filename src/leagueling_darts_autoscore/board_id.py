"""The Board ID: a GUID that tells a Board apart from every other one (see ADR 0015).

On an installed Board, ``deploy/install.sh`` makes it and keeps it in a file of
its own; it isn't one of the settings, so the web interface can't change it.
Without an installation, the engine makes one in its data directory the first
time it runs.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

BOARD_ID_FILE = "board-id"


class BoardIdError(ValueError):
    """There's no usable Board ID; the message is meant for a person."""


def parse_board_id(text: object) -> str:
    """``text`` as a Board ID in the form used everywhere: lowercase, with hyphens."""
    try:
        if not isinstance(text, str):
            raise ValueError
        return str(uuid.UUID(text.strip()))
    except ValueError:
        raise BoardIdError(f"a Board ID must be a GUID such as {uuid.UUID(int=0)}, got {text!r}") from None


def short_board_id(board_id: str) -> str:
    """The first part of a Board ID: enough for people to tell Boards apart."""
    return board_id[:8]


def load_or_create(path: Path) -> str:
    """The Board ID in ``path``. If there's no such file yet, it's made, with a new Board ID."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return _create(path)
    except (OSError, UnicodeDecodeError) as e:
        raise BoardIdError(f"can't read the Board ID in {path}: {e}") from None
    try:
        return parse_board_id(text)
    except BoardIdError as e:
        raise BoardIdError(f"{path}: {e}") from None


def _create(path: Path) -> str:
    board_id = str(uuid.uuid4())
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "x", encoding="utf-8") as f:
            f.write(board_id + "\n")
            f.flush()
            os.fsync(f.fileno())
    except OSError as e:
        raise BoardIdError(f"there's no Board ID in {path}, and it can't be made there ({e}); "
                           "on a Board's computer, deploy/install.sh makes it") from None
    return board_id
