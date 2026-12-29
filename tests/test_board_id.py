import re
import uuid

import pytest
from conftest import BOARD

from leagueling_darts_autoscore.board_id import BoardIdError, load_or_create, parse_board_id


def test_any_way_of_writing_a_guid_becomes_the_same():
    for text in (BOARD, BOARD.upper(), f"{{{BOARD}}}", f" {BOARD}\n", BOARD.replace("-", "")):
        assert parse_board_id(text) == BOARD


@pytest.mark.parametrize("bad", ["", "3", 3, None, True, BOARD[:-1], BOARD + "0", "board3"])
def test_rejects_what_isnt_a_guid(bad):
    with pytest.raises(BoardIdError, match="must be a GUID"):
        parse_board_id(bad)


def test_is_made_once_and_then_kept(tmp_path):
    path = tmp_path / "data" / "board-id"
    made = load_or_create(path)
    assert uuid.UUID(made).version == 4
    assert load_or_create(path) == made
    assert load_or_create(tmp_path / "other") != made
    path.write_text(BOARD.upper() + "\n")
    assert load_or_create(path) == BOARD


def test_a_damaged_file_is_never_replaced(tmp_path):
    path = tmp_path / "board-id"
    path.write_text("oops")
    with pytest.raises(BoardIdError, match=re.escape(str(path))):
        load_or_create(path)
    assert path.read_text() == "oops"


def test_says_what_to_do_when_it_cant_be_made(tmp_path):
    (tmp_path / "file").write_text("")
    with pytest.raises(BoardIdError):
        load_or_create(tmp_path / "file" / "board-id")
