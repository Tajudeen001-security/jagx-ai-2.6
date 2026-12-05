from pathlib import Path
import pytest
from jagx.gamekit import create_game


def test_creates_godot_game_offline(tmp_path: Path):
    created = create_game(tmp_path, "african-adventure")
    assert "african-adventure/project.godot" in created
    assert (tmp_path / "african-adventure/scenes/main.tscn").is_file()
    assert "move_and_slide" in (tmp_path / "african-adventure/scripts/player.gd").read_text()


def test_does_not_overwrite_existing_game(tmp_path: Path):
    target = tmp_path / "game"
    target.mkdir()
    (target / "save.dat").write_text("keep")
    with pytest.raises(FileExistsError):
        create_game(tmp_path, "game")
    assert (target / "save.dat").read_text() == "keep"


def test_blocks_game_path_traversal(tmp_path: Path):
    with pytest.raises(ValueError):
        create_game(tmp_path, "../outside")
