import pytest
from jagx.tool_registry import propose, execute


def test_unknown_action_rejected():
    with pytest.raises(ValueError):
        propose("shell.run", {"command": "rm -rf /"})


def test_unknown_arguments_rejected():
    with pytest.raises(ValueError):
        propose("tools.list", {"command": "ls"})


def test_missing_arguments_rejected():
    with pytest.raises(ValueError):
        propose("video.trim", {"root": ".", "source": "a.mp4"})


def test_video_action_waits_for_approval(tmp_path):
    result = execute("video.probe", {"root": str(tmp_path), "source": "clip.mp4"})
    assert result["status"] == "approval_required"
    assert result["requires_user_approval"] is True


def test_tools_list_runs_without_approval():
    result = execute("tools.list", {})
    assert result["status"] == "completed"
    assert "ffmpeg" in result["result"]


def test_game_create_requires_approval(tmp_path):
    args = {"root": str(tmp_path), "name": "game"}
    waiting = execute("game.godot.create", args)
    assert waiting["status"] == "approval_required"
    done = execute("game.godot.create", args, approved=True)
    assert done["status"] == "completed"
    assert (tmp_path / "game/project.godot").exists()


def test_workspace_read_only_action(tmp_path):
    (tmp_path / "hello.txt").write_text("hello")
    args = {"root": str(tmp_path), "path": "hello.txt"}
    waiting = execute("workspace.read", args)
    assert waiting["status"] == "approval_required"
    result = execute("workspace.read", args, approved=True)
    assert result["result"]["content"] == "hello"
