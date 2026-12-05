from pathlib import Path
import pytest
from jagx.devkit import scaffold, inspect_workspace, read_workspace_file, resolve_workspace, internet_permission_request

def test_scaffold_web_project(tmp_path: Path):
    created = scaffold(tmp_path, "site", "web")
    assert "site/index.html" in created
    assert "addEventListener" in (tmp_path / "site/app.js").read_text()
    assert len(inspect_workspace(tmp_path)) >= 4

def test_scaffold_refuses_nonempty_directory(tmp_path: Path):
    (tmp_path / "existing").mkdir()
    (tmp_path / "existing/keep.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        scaffold(tmp_path, "existing", "web")
    assert (tmp_path / "existing/keep.txt").read_text() == "keep"

def test_workspace_path_traversal_blocked(tmp_path: Path):
    with pytest.raises(ValueError):
        resolve_workspace(tmp_path, "../outside.txt")

def test_read_file_and_limit(tmp_path: Path):
    (tmp_path / "hello.txt").write_text("hello")
    assert read_workspace_file(tmp_path, "hello.txt") == "hello"
    with pytest.raises(ValueError):
        read_workspace_file(tmp_path, "hello.txt", max_bytes=2)

def test_internet_requires_explicit_approval():
    assert internet_permission_request("Look up current docs")["status"] == "waiting_for_user_approval"
    assert internet_permission_request("Fetch package metadata", True)["approved"] is True
