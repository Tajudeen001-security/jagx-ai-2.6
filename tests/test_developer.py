from pathlib import Path
import pytest

from jagx.developer import (
    create_project, load_manifest, write_files, inspect_project,
    static_check, run_python_tests,
)

def test_create_project_has_manifest_and_starter(tmp_path: Path):
    result = create_project(tmp_path, "hello", template="python")
    assert "main.py" in result["files"]
    manifest = load_manifest(tmp_path, "hello")
    assert manifest["permissions"]["network"] is False
    assert (tmp_path / "hello/main.py").is_file()

def test_create_rejects_traversal_and_existing_project(tmp_path: Path):
    with pytest.raises(ValueError):
        create_project(tmp_path, "../escape")
    create_project(tmp_path, "safe")
    with pytest.raises(FileExistsError):
        create_project(tmp_path, "safe")

def test_write_requires_approval_and_refuses_overwrite(tmp_path: Path):
    assert write_files(tmp_path, {"a.txt": "one"})["status"] == "approval_required"
    assert write_files(tmp_path, {"a.txt": "one"}, approved=True)["status"] == "written"
    with pytest.raises(FileExistsError):
        write_files(tmp_path, {"a.txt": "two"}, approved=True)

def test_write_blocks_path_escape_and_symlink(tmp_path: Path):
    outside = tmp_path.parent / "outside-jagx.txt"
    with pytest.raises(ValueError):
        write_files(tmp_path, {"../outside-jagx.txt": "bad"}, approved=True)
    (tmp_path / "link").symlink_to(outside)
    with pytest.raises(ValueError):
        write_files(tmp_path, {"link/evil.txt": "bad"}, approved=True)

def test_static_check_does_not_execute_python(tmp_path: Path):
    (tmp_path / "safe.py").write_text("x = 1\n")
    (tmp_path / "bad.py").write_text("def broken(:\n")
    result = static_check(tmp_path)
    assert result["status"] == "failed"
    assert result["checked"] == ["safe.py"]
    assert result["errors"][0]["path"] == "bad.py"

def test_test_runner_requires_both_approval_and_trust(tmp_path: Path):
    result = run_python_tests(tmp_path, approved=True)
    assert result["status"] == "approval_required"

def test_inspection_ignores_git_and_venv(tmp_path: Path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git/secret").write_text("x")
    (tmp_path / "main.py").write_text("pass")
    assert [x["path"] for x in inspect_project(tmp_path)] == ["main.py"]
