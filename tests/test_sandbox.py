from pathlib import Path
import pytest
from jagx import sandbox

def test_sandbox_requires_approval_and_trust(tmp_path):
    result = sandbox.run_isolated_pytest(tmp_path, "project", approved=True)
    assert result["status"] == "approval_required"

def test_sandbox_blocks_path_traversal(tmp_path):
    with pytest.raises(ValueError):
        sandbox._workspace(tmp_path, "../outside")

def test_sandbox_requires_existing_project(tmp_path):
    with pytest.raises(FileNotFoundError):
        sandbox._workspace(tmp_path, "missing")

def test_sandbox_rejects_symlink_project(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "alias").symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError):
        sandbox._workspace(tmp_path, "alias")

def test_sandbox_rejects_comma_in_mount_path(tmp_path):
    project = tmp_path / "project,inject"
    project.mkdir()
    with pytest.raises(ValueError, match="Docker mount syntax"):
        sandbox._workspace(tmp_path, project.name)

def test_sandbox_no_tests_is_not_configured(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setattr(sandbox, "docker_preflight", lambda: {"available": True, "image_ready": True})
    result = sandbox.run_isolated_pytest(tmp_path, "project", approved=True, trusted_code=True)
    assert result["status"] == "not_configured"

def test_sandbox_command_is_fixed_and_no_network(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / "tests").mkdir(parents=True)
    monkeypatch.setattr(sandbox, "docker_preflight", lambda: {"available": True, "image_ready": True})
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: "/usr/bin/docker")
    seen = {}
    class Result:
        returncode = 0
        stdout = "ok"
        stderr = ""
    def fake_run(command, **kwargs):
        seen["command"] = command
        seen["kwargs"] = kwargs
        return Result()
    monkeypatch.setattr(sandbox.subprocess, "run", fake_run)
    result = sandbox.run_isolated_pytest(tmp_path, "project", approved=True, trusted_code=True)
    assert result["status"] == "passed"
    assert "--network=none" in seen["command"]
    assert "--cap-drop=ALL" in seen["command"]
    assert "--pull=never" in seen["command"]
    assert seen["kwargs"]["shell"] is False
    assert seen["command"][-5:] == ["-I", "-m", "pytest", "-q", "tests"]
