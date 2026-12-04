from pathlib import Path
import pytest
from jagx.workstation import discover_tools, video_task, download_file, _inside


def test_tool_discovery_reports_without_running_tools():
    result = discover_tools()
    assert "ffmpeg" in result and "python" in result
    assert isinstance(result["python"]["available"], bool)


def test_video_requires_approval(tmp_path: Path):
    (tmp_path / "clip.mp4").write_bytes(b"not a real video")
    result = video_task(tmp_path, "probe", "clip.mp4")
    assert result["status"] == "approval_required"


def test_video_rejects_unknown_operation(tmp_path: Path):
    (tmp_path / "clip.mp4").write_bytes(b"x")
    with pytest.raises(ValueError):
        video_task(tmp_path, "shell", "clip.mp4", approved=True)


def test_video_will_not_overwrite(tmp_path: Path):
    (tmp_path / "clip.mp4").write_bytes(b"x")
    (tmp_path / "out.mp4").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        video_task(tmp_path, "convert", "clip.mp4", "out.mp4", approved=True)


def test_workspace_blocks_parent_paths(tmp_path: Path):
    with pytest.raises(ValueError):
        _inside(tmp_path, "../secret.txt")


def test_download_requires_approval(tmp_path: Path):
    result = download_file(tmp_path, "https://example.com/file.zip", "file.zip")
    assert result["status"] == "approval_required"


def test_download_requires_exact_host_approval(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("jagx.workstation._public_https_host",
                        lambda url: ("example.com", "file.zip"))
    result = download_file(tmp_path, "https://example.com/file.zip", "file.zip",
                           approved=True, approved_hosts=())
    assert result["status"] == "host_approval_required"


def test_download_refuses_existing_file(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("jagx.workstation._public_https_host",
                        lambda url: ("example.com", "file.zip"))
    (tmp_path / "file.zip").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        download_file(tmp_path, "https://example.com/file.zip", "file.zip",
                      approved=True, approved_hosts=("example.com",))
