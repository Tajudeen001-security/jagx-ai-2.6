"""Supervised Docker execution backend for trusted JagX project tests.

The Docker daemon is a privileged boundary. This backend assumes it is operated
by a trusted service account and does not expose arbitrary Docker arguments.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

IMAGE = "python:3.12-slim"
OUTPUT_LIMIT = 20_000
DEFAULT_MEMORY = "512m"
DEFAULT_CPUS = "1.0"
DEFAULT_PIDS = "128"


def _workspace(root: str | Path, project: str) -> Path:
    base = Path(root).expanduser().resolve()
    if not base.is_dir():
        raise ValueError("configured workspace root must already exist")
    candidate = Path(project)
    if candidate.is_absolute() or not project or any(p in {"..", "."} for p in candidate.parts):
        raise ValueError("project must be a relative path beneath the configured workspace root")
    target = (base / candidate).resolve()
    if target == base or base not in target.parents:
        raise ValueError("project path escapes the configured workspace root")
    current = base
    for part in candidate.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("symbolic links are not accepted in sandbox workspaces")
    if not target.is_dir():
        raise FileNotFoundError(project)
    # Docker's --mount syntax is comma-delimited. Reject delimiter/control
    # characters rather than allowing a path to alter mount options.
    if any(char in str(target) for char in (",", "\\n", "\\r")):
        raise ValueError("workspace path contains characters unsupported by Docker mount syntax")
    return target


def docker_preflight() -> dict:
    executable = shutil.which("docker")
    if not executable:
        return {"available": False, "reason": "Docker CLI is not installed"}
    try:
        result = subprocess.run([executable, "info", "--format", "{{.ServerVersion}}"],
                                capture_output=True, text=True, timeout=10,
                                shell=False, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "reason": str(exc)}
    if result.returncode:
        return {"available": False, "reason": result.stderr[-2000:]}
    version = result.stdout.strip()
    image = subprocess.run([executable, "image", "inspect", IMAGE, "--format", "{{.Id}}"],
                           capture_output=True, text=True, timeout=10,
                           shell=False, stdin=subprocess.DEVNULL)
    if image.returncode:
        return {"available": True, "daemon_version": version,
                "image_ready": False, "reason": "Required image is not cached; network pulls are disabled"}
    return {"available": True, "daemon_version": version,
            "image_ready": True, "image_id": image.stdout.strip()}


def run_isolated_pytest(workspace_root: str | Path, project: str, *,
                        approved: bool = False, trusted_code: bool = False,
                        timeout: int = 120) -> dict:
    """Run pytest in a no-network, resource-limited, non-root container.

    Approval and trust confirmation are required. This is defense in depth,
    not a substitute for a separately hardened VM for hostile multi-tenant code.
    """
    if not approved or not trusted_code:
        return {"status": "approval_required",
                "requires": ["explicit_approval", "trusted_code_confirmation"]}
    if not 1 <= timeout <= 600:
        raise ValueError("timeout must be between 1 and 600 seconds")
    folder = _workspace(workspace_root, project)
    if not (folder / "tests").is_dir():
        return {"status": "not_configured", "message": "No tests/ directory exists"}
    preflight = docker_preflight()
    if not preflight.get("available"):
        return {"status": "unavailable", "reason": preflight.get("reason")}
    if not preflight.get("image_ready"):
        return {"status": "image_not_cached", "reason": preflight.get("reason"),
                "image": IMAGE, "network_pull": False}

    docker = shutil.which("docker")
    if not docker:
        return {"status": "unavailable", "reason": "Docker CLI disappeared after preflight"}
    command = [
        docker, "run", "--rm", "--pull=never",
        "--network=none", "--read-only",
        "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
        "--pids-limit", DEFAULT_PIDS, "--memory", DEFAULT_MEMORY,
        "--cpus", DEFAULT_CPUS, "--user", "65532:65532",
        "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=64m",
        "--tmpfs", "/home/jagx:rw,noexec,nosuid,nodev,size=16m",
        "--mount", f"type=bind,src={folder},dst=/workspace,rw",
        "--workdir", "/workspace",
        "--env", "PYTHONDONTWRITEBYTECODE=1",
        "--env", "PYTHONIOENCODING=utf-8",
        IMAGE, "python", "-I", "-m", "pytest", "-q", "tests",
    ]
    started = time.monotonic()
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=timeout, check=False, shell=False,
                                stdin=subprocess.DEVNULL, close_fds=True,
                                env={"PATH": os.environ.get("PATH", "")})
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "timeout_seconds": timeout,
                "duration_seconds": round(time.monotonic() - started, 3)}
    except OSError as exc:
        return {"status": "unavailable", "reason": str(exc)}
    return {
        "status": "passed" if result.returncode == 0 else "failed",
        "returncode": result.returncode,
        "stdout": result.stdout[-OUTPUT_LIMIT:],
        "stderr": result.stderr[-OUTPUT_LIMIT:],
        "duration_seconds": round(time.monotonic() - started, 3),
        "isolation": {"network": "none", "filesystem_root": "read-only",
                      "workspace_mount": "read-write", "user": "65532:65532",
                      "memory": DEFAULT_MEMORY, "cpus": DEFAULT_CPUS,
                      "pids": DEFAULT_PIDS, "image": IMAGE},
    }
