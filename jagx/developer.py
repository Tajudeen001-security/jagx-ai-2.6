"""JagX Developer Intelligence: manifest-backed project workspaces.

This module provides bounded file operations and explicit, fixed test commands.
It is NOT an OS security sandbox: Python project code can still access resources
available to the operating-system account. Only execute trusted code in a
separate low-privilege/container account when stronger isolation is required.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Iterable

MANIFEST_NAME = ".jagx-project.json"
MAX_FILE_BYTES = 1_000_000
MAX_TOTAL_WRITE_BYTES = 5_000_000
MAX_OUTPUT_CHARS = 20_000
DEFAULT_TIMEOUT = 60
IGNORED_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache"}

def _root(path: str | Path) -> Path:
    root = Path(path).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not root.is_dir():
        raise ValueError("workspace root must be a directory")
    return root

def _safe_path(root: Path, relative: str, *, allow_root: bool = False) -> Path:
    if not isinstance(relative, str) or not relative or "\x00" in relative:
        raise ValueError("a non-empty relative path is required")
    candidate = Path(relative)
    if candidate.is_absolute():
        raise ValueError("absolute paths are not allowed")
    target = (root / candidate).resolve()
    if target == root:
        if allow_root:
            return target
        raise ValueError("operation must target a file inside the workspace")
    if root not in target.parents:
        raise ValueError("path escapes the selected workspace")
    # Reject symlinks in every existing path component, including dangling links.
    current = root
    for part in candidate.parts:
        if part in {"", ".", ".."}:
            if part == "..":
                raise ValueError("parent path segments are not allowed")
            continue
        current = current / part
        if current.is_symlink():
            raise ValueError("symbolic links are not accepted")
    return target

def create_project(root: str | Path, name: str, *, template: str = "python") -> dict:
    base = _root(root)
    if not name or Path(name).is_absolute() or len(Path(name).parts) != 1 or name in {".", ".."}:
        raise ValueError("project name must be one simple directory name")
    project = _safe_path(base, name)
    if project.exists():
        raise FileExistsError(f"project already exists: {name}")
    if template not in {"python", "web"}:
        raise ValueError("supported templates: python, web")
    project.mkdir(parents=True)
    files = ({"main.py": "def main():\n    print('Hello from JagX')\n\nif __name__ == '__main__':\n    main()\n",
              "README.md": f"# {name}\n\nJagX Python project.\n"}
             if template == "python" else
             {"index.html": "<!doctype html>\n<html lang=\"en\"><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>JagX project</title><h1>Built with JagX</h1></html>\n",
              "README.md": f"# {name}\n\nJagX static web project.\n"})
    for relative, content in files.items():
        (project / relative).write_text(content, encoding="utf-8")
    manifest = {"schema_version": 1, "project_id": str(uuid.uuid4()),
                "name": name, "template": template, "runtime": "python" if template == "python" else "static",
                "created_at": int(time.time()), "permissions": {"network": False, "external_processes": False,
                "filesystem": "workspace_only"}, "entrypoint": "main.py" if template == "python" else "index.html"}
    (project / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"project": name, "files": sorted([*files, MANIFEST_NAME]), "manifest": manifest}

def load_manifest(root: str | Path, project: str = ".") -> dict:
    base = _root(root)
    folder = _safe_path(base, project, allow_root=True)
    manifest_path = _safe_path(folder, MANIFEST_NAME)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or not isinstance(data.get("project_id"), str):
        raise ValueError("unsupported or invalid JagX project manifest")
    return data

def write_files(root: str | Path, files: dict[str, str], *, approved: bool = False) -> dict:
    if not approved:
        return {"status": "approval_required", "files": list(files)}
    if not isinstance(files, dict) or not files:
        raise ValueError("provide at least one file")
    if len(files) > 100:
        raise ValueError("a single write is limited to 100 files")
    base = _root(root)
    normalized = []
    total = 0
    for relative, content in files.items():
        if not isinstance(content, str):
            raise ValueError("file contents must be UTF-8 text")
        encoded = content.encode("utf-8")
        if len(encoded) > MAX_FILE_BYTES:
            raise ValueError(f"{relative} exceeds the per-file write limit")
        total += len(encoded)
        if total > MAX_TOTAL_WRITE_BYTES:
            raise ValueError("write batch exceeds the total size limit")
        target = _safe_path(base, relative)
        if target.exists() and not target.is_file():
            raise ValueError(f"target is not a regular file: {relative}")
        normalized.append((target, relative, content))
    for target, _, _ in normalized:
        target.parent.mkdir(parents=True, exist_ok=True)
    for target, _, content in normalized:
        if target.exists():
            raise FileExistsError(f"refusing to overwrite existing file: {target.relative_to(base)}")
    for target, _, content in normalized:
        target.write_text(content, encoding="utf-8", newline="\n")
    return {"status": "written", "files": [rel for _, rel, _ in normalized],
            "bytes": total}

def inspect_project(root: str | Path, *, limit: int = 500) -> list[dict]:
    base = _root(root)
    if not 1 <= limit <= 5000:
        raise ValueError("limit must be between 1 and 5000")
    result = []
    for current, dirs, names in os.walk(base, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS and not (Path(current) / d).is_symlink())
        for name in sorted(names):
            path = Path(current) / name
            if path.is_symlink():
                continue
            result.append({"path": path.relative_to(base).as_posix(),
                           "bytes": path.stat().st_size, "kind": "file"})
            if len(result) >= limit:
                return result
    return result

def static_check(root: str | Path) -> dict:
    """Compile Python sources without importing or executing project modules."""
    base = _root(root)
    checked, errors = [], []
    for item in inspect_project(base):
        if not item["path"].endswith(".py"):
            continue
        path = _safe_path(base, item["path"])
        try:
            source = path.read_text(encoding="utf-8")
            compile(source, item["path"], "exec")
            checked.append(item["path"])
        except (SyntaxError, UnicodeDecodeError) as exc:
            errors.append({"path": item["path"], "error": str(exc)})
    return {"status": "passed" if not errors else "failed", "checked": checked, "errors": errors}

def run_python_tests(root: str | Path, *, approved: bool = False,
                     trusted_code: bool = False, timeout: int = DEFAULT_TIMEOUT) -> dict:
    """Run only pytest; requires explicit approval and a trusted project.

    This is process isolation with limits, not a secure sandbox. Do not run
    untrusted code under a privileged account or on a production host.
    """
    if not approved or not trusted_code:
        return {"status": "approval_required", "requires": ["explicit_approval", "trusted_code_confirmation"]}
    if not 1 <= timeout <= 300:
        raise ValueError("timeout must be between 1 and 300 seconds")
    base = _root(root)
    if not (base / "tests").is_dir():
        return {"status": "not_configured", "message": "No tests/ directory exists."}
    command = [sys.executable, "-I", "-m", "pytest", "-q", "tests"]
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8",
           "PYTHONDONTWRITEBYTECODE": "1", "HOME": str(base)}
    started = time.monotonic()
    try:
        completed = subprocess.run(command, cwd=base, env=env, shell=False,
                                   stdin=subprocess.DEVNULL, capture_output=True,
                                   text=True, timeout=timeout, check=False,
                                   close_fds=True)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "timeout_seconds": timeout,
                "duration_seconds": round(time.monotonic() - started, 3)}
    return {"status": "passed" if completed.returncode == 0 else "failed",
            "returncode": completed.returncode,
            "stdout": completed.stdout[-MAX_OUTPUT_CHARS:],
            "stderr": completed.stderr[-MAX_OUTPUT_CHARS:],
            "duration_seconds": round(time.monotonic() - started, 3),
            "command": "python -I -m pytest -q tests"}
