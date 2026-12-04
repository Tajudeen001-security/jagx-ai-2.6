"""Permission-gated local workstation tools for JagX.

Only fixed, reviewed operations are exposed; model-generated shell commands are
never executed by this module.
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import shutil
import socket
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024
VIDEO_OPERATIONS = {"probe", "trim", "convert", "extract-audio", "resize"}


def discover_tools() -> dict:
    """Report local tools without installing or launching anything."""
    candidates = {
        "python": ["python", "--version"],
        "git": ["git", "--version"],
        "ffmpeg": ["ffmpeg", "-version"],
        "ffprobe": ["ffprobe", "-version"],
        "blender": ["blender", "--version"],
        "godot": ["godot", "--version"],
        "node": ["node", "--version"],
    }
    found = {}
    for name, command in candidates.items():
        executable = shutil.which(command[0])
        found[name] = {"available": executable is not None, "path": executable}
    return found


def _inside(root: str | Path, relative: str) -> Path:
    base = Path(root).expanduser().resolve()
    target = (base / relative).resolve()
    if target == base or base not in target.parents:
        raise ValueError("file path must stay inside the selected workspace")
    if target.is_symlink():
        raise ValueError("symbolic links are not accepted for tool outputs")
    return target


def _run(command: list[str], timeout: int = 120) -> dict:
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=timeout, check=False, shell=False)
    except FileNotFoundError as exc:
        raise RuntimeError(f"required local tool is not installed: {command[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"{command[0]} exceeded the {timeout}s time limit") from exc
    return {"returncode": result.returncode, "stdout": result.stdout[-12000:],
            "stderr": result.stderr[-12000:]}


def video_task(workspace: str | Path, operation: str, source: str,
               output: str | None = None, *, approved: bool = False,
               start: float | None = None, duration: float | None = None,
               width: int | None = None, height: int | None = None) -> dict:
    """Run one bounded FFmpeg workflow after explicit user approval."""
    if not approved:
        return {"status": "approval_required", "operation": operation,
                "message": "Ask the user to approve this local video operation."}
    if operation not in VIDEO_OPERATIONS:
        raise ValueError(f"unsupported video operation: {operation}")
    src = _inside(workspace, source)
    if not src.is_file():
        raise FileNotFoundError(source)
    if operation == "probe":
        return {"status": "completed", **_run(["ffprobe", "-v", "error",
                "-show_format", "-show_streams", "-of", "json", str(src)])}
    if not output:
        raise ValueError("an output path is required for this operation")
    dst = _inside(workspace, output)
    if dst.exists():
        raise FileExistsError(f"refusing to overwrite existing file: {output}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(src)]
    if operation == "trim":
        if start is None or duration is None or start < 0 or duration <= 0 or duration > 3600:
            raise ValueError("trim requires start >= 0 and duration between 0 and 3600 seconds")
        cmd += ["-ss", str(start), "-t", str(duration), "-c", "copy"]
    elif operation == "extract-audio":
        cmd += ["-vn", "-acodec", "libmp3lame"]
    elif operation == "resize":
        if not width or not height or not (16 <= width <= 7680 and 16 <= height <= 4320):
            raise ValueError("resize requires width 16..7680 and height 16..4320")
        cmd += ["-vf", f"scale={width}:{height}"]
    cmd += ["-y", str(dst)]
    result = _run(cmd, timeout=600)
    if result["returncode"] != 0:
        dst.unlink(missing_ok=True)
        return {"status": "failed", **result}
    return {"status": "completed", "output": str(dst.relative_to(Path(workspace).resolve())), **result}


def _public_https_host(url: str) -> tuple[str, str]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("downloads must use a plain HTTPS URL without embedded credentials")
    host = parsed.hostname.encode("idna").decode("ascii").lower()
    try:
        addresses = {item[4][0] for item in socket.getaddrinfo(host, parsed.port or 443,
                      type=socket.SOCK_STREAM)}
    except OSError as exc:
        raise ValueError("download host could not be resolved") from exc
    if not addresses or any(not ipaddress.ip_address(addr).is_global for addr in addresses):
        raise ValueError("private, local and non-public download hosts are blocked")
    return host, parsed.path.rsplit("/", 1)[-1] or "download.bin"


def download_file(workspace: str | Path, url: str, destination: str, *,
                  approved: bool = False, approved_hosts: tuple[str, ...] = (),
                  max_bytes: int = MAX_DOWNLOAD_BYTES) -> dict:
    """Download one HTTPS file only from a host approved for this task."""
    if not approved:
        return {"status": "approval_required", "message": "Ask before accessing the internet."}
    host, filename = _public_https_host(url)
    allowed = {h.encode("idna").decode("ascii").lower() for h in approved_hosts}
    if host not in allowed:
        return {"status": "host_approval_required", "host": host,
                "message": "Ask the user to approve this exact download host."}
    if not 1 <= max_bytes <= MAX_DOWNLOAD_BYTES:
        raise ValueError(f"max_bytes must be between 1 and {MAX_DOWNLOAD_BYTES}")
    target = _inside(workspace, destination or filename)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing file: {destination}")
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "JagX-Local-Tools/1.0"})
    # Redirects are deliberately disabled to prevent approval being bypassed.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            raise ValueError("redirects are blocked; approve and request the final URL directly")
    opener = urllib.request.build_opener(NoRedirect)
    digest, total = hashlib.sha256(), 0
    try:
        with opener.open(request, timeout=20) as response, target.open("xb") as out:
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > max_bytes:
                raise ValueError("download exceeds the configured size limit")
            while True:
                chunk = response.read(min(65536, max_bytes + 1 - total))
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError("download exceeds the configured size limit")
                digest.update(chunk)
                out.write(chunk)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return {"status": "completed", "host": host, "filename": target.name,
            "bytes": total, "sha256": digest.hexdigest(),
            "path": str(target.relative_to(Path(workspace).resolve()))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect local JagX workstation tools")
    parser.add_argument("command", choices=("tools",))
    args = parser.parse_args()
    if args.command == "tools":
        print(json.dumps(discover_tools(), indent=2))


if __name__ == "__main__":
    main()
