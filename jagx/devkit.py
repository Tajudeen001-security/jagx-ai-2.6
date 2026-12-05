"""Offline project workspace and starter generator for JagX."""
from __future__ import annotations
import argparse, json
from pathlib import Path

WEB_FILES = {
"index.html": """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>My JagX Website</title><link rel="stylesheet" href="styles.css"></head>
<body><main class="shell"><p class="eyebrow">BUILT WITH JAGX</p><h1>Your next idea starts here.</h1><p class="intro">A clean, responsive starting point. Edit this page and make it yours.</p><button id="hello">Test interaction</button><p id="status" role="status"></p></main><script src="app.js"></script></body></html>
""",
"styles.css": """:root{font-family:system-ui,sans-serif;color:#f5f5f5;background:#10131a}*{box-sizing:border-box}body{margin:0;min-height:100vh;display:grid;place-items:center;padding:24px}.shell{width:min(720px,100%);padding:clamp(24px,6vw,64px);border:1px solid #303746;border-radius:24px;background:#171c26}.eyebrow{letter-spacing:.18em;font-size:.75rem;color:#9ba8bc}h1{font-size:clamp(2.5rem,8vw,5rem);line-height:1.02;margin:.5em 0}.intro{font-size:1.15rem;color:#c0c8d5;max-width:48ch}button{border:0;border-radius:999px;padding:14px 22px;background:#e8edf5;color:#111827;font-weight:700;cursor:pointer}""",
"app.js": """document.querySelector('#hello').addEventListener('click',()=>{document.querySelector('#status').textContent='Your local website is working.';});\n""",
"README.md": "# My JagX Website\n\nA static website starter. No package installation or internet connection is required. Open index.html in a browser.\n"
}
PY_FILES = {"main.py": "def main() -> None:\n    print('Hello from your JagX Python project!')\n\nif __name__ == '__main__':\n    main()\n", "README.md": "# My JagX Python Project\n\nRun locally with python main.py.\n"}

def resolve_workspace(root, relative="."):
    base = Path(root).expanduser().resolve()
    target = (base / relative).resolve()
    if target != base and base not in target.parents:
        raise ValueError("path escapes the selected workspace")
    return target

def scaffold(root, project_name, template="web"):
    if template not in {"web", "python"}:
        raise ValueError("supported templates: web, python")
    base = resolve_workspace(root, project_name)
    if base.exists() and any(base.iterdir()):
        raise FileExistsError(f"project directory is not empty: {base}")
    base.mkdir(parents=True, exist_ok=True)
    files = WEB_FILES if template == "web" else PY_FILES
    for name, content in files.items():
        (base / name).write_text(content, encoding="utf-8")
    return [str(Path(project_name) / name) for name in files]

def inspect_workspace(root, limit=300):
    base = resolve_workspace(root)
    if not base.is_dir():
        raise FileNotFoundError(f"workspace does not exist: {base}")
    entries = []
    for path in sorted(base.rglob("*")):
        if any(part in {".git", ".venv", "node_modules", "__pycache__"} for part in path.parts):
            continue
        if len(entries) >= limit:
            break
        try:
            entries.append({"path": path.relative_to(base).as_posix(), "kind": "directory" if path.is_dir() else "file", "bytes": path.stat().st_size if path.is_file() else 0})
        except OSError:
            continue
    return entries

def read_workspace_file(root, relative, max_bytes=200_000):
    path = resolve_workspace(root, relative)
    if not path.is_file():
        raise FileNotFoundError(relative)
    data = path.read_bytes()
    if len(data) > max_bytes:
        raise ValueError(f"file exceeds read limit of {max_bytes} bytes")
    return data.decode("utf-8")

def internet_permission_request(reason, approved=False):
    reason = reason.strip()
    if not reason:
        raise ValueError("explain why internet access is needed")
    return {"internet_needed": True, "reason": reason, "approved": bool(approved), "status": "approved_for_this_task" if approved else "waiting_for_user_approval", "offline_features_remain_available": True}

def main():
    parser = argparse.ArgumentParser(description="JagX offline developer workspace tools")
    parser.add_argument("--workspace", default=".")
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create")
    create.add_argument("name")
    create.add_argument("--template", choices=("web", "python"), default="web")
    sub.add_parser("tree")
    read = sub.add_parser("read")
    read.add_argument("path")
    args = parser.parse_args()
    if args.command == "create":
        print(json.dumps({"created": scaffold(args.workspace, args.name, args.template)}, indent=2))
    elif args.command == "tree":
        print(json.dumps(inspect_workspace(args.workspace), indent=2))
    else:
        print(read_workspace_file(args.workspace, args.path))

if __name__ == "__main__":
    main()
