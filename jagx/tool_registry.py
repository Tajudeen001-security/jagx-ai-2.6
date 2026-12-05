"""A narrow, approval-gated registry connecting JagX to local tools.

The model may propose one JSON action from this registry. Unknown actions and
unknown arguments are rejected; no arbitrary Python or shell execution exists.
"""
from __future__ import annotations
import argparse
import json
from typing import Any

from . import devkit, gamekit, workstation

ACTIONS = {
    "tools.list": {"required": set(), "optional": set()},
    "workspace.tree": {"required": {"root"}, "optional": set()},
    "workspace.read": {"required": {"root", "path"}, "optional": set()},
    "project.create": {"required": {"root", "name", "template"}, "optional": set()},
    "game.godot.create": {"required": {"root", "name"}, "optional": set()},
    "video.probe": {"required": {"root", "source"}, "optional": set()},
    "video.trim": {"required": {"root", "source", "output", "start", "duration"}, "optional": set()},
    "video.convert": {"required": {"root", "source", "output"}, "optional": set()},
    "video.extract_audio": {"required": {"root", "source", "output"}, "optional": set()},
    "video.resize": {"required": {"root", "source", "output", "width", "height"}, "optional": set()},
    "internet.download": {"required": {"root", "url", "destination", "approved_hosts"}, "optional": {"max_bytes"}},
}


def _summary(action: str, arguments: dict[str, Any]) -> str:
    """Build only the selected action's summary; avoid eager access to other args."""
    if action == "tools.list":
        return "Inspect installed local tools"
    if action == "workspace.tree":
        return "List files in the selected workspace"
    if action == "workspace.read":
        return f"Read {arguments['path']} from the selected workspace"
    if action == "project.create":
        return f"Create a {arguments['template']} project named {arguments['name']}"
    if action == "game.godot.create":
        return f"Create Godot game project {arguments['name']}"
    if action == "video.probe":
        return f"Inspect media file {arguments['source']}"
    if action == "video.trim":
        return f"Trim {arguments['source']} into {arguments['output']}"
    if action == "video.convert":
        return f"Convert {arguments['source']} into {arguments['output']}"
    if action == "video.extract_audio":
        return f"Extract audio from {arguments['source']} into {arguments['output']}"
    if action == "video.resize":
        return f"Resize {arguments['source']} into {arguments['output']}"
    if action == "internet.download":
        return f"Download from {arguments['url']} to {arguments['destination']}"
    raise ValueError(f"action has no summary: {action}")


def propose(action: str, arguments: dict[str, Any]) -> dict:
    """Validate a proposed action and return a human-readable approval card."""
    if action not in ACTIONS:
        raise ValueError(f"unknown JagX tool action: {action}")
    if not isinstance(arguments, dict):
        raise ValueError("tool arguments must be a JSON object")
    schema = ACTIONS[action]
    missing = schema["required"] - arguments.keys()
    extra = arguments.keys() - schema["required"] - schema["optional"]
    if missing:
        raise ValueError(f"missing required arguments: {', '.join(sorted(missing))}")
    if extra:
        raise ValueError(f"unsupported arguments: {', '.join(sorted(extra))}")
    summary = _summary(action, arguments)
    needs_approval = action.startswith(("video.", "internet.", "project.create", "game.godot.create", "workspace.read"))
    return {"status": "approval_required" if needs_approval else "ready",
            "action": action, "summary": summary, "arguments": arguments,
            "requires_user_approval": needs_approval,
            "warning": "This action only runs after explicit user approval." if needs_approval else None}


def execute(action: str, arguments: dict[str, Any], *, approved: bool = False) -> dict:
    """Execute one allow-listed action; mutation/network tasks require approval."""
    card = propose(action, arguments)
    if card["requires_user_approval"] and not approved:
        return card
    root = arguments.get("root", ".")
    if action == "tools.list":
        result = workstation.discover_tools()
    elif action == "workspace.tree":
        result = devkit.inspect_workspace(root)
    elif action == "workspace.read":
        result = {"content": devkit.read_workspace_file(root, arguments["path"])}
    elif action == "project.create":
        result = {"created": devkit.scaffold(root, arguments["name"], arguments["template"])}
    elif action == "game.godot.create":
        result = {"created": gamekit.create_game(root, arguments["name"])}
    elif action.startswith("video."):
        operation = action.split(".", 1)[1].replace("_", "-")
        params = {k: arguments[k] for k in ("start", "duration", "width", "height") if k in arguments}
        result = workstation.video_task(root, operation, arguments["source"],
                    arguments.get("output"), approved=True, **params)
    elif action == "internet.download":
        result = workstation.download_file(root, arguments["url"], arguments["destination"],
                    approved=True, approved_hosts=tuple(arguments["approved_hosts"]),
                    max_bytes=arguments.get("max_bytes", workstation.MAX_DOWNLOAD_BYTES))
    else:
        raise ValueError("action has no executor")
    return {"status": "completed", "action": action, "result": result}


def main() -> None:
    parser = argparse.ArgumentParser(description="JagX local tool registry")
    parser.add_argument("action", choices=tuple(ACTIONS))
    parser.add_argument("--arguments", default="{}")
    parser.add_argument("--approve", action="store_true")
    args = parser.parse_args()
    arguments = json.loads(args.arguments)
    print(json.dumps(execute(args.action, arguments, approved=args.approve), indent=2))


if __name__ == "__main__":
    main()
