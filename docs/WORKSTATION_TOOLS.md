# JagX Workstation Tools

JagX is designed to use the user's own computer as a local creative and
development workstation. This layer is deliberately separate from model
inference: the model proposes an action, the user approves it, and a reviewed
tool performs the operation.

## Inspect installed tools

```bash
python -m jagx.workstation tools
```

The inventory currently detects Python, Git, FFmpeg/FFprobe, Blender, Godot
and Node.js. Detection does not install or launch them.

## Video operations

The first media adapter uses FFmpeg through argument arrays (never a shell).
Supported operations are probe, trim, convert, extract-audio and resize.
Operations require explicit approval, use files inside the chosen workspace,
refuse to overwrite outputs, and have bounded input parameters/timeouts.
FFmpeg must already be installed. Example from Python:

```python
from jagx.workstation import video_task
result = video_task("./projects/video-edit", "trim", "source.mp4",
                    "exports/clip.mp4", approved=True,
                    start=5, duration=20)
```

The application must obtain approval from the user before passing
`approved=True`; the flag is not a substitute for a user-facing consent UI.

## Downloads and internet

Downloads require explicit approval for the current task and the exact HTTPS
hostname. Private/local IP addresses, credentials in URLs, redirects, oversized
files, and overwriting existing files are blocked. The default maximum is 100 MB.
The caller should show the URL, host, destination and size limit before asking
for consent. Network access still depends on the computer's Wi-Fi/mobile data.
JagX cannot turn a user's mobile data on by itself.

## Games and 3D

Godot and Blender are detected when installed. This initial release only
discovers these tools; it does not yet automate their editors or claim to
produce finished 3D assets. A later adapter can add reviewed project templates,
asset generation, and bounded build/test actions.

## Safety boundary

Never execute arbitrary model-generated shell commands. Add each new capability
as a narrowly scoped adapter with input validation, workspace confinement,
timeouts, output limits, explicit approval and tests. Ask separately before
installing programs, running builds that execute project scripts, accessing
cameras/microphones, uploading files, deploying, or deleting data.
## Offline game creation

Create a starter Godot 4.x 2D game without downloading assets or packages:

```bash
python -m jagx.gamekit --workspace ./projects african-adventure
```

Open the generated project in Godot 4.x. It includes a main scene, a movable
player, and a small project README. The generator refuses to overwrite a
non-empty project. Godot must be installed separately; the generator does not
silently install software or download game assets.

## JagX tool registry

The conversational agent can now be connected to a typed local registry:

```python
from jagx.tool_registry import propose, execute
card = propose("game.godot.create", {"root": "./projects", "name": "my-game"})
# Show card.summary to the user and obtain an explicit approval action.
result = execute(card["action"], card["arguments"], approved=True)
```

Only named actions and declared arguments are accepted. Unknown actions,
including arbitrary shell commands, are rejected. Read-only inspection can run
without approval; project creation, video changes and internet downloads require
approval. The small language model is not yet guaranteed to select tools
correctly: the application should validate every proposal and show the action
summary and arguments to the user before approval.
