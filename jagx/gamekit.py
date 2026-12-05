"""Offline Godot game project starter generator."""
from __future__ import annotations
import argparse
from pathlib import Path
from jagx.devkit import resolve_workspace

FILES = {
"project.godot": """config_version=5

[application]
config/name="JagX Game"
run/main_scene="res://scenes/main.tscn"

[display]
window/size/viewport_width=1280
window/size/viewport_height=720
window/size/window_width_override=1280
window/size/window_height_override=720

[rendering]
renderer/rendering_method="gl_compatibility"
""",
"scenes/main.tscn": """[gd_scene load_steps=2 format=3]

[ext_resource type="PackedScene" path="res://scenes/player.tscn" id="1_player"]

[node name="Main" type="Node2D"]

[node name="Player" parent="." instance=ExtResource("1_player")]
position = Vector2(640, 360)
""",
"scenes/player.tscn": """[gd_scene load_steps=3 format=3]

[ext_resource type="Script" path="res://scripts/player.gd" id="1_script"]
[sub_resource type="RectangleShape2D" id="RectangleShape2D_player"]
size = Vector2(32, 48)

[node name="Player" type="CharacterBody2D"]
script = ExtResource("1_script")

[node name="Body" type="ColorRect" parent="."]
offset_left = -16.0
offset_top = -24.0
offset_right = 16.0
offset_bottom = 24.0
color = Color(0.25, 0.65, 0.95, 1)

[node name="CollisionShape2D" type="CollisionShape2D" parent="."]
shape = SubResource("RectangleShape2D_player")

[node name="Camera2D" type="Camera2D" parent="."]
enabled = true
""",
"scripts/player.gd": """extends CharacterBody2D

@export var move_speed: float = 260.0

func _physics_process(_delta: float) -> void:
    var direction := Input.get_vector("ui_left", "ui_right", "ui_up", "ui_down")
    velocity = direction * move_speed
    move_and_slide()
""",
"README.md": """# JagX Godot Game Starter

This is an offline 2D Godot starter. Open this folder in Godot 4.x and run
the project. Move the blue player with the arrow keys.

No assets or packages are downloaded by the generator. Add your own licensed
art, sound and game content. JagX will not overwrite a non-empty project.
"""
}

def create_game(root: str | Path, name: str) -> list[str]:
    target = resolve_workspace(root, name)
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"project directory is not empty: {target}")
    target.mkdir(parents=True, exist_ok=True)
    for rel, content in FILES.items():
        path = target / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return [str(Path(name) / rel) for rel in FILES]

def main() -> None:
    parser = argparse.ArgumentParser(description="Create an offline Godot game starter")
    parser.add_argument("--workspace", default="./projects")
    parser.add_argument("name")
    args = parser.parse_args()
    import json
    print(json.dumps({"created": create_game(args.workspace, args.name)}, indent=2))

if __name__ == "__main__":
    main()
