"""Offline corpus quality and provenance auditing for JagX."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ALLOWED_EXTENSIONS = {".txt", ".md", ".text"}

def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def audit_files(paths: list[str], *, language: str, source: str, license_name: str) -> dict:
    records, issues, seen = [], [], {}
    for raw in paths:
        path = Path(raw)
        item = {"path": str(path), "language": language, "source": source, "license": license_name}
        if not path.is_file():
            issues.append({"path": str(path), "issue": "missing_or_not_a_file"})
            records.append(item)
            continue
        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            issues.append({"path": str(path), "issue": "unsupported_extension"})
            records.append(item)
            continue
        data = path.read_bytes()
        item.update({"bytes": len(data), "sha256": digest(data)})
        if item["sha256"] in seen:
            issues.append({"path": str(path), "issue": "duplicate_content", "duplicate_of": seen[item["sha256"]]})
        else:
            seen[item["sha256"]] = str(path)
        try:
            content = data.decode("utf-8")
        except UnicodeDecodeError:
            issues.append({"path": str(path), "issue": "invalid_utf8"})
            records.append(item)
            continue
        item.update({"characters": len(content), "words": len(content.split())})
        if not content.strip():
            issues.append({"path": str(path), "issue": "empty_file"})
        if "\ufffd" in content:
            issues.append({"path": str(path), "issue": "replacement_character_present"})
        controls = sum(1 for char in content if ord(char) < 32 and char not in "\n\r\t\f")
        if controls:
            issues.append({"path": str(path), "issue": f"unexpected_control_characters:{controls}"})
        if not all(value.strip() for value in (language, source, license_name)):
            issues.append({"path": str(path), "issue": "missing_language_source_or_license_metadata"})
        records.append(item)
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tool": "JagX local corpus auditor",
        "files": records,
        "issues": issues,
        "summary": {
            "files": len(records),
            "readable_files": sum("sha256" in item and "characters" in item for item in records),
            "issues": len(issues),
            "unique_content_hashes": len(seen),
        },
    }

def validate_manifest(manifest: dict, check_files: bool = True) -> list[str]:
    errors = []
    if manifest.get("schema_version") != 1:
        errors.append("unsupported or missing schema_version (expected 1)")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        errors.append("manifest files must be a non-empty list")
        return errors
    for index, item in enumerate(files):
        prefix = f"files[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{prefix} must be an object")
            continue
        for field in ("path", "language", "source", "license", "sha256"):
            if not str(item.get(field, "")).strip():
                errors.append(f"{prefix}.{field} is required")
        if item.get("sha256") and not re.fullmatch(r"[0-9a-f]{64}", str(item["sha256"])):
            errors.append(f"{prefix}.sha256 must be a 64-character SHA-256 hex digest")
        if check_files and item.get("path") and item.get("sha256"):
            path = Path(item["path"])
            if not path.is_file():
                errors.append(f"{prefix}.path does not exist: {path}")
            elif digest(path.read_bytes()) != item["sha256"]:
                errors.append(f"{prefix}.sha256 does not match current file: {path}")
    return errors

def main() -> None:
    parser = argparse.ArgumentParser(description="Audit JagX local training datasets")
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create")
    create.add_argument("--input", nargs="+", required=True)
    create.add_argument("--language", required=True)
    create.add_argument("--source", required=True)
    create.add_argument("--license", required=True, dest="license_name")
    create.add_argument("--out", default="data/manifest.json")
    check = sub.add_parser("validate")
    check.add_argument("--manifest", default="data/manifest.json")
    args = parser.parse_args()
    if args.command == "create":
        result = audit_files(args.input, language=args.language, source=args.source, license_name=args.license_name)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result["summary"], indent=2))
        if result["issues"]:
            raise SystemExit(1)
    else:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        errors = validate_manifest(manifest)
        print(json.dumps({"valid": not errors, "errors": errors}, indent=2))
        if errors:
            raise SystemExit(1)

if __name__ == "__main__":
    main()
