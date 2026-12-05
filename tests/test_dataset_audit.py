from pathlib import Path
from jagx.dataset_audit import audit_files, validate_manifest

def test_audit_and_validate(tmp_path: Path):
    file = tmp_path / "yoruba.txt"
    file.write_text("E kaaro. Bawo ni?", encoding="utf-8")
    manifest = audit_files([str(file)], language="yo", source="community authored", license_name="CC-BY-4.0")
    assert manifest["summary"]["issues"] == 0
    assert validate_manifest(manifest) == []

def test_duplicate_and_empty_detection(tmp_path: Path):
    a, b, empty = tmp_path / "a.txt", tmp_path / "b.txt", tmp_path / "empty.txt"
    a.write_text("same", encoding="utf-8")
    b.write_text("same", encoding="utf-8")
    empty.write_text("", encoding="utf-8")
    result = audit_files([str(a), str(b), str(empty)], language="en", source="test", license_name="CC0")
    issues = {entry["issue"] for entry in result["issues"]}
    assert "duplicate_content" in issues and "empty_file" in issues

def test_changed_source_is_detected(tmp_path: Path):
    file = tmp_path / "source.txt"
    file.write_text("before", encoding="utf-8")
    manifest = audit_files([str(file)], language="en", source="test", license_name="CC0")
    file.write_text("after", encoding="utf-8")
    assert any("sha256 does not match" in error for error in validate_manifest(manifest))
