"""Strict provenance and WAV validation for native JagX speech datasets.

This is an intake/audit layer only; it does not decode, train on, or synthesize audio.
"""
from __future__ import annotations

import hashlib
import wave
from pathlib import Path
from typing import Any

from .audio_config import AudioConfig

_ALLOWED_SPLITS = {"train", "validation", "test"}


def _sha256(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def validate_audio_manifest(
    manifest: dict[str, Any],
    dataset_root: str | Path,
    *,
    allowed_licenses: set[str],
    config: AudioConfig | None = None,
) -> dict[str, Any]:
    """Validate consent, rights, provenance, hashes and bounded PCM WAV metadata.

    Each file record requires: path, sha256, source, license, language, split,
    transcript, pseudonymous speaker_id, speaker_consent (true), and
    consent_reference. Paths must remain inside dataset_root.
    """
    config = config or AudioConfig()
    if not allowed_licenses or any(not item.strip() for item in allowed_licenses):
        raise ValueError("an explicit non-empty audio license allowlist is required")
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("audio manifest schema_version must be 1")
    records = manifest.get("files")
    if not isinstance(records, list) or not records:
        raise ValueError("audio manifest must contain a non-empty files list")

    root = Path(dataset_root).resolve(strict=True)
    accepted: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for index, item in enumerate(records):
        if not isinstance(item, dict):
            raise ValueError(f"audio record {index} must be an object")
        required = (
            "path", "sha256", "source", "license", "language", "split",
            "transcript", "speaker_id", "speaker_consent", "consent_reference",
        )
        missing = [key for key in required if key not in item]
        if missing:
            raise ValueError(f"audio record {index} missing: {', '.join(missing)}")
        for key in ("source", "license", "language", "transcript", "speaker_id",
                    "consent_reference", "sha256"):
            if not isinstance(item[key], str) or not item[key].strip():
                raise ValueError(f"audio record {index} requires non-empty {key}")
        if item["license"] not in allowed_licenses:
            raise ValueError(f"audio license {item['license']!r} is not approved")
        if item["speaker_consent"] is not True:
            raise ValueError("speaker consent must be explicitly documented as true")
        if item["split"] not in _ALLOWED_SPLITS:
            raise ValueError("audio split must be train, validation, or test")

        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("audio path must be a safe relative path")
        candidate = root / relative
        if any(part.is_symlink() for part in [candidate, *candidate.parents] if part != root):
            raise ValueError("audio paths must not traverse symlinks")
        path = candidate.resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file() or path.suffix.lower() != ".wav":
            raise ValueError("audio file must be a WAV inside dataset_root")
        rel_key = path.relative_to(root).as_posix()
        if rel_key in seen_paths:
            raise ValueError(f"duplicate audio path: {rel_key}")
        seen_paths.add(rel_key)

        actual_hash = _sha256(path)
        if actual_hash != item["sha256"].lower():
            raise ValueError(f"audio SHA-256 mismatch: {rel_key}")
        try:
            with wave.open(str(path), "rb") as audio:
                channels = audio.getnchannels()
                sample_width = audio.getsampwidth()
                sample_rate = audio.getframerate()
                frames = audio.getnframes()
                compression = audio.getcomptype()
        except (wave.Error, EOFError) as exc:
            raise ValueError(f"invalid PCM WAV file: {rel_key}") from exc
        if channels != 1 or sample_width != 2 or compression != "NONE":
            raise ValueError("audio must be uncompressed mono 16-bit PCM WAV")
        if sample_rate != config.sample_rate:
            raise ValueError(
                f"audio sample rate {sample_rate} does not match configured "
                f"{config.sample_rate} Hz"
            )
        duration = frames / sample_rate
        if frames <= 0 or duration > config.max_audio_seconds:
            raise ValueError("audio duration must be positive and within configured limit")
        accepted.append({
            "path": rel_key, "sha256": actual_hash, "source": item["source"],
            "license": item["license"], "language": item["language"],
            "split": item["split"], "transcript": item["transcript"],
            "speaker_id": item["speaker_id"], "duration_seconds": duration,
            "sample_rate": sample_rate, "channels": channels,
        })
    return {
        "schema_version": 1,
        "implementation_status": "audit_only",
        "files_validated": len(accepted),
        "total_duration_seconds": sum(item["duration_seconds"] for item in accepted),
        "languages": sorted({item["language"] for item in accepted}),
        "splits": {split: sum(item["split"] == split for item in accepted)
                   for split in sorted(_ALLOWED_SPLITS)},
        "files": accepted,
    }
