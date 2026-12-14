from __future__ import annotations

import hashlib
import wave

import pytest

from jagx.audio_data import validate_audio_manifest


def _wav(path, *, rate=24000, channels=1, width=2, frames=2400):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(width)
        audio.setframerate(rate)
        audio.writeframes(b"\\x00" * frames * channels * width)


def _manifest(path):
    return {
        "schema_version": 1,
        "files": [{
            "path": "sample.wav",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "source": "consented studio recording",
            "license": "CC-BY-4.0",
            "language": "en-NG",
            "split": "train",
            "transcript": "Good evening, how are you?",
            "speaker_id": "speaker-pseudonym-001",
            "speaker_consent": True,
            "consent_reference": "consent-record-001",
        }],
    }


def test_valid_audio_manifest_is_audited(tmp_path):
    path = tmp_path / "sample.wav"
    _wav(path)
    result = validate_audio_manifest(
        _manifest(path), tmp_path, allowed_licenses={"CC-BY-4.0"}
    )
    assert result["implementation_status"] == "audit_only"
    assert result["files_validated"] == 1
    assert result["languages"] == ["en-NG"]
    assert result["splits"]["train"] == 1


def test_audio_manifest_requires_explicit_consent(tmp_path):
    path = tmp_path / "sample.wav"
    _wav(path)
    manifest = _manifest(path)
    manifest["files"][0]["speaker_consent"] = False
    with pytest.raises(ValueError, match="consent"):
        validate_audio_manifest(manifest, tmp_path, allowed_licenses={"CC-BY-4.0"})


def test_audio_manifest_rejects_unapproved_license(tmp_path):
    path = tmp_path / "sample.wav"
    _wav(path)
    with pytest.raises(ValueError, match="not approved"):
        validate_audio_manifest(_manifest(path), tmp_path, allowed_licenses={"MIT"})


def test_audio_manifest_rejects_hash_mismatch(tmp_path):
    path = tmp_path / "sample.wav"
    _wav(path)
    manifest = _manifest(path)
    manifest["files"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_audio_manifest(manifest, tmp_path, allowed_licenses={"CC-BY-4.0"})


def test_audio_manifest_rejects_wrong_sample_rate(tmp_path):
    path = tmp_path / "sample.wav"
    _wav(path, rate=16000)
    with pytest.raises(ValueError, match="sample rate"):
        validate_audio_manifest(_manifest(path), tmp_path, allowed_licenses={"CC-BY-4.0"})


def test_audio_manifest_rejects_path_traversal(tmp_path):
    path = tmp_path / "sample.wav"
    _wav(path)
    manifest = _manifest(path)
    manifest["files"][0]["path"] = "../sample.wav"
    with pytest.raises(ValueError, match="safe relative"):
        validate_audio_manifest(manifest, tmp_path, allowed_licenses={"CC-BY-4.0"})
