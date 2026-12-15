"""Deterministic scalar acoustic-token baseline for JagX research.

These IDs are quantized log-mel bins, not learned codec codes. This module
provides a reproducible data contract only; it cannot synthesize speech.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np

_SHA256 = set("0123456789abcdef")


def _sha(value: Any, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or not set(value.lower()) <= _SHA256:
        raise ValueError(f"{field} must be a 64-character SHA-256 hex digest")
    return value.lower()


def _canonical_digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def build_scalar_codec_manifest(
    *, sample_rate: int, frame_hop_samples: int, feature_bins: int,
    feature_min: list[float], feature_max: list[float], codebook_size: int = 256,
) -> dict[str, Any]:
    """Create a fixed-range, per-feature scalar quantizer manifest."""
    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
           for v in (sample_rate, frame_hop_samples, feature_bins, codebook_size)):
        raise ValueError("codec dimensions must be positive integers")
    if codebook_size < 2 or codebook_size > 65536:
        raise ValueError("codebook_size must be between 2 and 65536")
    if len(feature_min) != feature_bins or len(feature_max) != feature_bins:
        raise ValueError("calibration range length must match feature_bins")
    lows, highs = [], []
    for low, high in zip(feature_min, feature_max):
        if (isinstance(low, bool) or isinstance(high, bool)
                or not isinstance(low, (int, float)) or not isinstance(high, (int, float))
                or not math.isfinite(low) or not math.isfinite(high) or high <= low):
            raise ValueError("each calibration range must be finite and increasing")
        lows.append(float(low))
        highs.append(float(high))
    body = {
        "schema_version": 1,
        "implementation_status": "deterministic_scalar_quantizer_baseline",
        "codec_type": "independent_log_mel_scalar_bins",
        "sample_rate": sample_rate,
        "frame_hop_samples": frame_hop_samples,
        "feature_bins": feature_bins,
        "codebook_size": codebook_size,
        "feature_min": lows,
        "feature_max": highs,
    }
    return {**body, "manifest_sha256": _canonical_digest(body)}


def validate_codec_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        raise ValueError("codec manifest must be an object")
    expected = build_scalar_codec_manifest(
        sample_rate=manifest.get("sample_rate"),
        frame_hop_samples=manifest.get("frame_hop_samples"),
        feature_bins=manifest.get("feature_bins"),
        feature_min=manifest.get("feature_min"),
        feature_max=manifest.get("feature_max"),
        codebook_size=manifest.get("codebook_size"),
    )
    if manifest.get("schema_version") != 1 or manifest.get("implementation_status") != expected["implementation_status"]:
        raise ValueError("unsupported codec manifest")
    if manifest.get("codec_type") != expected["codec_type"]:
        raise ValueError("unsupported codec type")
    if manifest.get("manifest_sha256") != expected["manifest_sha256"]:
        raise ValueError("codec manifest checksum mismatch")
    return expected


def encode_acoustic_tokens(
    features: np.ndarray, manifest: dict[str, Any], *,
    audio_sha256: str, language: str, speaker_id: str,
) -> dict[str, Any]:
    """Quantize [frames, feature_bins] log-mel values into integer token IDs."""
    codec = validate_codec_manifest(manifest)
    audio_hash = _sha(audio_sha256, "audio_sha256")
    if not isinstance(language, str) or not language.strip():
        raise ValueError("language must be non-empty")
    if not isinstance(speaker_id, str) or not speaker_id.strip():
        raise ValueError("speaker_id must be non-empty")
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != codec["feature_bins"]:
        raise ValueError("features must be a non-empty [frames, feature_bins] matrix")
    if not np.isfinite(values).all():
        raise ValueError("features must contain only finite values")
    low = np.asarray(codec["feature_min"], dtype=np.float32)
    high = np.asarray(codec["feature_max"], dtype=np.float32)
    clipped = np.clip(values, low, high)
    scaled = (clipped - low) / (high - low)
    ids = np.rint(scaled * (codec["codebook_size"] - 1)).astype(np.uint16 if codec["codebook_size"] > 256 else np.uint8)
    return {
        "schema_version": 1,
        "implementation_status": "scalar_tokens_not_neural_codec",
        "codec_manifest_sha256": codec["manifest_sha256"],
        "audio_sha256": audio_hash,
        "language": language,
        "speaker_id": speaker_id,
        "frame_count": int(ids.shape[0]),
        "feature_bins": int(ids.shape[1]),
        "token_ids": ids.astype(int).tolist(),
    }


def decode_acoustic_tokens(record: dict[str, Any], manifest: dict[str, Any]) -> np.ndarray:
    """Reconstruct approximate log-mel features; this is not waveform decoding."""
    codec = validate_codec_manifest(manifest)
    if not isinstance(record, dict) or record.get("schema_version") != 1:
        raise ValueError("token record schema_version must be 1")
    if record.get("implementation_status") != "scalar_tokens_not_neural_codec":
        raise ValueError("unsupported acoustic token record")
    if record.get("codec_manifest_sha256") != codec["manifest_sha256"]:
        raise ValueError("token record codec manifest mismatch")
    ids = np.asarray(record.get("token_ids"), dtype=np.int64)
    if (ids.ndim != 2 or ids.shape[0] == 0 or ids.shape[1] != codec["feature_bins"]
            or record.get("frame_count") != ids.shape[0]
            or record.get("feature_bins") != ids.shape[1]):
        raise ValueError("token IDs must match declared non-empty frame dimensions")
    if np.any(ids < 0) or np.any(ids >= codec["codebook_size"]):
        raise ValueError("token ID is outside codec vocabulary")
    low = np.asarray(codec["feature_min"], dtype=np.float32)
    high = np.asarray(codec["feature_max"], dtype=np.float32)
    return (ids.astype(np.float32) / (codec["codebook_size"] - 1)) * (high - low) + low
