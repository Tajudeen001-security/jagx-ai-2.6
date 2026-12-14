"""Validated configuration for the planned native JagX audio stack.

This module defines configuration contracts only. It does not implement speech
recognition, a neural audio codec, speech synthesis, or streaming inference.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass
class AudioConfig:
    schema_version: int = 1
    implementation_status: str = "specification_only"
    sample_rate: int = 24000
    frame_hop_samples: int = 256
    mel_bins: int = 100
    text_vocab_size: int = 32000
    codec_codebooks: int = 8
    codec_codebook_size: int = 1024
    max_audio_seconds: int = 20
    streaming_chunk_ms: int = 500
    target_first_audio_ms: int = 700
    speaker_embedding_dim: int = 256
    allow_voice_cloning: bool = False
    require_dataset_consent: bool = True
    require_license_metadata: bool = True

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported JagX audio config schema_version")
        if self.implementation_status != "specification_only":
            raise ValueError("audio config must not claim an unimplemented runtime")
        positive = (
            self.sample_rate, self.frame_hop_samples, self.mel_bins,
            self.text_vocab_size, self.codec_codebooks, self.codec_codebook_size,
            self.max_audio_seconds, self.streaming_chunk_ms,
            self.target_first_audio_ms, self.speaker_embedding_dim,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("audio dimensions and timing values must be positive")
        if self.sample_rate not in {16000, 22050, 24000, 44100, 48000}:
            raise ValueError("sample_rate must be a supported audio rate")
        if self.streaming_chunk_ms > self.max_audio_seconds * 1000:
            raise ValueError("streaming chunk cannot exceed maximum audio duration")
        if self.allow_voice_cloning:
            raise ValueError(
                "voice cloning is disabled until explicit speaker-consent, "
                "identity-protection, and misuse-evaluation gates exist"
            )
        if not self.require_dataset_consent or not self.require_license_metadata:
            raise ValueError("native audio training requires consent and license metadata")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "AudioConfig":
        allowed = {field.name for field in fields(cls)}
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"unknown audio config keys: {', '.join(sorted(unknown))}")
        return cls(**values)

    @classmethod
    def load(cls, path: str | Path) -> "AudioConfig":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("audio config root must be a JSON object")
        return cls.from_dict(values)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
