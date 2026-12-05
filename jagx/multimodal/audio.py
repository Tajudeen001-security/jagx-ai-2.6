"""Bounded audio validation and speech transcription adapter."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePath
from urllib.parse import urlparse

import httpx


@dataclass(frozen=True)
class AudioInput:
    filename: str
    content: bytes
    content_type: str

    MAX_BYTES = 10 * 1024 * 1024

    def __post_init__(self) -> None:
        suffix = PurePath(self.filename).suffix.lower()
        signatures = {
            ".wav": (b"RIFF", "audio/wav"),
            ".mp3": (b"ID3", "audio/mpeg"),
            ".m4a": (b"ftyp", "audio/mp4"),
            ".webm": (bytes.fromhex("1a45dfa3"), "audio/webm"),
            ".ogg": (b"OggS", "audio/ogg"),
            ".flac": (b"fLaC", "audio/flac"),
        }
        if suffix not in signatures:
            raise ValueError("supported audio formats: WAV, MP3, M4A, WebM, OGG and FLAC")
        if not isinstance(self.content, bytes) or not self.content:
            raise ValueError("audio content must be non-empty bytes")
        if len(self.content) > self.MAX_BYTES:
            raise ValueError("audio upload exceeds the 10 MiB limit")
        signature, mime = signatures[suffix]
        if suffix == ".wav":
            valid = self.content.startswith(signature) and b"WAVE" in self.content[:16]
        elif suffix == ".mp3":
            valid = self.content.startswith(signature) or (
                len(self.content) >= 2 and self.content[0] == 0xFF
                and self.content[1] & 0xE0 == 0xE0
            )
        elif suffix == ".m4a":
            valid = len(self.content) >= 8 and self.content[4:8] == signature
        else:
            valid = self.content.startswith(signature)
        if not valid:
            raise ValueError("audio file signature does not match its extension")
        object.__setattr__(self, "content_type", mime)


def transcribe_audio(
    audio: AudioInput,
    *,
    base_url: str,
    api_key: str,
    model: str,
    language: str | None = None,
    prompt: str | None = None,
    timeout_seconds: float = 120.0,
    client: httpx.Client | None = None,
) -> str:
    """Send validated audio to the configured transcription endpoint only."""
    if not isinstance(audio, AudioInput):
        raise ValueError("audio must be a validated AudioInput")
    if not api_key or not model:
        raise ValueError("audio provider credentials and model are required")
    if not 1 <= timeout_seconds <= 180:
        raise ValueError("audio transcription timeout must be between 1 and 180 seconds")
    if language is not None and (len(language) > 32 or not language.replace("-", "").isalpha()):
        raise ValueError("language must be a short language code such as en or yo")
    if prompt is not None and len(prompt) > 500:
        raise ValueError("transcription prompt must be at most 500 characters")
    parsed = urlparse(base_url)
    local_http = parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    if (parsed.scheme != "https" and not local_http) or not parsed.netloc:
        raise ValueError("audio provider endpoint must use HTTPS (HTTP is allowed only for localhost)")
    url = base_url.rstrip("/") + "/audio/transcriptions"
    data = {"model": model}
    if language:
        data["language"] = language
    if prompt:
        data["prompt"] = prompt
    files = {"file": (audio.filename, audio.content, audio.content_type)}
    try:
        if client is not None:
            response = client.post(
                url, data=data, files=files,
                headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout_seconds,
            )
        else:
            with httpx.Client(timeout=timeout_seconds) as session:
                response = session.post(
                    url, data=data, files=files,
                    headers={"Authorization": f"Bearer {api_key}"},
                )
        response.raise_for_status()
        result = response.json()
        text = result.get("text") if isinstance(result, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise ValueError("transcription provider returned no text")
        return text.strip()
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        from ..providers.base import ProviderError
        raise ProviderError(f"audio transcription request failed: {type(exc).__name__}") from exc
