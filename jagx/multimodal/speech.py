"""Bounded text-to-speech adapter for an OpenAI-compatible provider."""
from __future__ import annotations

from urllib.parse import urlparse

import httpx

from ..providers.base import ProviderError


_FORMATS = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "opus": "audio/ogg",
    "aac": "audio/aac",
    "flac": "audio/flac",
}
MAX_AUDIO_BYTES = 10 * 1024 * 1024


def synthesize_speech(
    text: str,
    *,
    base_url: str,
    api_key: str,
    model: str,
    voice: str = "alloy",
    response_format: str = "mp3",
    timeout_seconds: float = 120.0,
    client: httpx.Client | None = None,
) -> tuple[bytes, str]:
    """Synthesize speech; only bounded audio bytes are returned to the caller."""
    if not isinstance(text, str) or not text.strip() or len(text) > 4000:
        raise ValueError("speech text must contain 1–4,000 characters")
    if not api_key or not model:
        raise ValueError("speech provider credentials and model are required")
    if not isinstance(voice, str) or not voice.strip() or len(voice) > 64:
        raise ValueError("voice must contain 1–64 characters")
    if response_format not in _FORMATS:
        raise ValueError("supported speech formats: mp3, wav, opus, aac and flac")
    if not 1 <= timeout_seconds <= 180:
        raise ValueError("speech timeout must be between 1 and 180 seconds")
    parsed = urlparse(base_url)
    local_http = parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    if (parsed.scheme != "https" and not local_http) or not parsed.netloc:
        raise ValueError("speech provider endpoint must use HTTPS (HTTP is allowed only for localhost)")
    url = base_url.rstrip("/") + "/audio/speech"
    payload = {"model": model, "input": text, "voice": voice, "response_format": response_format}
    session = client or httpx.Client(timeout=timeout_seconds)
    owns_client = client is None
    try:
        with session.stream(
            "POST", url, json=payload,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_seconds,
        ) as response:
            response.raise_for_status()
            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_bytes():
                total += len(chunk)
                if total > MAX_AUDIO_BYTES:
                    raise ValueError("generated audio exceeds the 10 MiB response limit")
                chunks.append(chunk)
            content = b"".join(chunks)
        if not content:
            raise ValueError("speech provider returned empty audio")
        if response_format == "wav" and not (
            content.startswith(b"RIFF") and b"WAVE" in content[:16]
        ):
            raise ValueError("speech provider returned invalid WAV audio")
        if response_format in {"opus", "flac"}:
            signature = b"OggS" if response_format == "opus" else b"fLaC"
            if not content.startswith(signature):
                raise ValueError(f"speech provider returned invalid {response_format.upper()} audio")
        if response_format == "mp3" and not (
            content.startswith(b"ID3") or (
                len(content) >= 2 and content[0] == 0xFF and content[1] & 0xE0 == 0xE0
            )
        ):
            raise ValueError("speech provider returned invalid MP3 audio")
        return content, _FORMATS[response_format]
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        raise ProviderError(f"speech synthesis request failed: {type(exc).__name__}") from exc
    finally:
        if owns_client:
            session.close()
