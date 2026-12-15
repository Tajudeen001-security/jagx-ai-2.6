"""Validation-only text/audio timing annotations for native JagX speech research.

This module validates human- or tool-produced annotations. It does not perform
forced alignment, grapheme-to-phoneme conversion, or speech recognition.
"""
from __future__ import annotations
import math
import re
import unicodedata
from typing import Any

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)

def normalize_transcript(text: str) -> str:
    """Apply conservative Unicode normalization and collapse whitespace."""
    if not isinstance(text, str):
        raise ValueError("transcript must be text")
    return " ".join(unicodedata.normalize("NFKC", text).replace("’", "'").split())

def transcript_words(text: str) -> list[str]:
    """Return case-folded lexical words; punctuation is not a timed word."""
    return [match.casefold() for match in _WORD_RE.findall(normalize_transcript(text))]

def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    return number

def _interval(item: dict[str, Any], *, duration: float, label: str) -> tuple[float, float]:
    start = _finite_number(item.get("start"), f"{label}.start")
    end = _finite_number(item.get("end"), f"{label}.end")
    if start < 0 or end <= start or end > duration:
        raise ValueError(f"{label} interval must be positive and inside audio duration")
    return start, end

def validate_alignment_record(record: dict[str, Any], *, audio_duration_seconds: float,
                              expected_audio_sha256: str, expected_language: str,
                              expected_speaker_id: str) -> dict[str, Any]:
    """Validate word/optional phoneme timestamps against a known audio asset."""
    if not isinstance(record, dict) or record.get("schema_version") != 1:
        raise ValueError("alignment schema_version must be 1")
    duration = _finite_number(audio_duration_seconds, "audio_duration_seconds")
    if duration <= 0:
        raise ValueError("audio duration must be positive")
    if not isinstance(expected_audio_sha256, str) or not _SHA256_RE.fullmatch(expected_audio_sha256.lower()):
        raise ValueError("expected audio SHA-256 must contain 64 hexadecimal characters")
    if record.get("audio_sha256") != expected_audio_sha256.lower():
        raise ValueError("alignment audio SHA-256 does not match source audio")
    for field, expected in (("language", expected_language), ("speaker_id", expected_speaker_id)):
        if not isinstance(expected, str) or not expected.strip():
            raise ValueError(f"expected {field} must be non-empty")
        if record.get(field) != expected:
            raise ValueError(f"alignment {field} does not match source manifest")

    transcript = normalize_transcript(record.get("transcript"))
    expected_words = transcript_words(transcript)
    annotations = record.get("words")
    if not expected_words or not isinstance(annotations, list):
        raise ValueError("alignment requires transcript words and a words list")
    if len(annotations) != len(expected_words):
        raise ValueError("word timing count must match transcript lexical words")

    accepted_words: list[dict[str, Any]] = []
    previous_end = 0.0
    for index, (annotation, expected_word) in enumerate(zip(annotations, expected_words)):
        if not isinstance(annotation, dict):
            raise ValueError(f"word annotation {index} must be an object")
        text = annotation.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"word annotation {index} requires text")
        if transcript_words(text) != [expected_word]:
            raise ValueError(f"word annotation {index} does not match transcript order")
        start, end = _interval(annotation, duration=duration, label=f"word[{index}]")
        if start < previous_end:
            raise ValueError("word intervals must be ordered and non-overlapping")
        previous_end = end
        accepted: dict[str, Any] = {"text": normalize_transcript(text), "start": start, "end": end}
        if "pause_after_ms" in annotation:
            pause = _finite_number(annotation["pause_after_ms"], f"word[{index}].pause_after_ms")
            if pause < 0 or pause > 10000:
                raise ValueError("pause_after_ms must be between 0 and 10000")
            accepted["pause_after_ms"] = pause
        if "phonemes" in annotation:
            phonemes = annotation["phonemes"]
            if not isinstance(phonemes, list) or not phonemes:
                raise ValueError("phonemes must be a non-empty list when provided")
            accepted_phones: list[dict[str, Any]] = []
            phone_end = start
            for phone_index, phone in enumerate(phonemes):
                if not isinstance(phone, dict):
                    raise ValueError("phoneme annotation must be an object")
                symbol = phone.get("text")
                if not isinstance(symbol, str) or not symbol.strip():
                    raise ValueError("phoneme text must be non-empty")
                phone_start, phone_stop = _interval(phone, duration=duration,
                    label=f"word[{index}].phoneme[{phone_index}]")
                if phone_start < start or phone_stop > end or phone_start < phone_end:
                    raise ValueError("phoneme intervals must be ordered inside their word interval")
                phone_end = phone_stop
                accepted_phones.append({"text": unicodedata.normalize("NFKC", symbol).strip(),
                                        "start": phone_start, "end": phone_stop})
            accepted["phonemes"] = accepted_phones
        accepted_words.append(accepted)
    return {"schema_version": 1, "implementation_status": "annotation_validation_only",
            "audio_sha256": expected_audio_sha256.lower(), "language": expected_language,
            "speaker_id": expected_speaker_id, "transcript": transcript, "words": accepted_words}
