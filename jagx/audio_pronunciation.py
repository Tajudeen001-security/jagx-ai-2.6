"""Validation contracts for JagX pronunciation and expressive prosody annotations.

This module validates supplied annotations; it does not infer pronunciations,
convert graphemes to phonemes, or generate acoustic prosody.
"""
from __future__ import annotations

import math
import unicodedata
from typing import Any

_STRESS = {"unstressed", "secondary", "primary"}
_BOUNDARIES = {"none", "minor", "major", "terminal"}
_DELIVERIES = {"neutral", "warm", "gentle", "serious", "excited"}
_PHONEME_LIMIT = 128
_SYLLABLE_LIMIT = 32


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be text")
    result = unicodedata.normalize("NFKC", value).strip()
    if not result:
        raise ValueError(f"{field} must be non-empty")
    return result


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be a finite number")
    return result


def validate_pronunciation_entry(entry: dict[str, Any], *,
                                 expected_language: str) -> dict[str, Any]:
    """Validate a reviewed word pronunciation with syllable and stress spans.

    Phoneme labels are intentionally treated as opaque symbols (for example,
    IPA strings or a documented project inventory); no phonetic correctness
    is inferred by this validator.
    """
    if not isinstance(entry, dict) or entry.get("schema_version") != 1:
        raise ValueError("pronunciation schema_version must be 1")
    language = _text(entry.get("language"), "language")
    if language != expected_language:
        raise ValueError("pronunciation language does not match requested language")
    word = _text(entry.get("word"), "word")
    source = _text(entry.get("source"), "source")
    if entry.get("human_reviewed") is not True:
        raise ValueError("pronunciation entry must be human-reviewed")
    confidence = _number(entry.get("confidence"), "confidence")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    phonemes = entry.get("phonemes")
    syllables = entry.get("syllables")
    if not isinstance(phonemes, list) or not 1 <= len(phonemes) <= _PHONEME_LIMIT:
        raise ValueError("phonemes must be a non-empty bounded list")
    normalized_phones = [_text(phone, "phoneme") for phone in phonemes]
    if not isinstance(syllables, list) or not 1 <= len(syllables) <= _SYLLABLE_LIMIT:
        raise ValueError("syllables must be a non-empty bounded list")

    normalized_syllables: list[dict[str, Any]] = []
    next_phone = 0
    primary_count = 0
    for index, syllable in enumerate(syllables):
        if not isinstance(syllable, dict):
            raise ValueError(f"syllable {index} must be an object")
        start = syllable.get("phoneme_start")
        end = syllable.get("phoneme_end")
        if (isinstance(start, bool) or not isinstance(start, int)
                or isinstance(end, bool) or not isinstance(end, int)):
            raise ValueError("syllable phoneme boundaries must be integer indices")
        if start != next_phone or end <= start or end > len(normalized_phones):
            raise ValueError("syllables must cover phonemes contiguously and in order")
        stress = syllable.get("stress")
        if stress not in _STRESS:
            raise ValueError("syllable stress must be unstressed, secondary, or primary")
        primary_count += stress == "primary"
        normalized_syllables.append({
            "phoneme_start": start, "phoneme_end": end, "stress": stress
        })
        next_phone = end
    if next_phone != len(normalized_phones):
        raise ValueError("syllables must cover every phoneme")
    if primary_count > 1:
        raise ValueError("a pronunciation entry may have at most one primary-stress syllable")

    return {
        "schema_version": 1, "implementation_status": "annotation_validation_only",
        "language": language, "word": word, "phonemes": normalized_phones,
        "syllables": normalized_syllables, "source": source,
        "human_reviewed": True, "confidence": confidence,
    }


def validate_prosody_plan(plan: dict[str, Any], *,
                          expected_language: str,
                          expected_word_count: int) -> dict[str, Any]:
    """Validate phrase-level pitch/rate/delivery hints for a text sequence.

    Pitch is relative semitones from the speaker's neutral baseline, not an
    absolute frequency. Values are bounded hints, not synthesized output.
    """
    if not isinstance(plan, dict) or plan.get("schema_version") != 1:
        raise ValueError("prosody schema_version must be 1")
    language = _text(plan.get("language"), "language")
    if language != expected_language:
        raise ValueError("prosody language does not match requested language")
    if (isinstance(expected_word_count, bool) or not isinstance(expected_word_count, int)
            or expected_word_count < 1):
        raise ValueError("expected_word_count must be a positive integer")
    phrases = plan.get("phrases")
    if not isinstance(phrases, list) or not phrases:
        raise ValueError("prosody plan requires a non-empty phrases list")

    result: list[dict[str, Any]] = []
    next_word = 0
    for index, phrase in enumerate(phrases):
        if not isinstance(phrase, dict):
            raise ValueError(f"phrase {index} must be an object")
        start, end = phrase.get("word_start"), phrase.get("word_end")
        if (isinstance(start, bool) or not isinstance(start, int)
                or isinstance(end, bool) or not isinstance(end, int)):
            raise ValueError("phrase word boundaries must be integer indices")
        if start != next_word or end <= start or end > expected_word_count:
            raise ValueError("phrases must cover words contiguously and in order")
        pitch = _number(phrase.get("pitch_semitones", 0.0), "pitch_semitones")
        rate = _number(phrase.get("rate", 1.0), "rate")
        pause = _number(phrase.get("pause_after_ms", 0.0), "pause_after_ms")
        if not -6.0 <= pitch <= 6.0:
            raise ValueError("pitch_semitones must be between -6 and 6")
        if not 0.65 <= rate <= 1.5:
            raise ValueError("rate must be between 0.65 and 1.5")
        if not 0.0 <= pause <= 5000.0:
            raise ValueError("pause_after_ms must be between 0 and 5000")
        boundary = phrase.get("boundary", "none")
        delivery = phrase.get("delivery", "neutral")
        if boundary not in _BOUNDARIES:
            raise ValueError("unsupported phrase boundary")
        if delivery not in _DELIVERIES:
            raise ValueError("unsupported delivery style")
        result.append({
            "word_start": start, "word_end": end,
            "pitch_semitones": pitch, "rate": rate,
            "pause_after_ms": pause, "boundary": boundary,
            "delivery": delivery,
        })
        next_word = end
    if next_word != expected_word_count:
        raise ValueError("prosody phrases must cover every word")
    return {
        "schema_version": 1, "implementation_status": "annotation_validation_only",
        "language": language, "phrases": result,
    }
