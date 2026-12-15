from __future__ import annotations

import pytest

from jagx.audio_pronunciation import (
    validate_pronunciation_entry,
    validate_prosody_plan,
)


def _pronunciation():
    return {
        "schema_version": 1, "language": "en-NG", "word": "JagX",
        "phonemes": ["dʒ", "æ", "ɡ", "ɛ", "ks"],
        "syllables": [
            {"phoneme_start": 0, "phoneme_end": 2, "stress": "primary"},
            {"phoneme_start": 2, "phoneme_end": 5, "stress": "unstressed"},
        ],
        "source": "approved pronunciation review v1",
        "human_reviewed": True, "confidence": 0.95,
    }


def _prosody():
    return {
        "schema_version": 1, "language": "en-NG",
        "phrases": [
            {"word_start": 0, "word_end": 3, "pitch_semitones": 0.5,
             "rate": 0.96, "pause_after_ms": 120, "boundary": "minor",
             "delivery": "warm"},
            {"word_start": 3, "word_end": 5, "pitch_semitones": -0.5,
             "rate": 1.0, "pause_after_ms": 350, "boundary": "terminal",
             "delivery": "neutral"},
        ],
    }


def test_valid_reviewed_pronunciation_is_normalized():
    result = validate_pronunciation_entry(_pronunciation(), expected_language="en-NG")
    assert result["implementation_status"] == "annotation_validation_only"
    assert result["syllables"][0]["stress"] == "primary"


def test_pronunciation_requires_human_review_and_language_match():
    entry = _pronunciation()
    entry["human_reviewed"] = False
    with pytest.raises(ValueError, match="human-reviewed"):
        validate_pronunciation_entry(entry, expected_language="en-NG")
    entry = _pronunciation()
    with pytest.raises(ValueError, match="language"):
        validate_pronunciation_entry(entry, expected_language="en-GB")


def test_syllables_must_cover_phonemes_contiguously():
    entry = _pronunciation()
    entry["syllables"][1]["phoneme_start"] = 3
    with pytest.raises(ValueError, match="contiguously"):
        validate_pronunciation_entry(entry, expected_language="en-NG")


def test_pronunciation_rejects_multiple_primary_stresses():
    entry = _pronunciation()
    entry["syllables"][1]["stress"] = "primary"
    with pytest.raises(ValueError, match="at most one"):
        validate_pronunciation_entry(entry, expected_language="en-NG")


def test_pronunciation_rejects_unreviewed_or_invalid_confidence():
    entry = _pronunciation()
    entry["confidence"] = 1.5
    with pytest.raises(ValueError, match="between 0 and 1"):
        validate_pronunciation_entry(entry, expected_language="en-NG")


def test_valid_prosody_plan_covers_all_words():
    result = validate_prosody_plan(_prosody(), expected_language="en-NG",
                                   expected_word_count=5)
    assert result["phrases"][0]["delivery"] == "warm"
    assert result["phrases"][1]["boundary"] == "terminal"


def test_prosody_requires_contiguous_word_coverage():
    plan = _prosody()
    plan["phrases"][1]["word_start"] = 4
    with pytest.raises(ValueError, match="contiguously"):
        validate_prosody_plan(plan, expected_language="en-NG",
                              expected_word_count=5)


def test_prosody_bounds_pitch_rate_and_pause():
    plan = _prosody()
    plan["phrases"][0]["pitch_semitones"] = 9
    with pytest.raises(ValueError, match="pitch_semitones"):
        validate_prosody_plan(plan, expected_language="en-NG",
                              expected_word_count=5)
    plan = _prosody()
    plan["phrases"][0]["rate"] = 2.0
    with pytest.raises(ValueError, match="rate"):
        validate_prosody_plan(plan, expected_language="en-NG",
                              expected_word_count=5)


def test_prosody_rejects_nonfinite_pause_and_unknown_delivery():
    plan = _prosody()
    plan["phrases"][0]["pause_after_ms"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        validate_prosody_plan(plan, expected_language="en-NG",
                              expected_word_count=5)
    plan = _prosody()
    plan["phrases"][0]["delivery"] = "dramatic"
    with pytest.raises(ValueError, match="delivery"):
        validate_prosody_plan(plan, expected_language="en-NG",
                              expected_word_count=5)
