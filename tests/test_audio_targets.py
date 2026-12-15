from __future__ import annotations

import pytest

from jagx.audio_targets import build_prosody_targets

HASH = "c" * 64


def _alignment():
    return {
        "schema_version": 1, "audio_sha256": HASH, "language": "en-NG",
        "speaker_id": "speaker-007", "transcript": "Hello there friend",
        "words": [
            {"text": "Hello", "start": 0.10, "end": 0.55},
            {"text": "there", "start": 0.60, "end": 0.88},
            {"text": "friend", "start": 1.00, "end": 1.42},
        ],
    }


def _prosody():
    return {
        "schema_version": 1, "language": "en-NG",
        "phrases": [
            {"word_start": 0, "word_end": 3, "pitch_semitones": 0.25,
             "rate": 0.95, "pause_after_ms": 250, "boundary": "terminal",
             "delivery": "warm"}
        ],
    }


def _build(alignment=None, prosody=None):
    return build_prosody_targets(
        alignment or _alignment(), prosody or _prosody(),
        audio_duration_seconds=2.0, expected_audio_sha256=HASH,
        expected_language="en-NG", expected_speaker_id="speaker-007",
    )


def test_builds_measured_word_durations_and_reviewed_phrase_targets():
    result = _build()
    assert result["implementation_status"] == "supervised_target_builder_only"
    assert [round(item["duration_ms"]) for item in result["word_targets"]] == [450, 280, 420]
    assert result["phrase_targets"][0]["delivery"] == "warm"


def test_rejects_alignment_for_different_audio_or_speaker():
    alignment = _alignment()
    alignment["audio_sha256"] = "d" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        _build(alignment=alignment)
    alignment = _alignment()
    alignment["speaker_id"] = "speaker-other"
    with pytest.raises(ValueError, match="speaker_id"):
        _build(alignment=alignment)


def test_rejects_incomplete_prosody_coverage():
    prosody = _prosody()
    prosody["phrases"][0]["word_end"] = 2
    with pytest.raises(ValueError, match="cover every word"):
        _build(prosody=prosody)


def test_rejects_nonfinite_or_out_of_bounds_pitch():
    prosody = _prosody()
    prosody["phrases"][0]["pitch_semitones"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        _build(prosody=prosody)
    prosody = _prosody()
    prosody["phrases"][0]["pitch_semitones"] = 7
    with pytest.raises(ValueError, match="pitch_semitones"):
        _build(prosody=prosody)
