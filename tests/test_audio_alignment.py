from __future__ import annotations
import pytest
from jagx.audio_alignment import normalize_transcript, transcript_words, validate_alignment_record

AUDIO_HASH = "a" * 64

def _record():
    return {"schema_version": 1, "audio_sha256": AUDIO_HASH, "language": "en-NG",
        "speaker_id": "speaker-001", "transcript": "Good evening, how are you?",
        "words": [{"text": "Good", "start": 0.10, "end": 0.35},
                  {"text": "evening", "start": 0.38, "end": 0.80, "pause_after_ms": 180},
                  {"text": "how", "start": 0.98, "end": 1.15},
                  {"text": "are", "start": 1.16, "end": 1.28},
                  {"text": "you", "start": 1.30, "end": 1.55}]}

def _validate(record):
    return validate_alignment_record(record, audio_duration_seconds=2.0,
        expected_audio_sha256=AUDIO_HASH, expected_language="en-NG",
        expected_speaker_id="speaker-001")

def test_normalization_and_word_tokenization_are_unicode_aware():
    assert normalize_transcript("  Good   evening,  how are you? ") == "Good evening, how are you?"
    assert transcript_words("I’m ready — déjà vu!") == ["i'm", "ready", "déjà", "vu"]

def test_valid_word_timing_and_pause_annotations_are_preserved():
    result = _validate(_record())
    assert result["implementation_status"] == "annotation_validation_only"
    assert len(result["words"]) == 5
    assert result["words"][1]["pause_after_ms"] == 180.0

def test_valid_nested_phoneme_timing_is_preserved():
    record = _record()
    record["words"][0]["phonemes"] = [
        {"text": "G", "start": 0.10, "end": 0.18},
        {"text": "UH", "start": 0.18, "end": 0.25},
        {"text": "D", "start": 0.25, "end": 0.35}]
    result = _validate(record)
    assert [phone["text"] for phone in result["words"][0]["phonemes"]] == ["G", "UH", "D"]

def test_rejects_word_count_or_transcript_mismatch():
    record = _record()
    record["words"].pop()
    with pytest.raises(ValueError, match="count"):
        _validate(record)

def test_rejects_overlapping_or_out_of_order_words():
    record = _record()
    record["words"][2]["start"] = 0.70
    with pytest.raises(ValueError, match="non-overlapping"):
        _validate(record)

def test_rejects_word_interval_outside_audio():
    record = _record()
    record["words"][-1]["end"] = 2.1
    with pytest.raises(ValueError, match="inside audio"):
        _validate(record)

def test_rejects_phonemes_outside_parent_word():
    record = _record()
    record["words"][0]["phonemes"] = [{"text": "G", "start": 0.05, "end": 0.2}]
    with pytest.raises(ValueError, match="inside their word"):
        _validate(record)

def test_rejects_wrong_audio_hash_or_speaker_identity():
    record = _record()
    record["audio_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        _validate(record)
    record = _record()
    record["speaker_id"] = "another-speaker"
    with pytest.raises(ValueError, match="speaker_id"):
        _validate(record)

def test_rejects_invalid_pause_and_nonfinite_timestamps():
    record = _record()
    record["words"][0]["pause_after_ms"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        _validate(record)
    record = _record()
    record["words"][0]["start"] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        _validate(record)
