"""Deterministic duration/prosody target construction for native JagX audio research.

This is a bounded annotation-to-target transformation, not a trained predictor
or speech synthesizer. It only converts reviewed labels into numeric targets.
"""
from __future__ import annotations

import math
from typing import Any

from jagx.audio_alignment import validate_alignment_record
from jagx.audio_pronunciation import validate_prosody_plan

PITCH_RANGE = 6.0
RATE_MIN, RATE_MAX = 0.65, 1.5
PAUSE_MAX_MS = 5000.0


def build_prosody_targets(
    alignment: dict[str, Any],
    prosody: dict[str, Any],
    *,
    audio_duration_seconds: float,
    expected_audio_sha256: str,
    expected_language: str,
    expected_speaker_id: str,
) -> dict[str, Any]:
    """Build one duration target per word plus phrase-level expressive targets.

    Word durations are measured from reviewed alignment. Phrase-level pitch,
    rate and pauses come from a reviewed prosody plan. The function never
    invents a pitch contour or estimates prosody from audio.
    """
    checked_alignment = validate_alignment_record(
        alignment,
        audio_duration_seconds=audio_duration_seconds,
        expected_audio_sha256=expected_audio_sha256,
        expected_language=expected_language,
        expected_speaker_id=expected_speaker_id,
    )
    words = checked_alignment["words"]
    checked_prosody = validate_prosody_plan(
        prosody,
        expected_language=expected_language,
        expected_word_count=len(words),
    )
    word_targets = []
    for index, word in enumerate(words):
        duration_ms = (word["end"] - word["start"]) * 1000.0
        if not math.isfinite(duration_ms) or duration_ms <= 0:
            raise ValueError("word duration target must be finite and positive")
        word_targets.append({
            "word_index": index,
            "text": word["text"],
            "duration_ms": duration_ms,
        })

    return {
        "schema_version": 1,
        "implementation_status": "supervised_target_builder_only",
        "language": expected_language,
        "audio_sha256": expected_audio_sha256,
        "speaker_id": expected_speaker_id,
        "word_targets": word_targets,
        "phrase_targets": checked_prosody["phrases"],
        "target_notes": {
            "duration": "measured from reviewed word alignment",
            "pitch": "relative semitone hint; not an audio F0 contour",
            "rate": "reviewed phrase-level speaking-rate multiplier",
            "pause": "reviewed phrase-end pause target",
        },
    }
