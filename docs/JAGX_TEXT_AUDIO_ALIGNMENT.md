# JagX Text/Audio Alignment Foundation

## What this milestone provides

The new `jagx.audio_alignment` module validates timestamp annotations pairing a verified transcript with a specific audio asset. It applies conservative Unicode normalization, tokenizes lexical words, checks word timing order and duration bounds, optionally checks nested phoneme timing, and retains explicit pause annotations. Every alignment is tied to the source WAV SHA-256, language and pseudonymous speaker ID.

## Example record

A record contains schema_version 1, audio_sha256, language, speaker_id, transcript, and a words array. Each word has text, start and end seconds; optional phonemes contain text/start/end, and pause_after_ms records a pause target. For example, a transcript of “Good evening.” has two timed word entries, and each may carry its own phoneme entries.

## Validation guarantees

- The record SHA-256, language and speaker ID must match the source manifest.
- The number and order of word annotations must match lexical transcript words.
- Word intervals must be finite, positive, ordered, non-overlapping and within the known audio duration.
- Optional phoneme intervals must be finite, ordered and contained in their parent word interval. Their labels are retained as annotations, not inferred.
- Optional pause durations are bounded and finite.
- Unicode NFKC normalization and whitespace collapse are applied; punctuation is excluded from the timed-word sequence.

## Explicit limitations

This is annotation validation only. It does not listen to audio, infer word or phoneme boundaries, perform forced alignment, generate phonemes, score Nigerian English pronunciation, predict intonation, or synthesize speech. A human or separately validated annotation process must supply timings. Phoneme labels are not proof of correct pronunciation. The next stages are alignment quality evaluation, language-aware pronunciation representation, and trainable native duration/prosody modelling.

JagX natural voice remains a release requirement. No external speech or voice provider is introduced by this foundation.
