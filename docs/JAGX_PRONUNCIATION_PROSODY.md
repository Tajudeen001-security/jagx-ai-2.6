# JagX Pronunciation and Prosody Annotation Contracts

## Purpose

This milestone adds `jagx.audio_pronunciation`, a validation layer for reviewed pronunciation lexicon entries and phrase-level prosody annotations. Nigerian English (`en-NG`) is the first evaluation locale. Locale labels are explicit; the validator does not assume one pronunciation is correct for every speaker or region.

## Pronunciation entries

Each entry binds a written word to an ordered list of phoneme symbols and syllable spans. Syllables identify primary, secondary or unstressed prominence. Entries require a source, a human-review flag and a confidence value. Syllable spans must cover the phoneme list exactly once, in order. The phoneme symbols are opaque labels from the dataset's documented inventory; this code does not generate IPA or certify phonetic accuracy.

## Prosody plans

Phrase-level annotations cover consecutive word-index ranges and may specify relative pitch in semitones, speaking-rate multiplier, pause after the phrase, boundary type and restrained delivery label. Pitch is relative to a speaker's neutral baseline, not an absolute frequency. Bounds prevent extreme values from becoming unreviewed synthesis controls. These are training/evaluation hints, not rendered sound.

## Safeguards and limitations

- Language/locale must match the caller's expected locale.
- Pronunciation entries must be explicitly human-reviewed and have provenance.
- Syllable-to-phoneme spans and phrase-to-word spans must be contiguous and complete.
- Pitch, rate, pause and confidence values are finite and bounded.
- No automatic grapheme-to-phoneme conversion, accent classification, pronunciation scoring, voice synthesis or speaker cloning is implemented.
- A human-reviewed en-NG lexicon must reflect consented and documented sources; don't label a guessed pronunciation as ground truth.

The next engineering step is to create an evaluation corpus and compare pronunciation/prosody annotations across reviewers and speakers before training any native duration or acoustic model.
