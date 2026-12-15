# JagX acoustic token baseline

## What this milestone adds

`jagx.audio_tokens` defines a deterministic scalar quantizer that converts
existing log-mel feature matrices into integer IDs and reconstructs approximate
log-mel values. Each feature bin has a fixed calibration interval and each
frame contains one scalar ID per feature bin.

The versioned manifest records sample rate, frame hop, feature width, vocabulary
size, calibration ranges, and a SHA-256 checksum. Each token record binds the
IDs to the source audio SHA-256, language, speaker pseudonym, and codec manifest
checksum.

## Important limitations

- This is **not** a learned neural audio codec and does not discover compact
  speech units, phonemes, speaker identity, or prosody.
- IDs represent quantized log-mel bins, not waveform samples.
- Decoding returns approximate log-mel features only. No waveform decoder,
  vocoder, speech generation, ASR, or voice conversation is implemented.
- Calibration ranges must be fixed and versioned for a dataset/model run.
  Values outside those ranges are clipped; choose ranges from reviewed,
  consented training data and measure clipping before training.
- The scalar representation is intentionally a baseline for pipeline testing,
  not a candidate for natural-sounding production voice.

## Data integrity

Use a manifest checksum to prevent silent codec-configuration drift. Keep the
source audio hash, language, and pseudonymous speaker ID with every token
record. Dataset consent and license checks remain prerequisites in the
existing audio intake layer. Do not put direct personal identifiers in speaker
IDs.

## Next

A real natural-voice system still needs a trained neural audio tokenizer/codec,
a learned acoustic or semantic representation, a neural decoder/vocoder,
speaker-conditioned prosody modelling, streaming generation, and blind
listening evaluation. None of those are claimed complete by this baseline.
