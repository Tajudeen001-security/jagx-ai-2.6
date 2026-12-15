# JagX Supervised Duration and Prosody Targets

## What this adds

`jagx.audio_targets.build_prosody_targets` joins validated word-level audio alignment with a validated phrase-level prosody plan. It emits a measured duration in milliseconds for each word and carries reviewed phrase targets for relative pitch, speaking rate, pause duration, boundary and delivery label. It verifies the alignment against the expected audio hash, locale and pseudonymous speaker ID before building targets.

## Intended training use

These structured targets can later supervise a JagX-owned duration/prosody predictor. Word duration comes from reviewed timestamps; phrase-level expression comes from human-reviewed annotations. Keep source audio, transcript, alignment and prosody record linked by immutable identifiers so training and evaluation splits cannot silently drift.

## Limitations

This code does not predict duration from unseen text, infer F0/pitch curves, extract acoustic features, align speech, train a model or synthesize audio. Pitch values are relative phrase hints, not measured fundamental-frequency contours. The implementation status is explicitly `supervised_target_builder_only`; it is not an inference feature or a working voice. A future predictor needs a consented and licensed corpus, speaker-disjoint evaluation, duration and F0 metrics, listening tests and latency measurements.
