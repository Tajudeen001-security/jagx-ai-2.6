# JagX Audio — Natural Human-Quality Voice Specification

## Status

This document defines the target for JagX-owned speech capabilities. The current
repository does **not** contain a working speech synthesizer, speech recognizer,
neural audio codec, or real-time voice conversation runtime. The accompanying
configuration and validation code are contracts only; they do not generate or
play audio.

## Product requirement

JagX voice must sound like natural, conversational human speech—not a robotic
announcement or flat text-to-speech voice. Naturalness is a release requirement,
not a cosmetic enhancement.

## Required capabilities

- **Prosody:** context-aware intonation, lexical stress, rhythm, phrasing,
  natural pauses, and smooth transitions between phrases.
- **Expression:** controlled warmth and emotion appropriate to the content,
  without exaggerated acting or artificial enthusiasm.
- **Conversation:** incremental streaming, low perceived latency, turn-taking,
  interruption/barge-in, cancellation of speech when interrupted, and recovery
  without repeating the entire response.
- **Pronunciation:** explicit evaluation of supported languages and accents.
  Nigerian English should be an early evaluation target; Yoruba, Igbo, and
  Hausa should be added only as suitable, consented and licensed data becomes
  available.
- **Voice consistency:** stable voice characteristics within a session and
  user controls for speaking rate and permitted voice styles.
- **Accessibility:** captions/transcripts, adjustable speed, mute, and clear
  microphone permission indicators.
- **Privacy:** microphone access is explicit, visible and revocable. Prefer
  local processing where hardware allows and disclose any data transfer.

## Native architecture direction

The planned JagX Audio subsystem is separated into independently testable parts:

1. Text normalization and language-aware pronunciation representation.
2. JagX-owned text/acoustic alignment and duration/prosody prediction.
3. JagX-owned neural audio codec or equivalent learned acoustic representation.
4. A native acoustic-token generator conditioned on text and bounded style controls.
5. A streaming vocoder/decoder with chunk-boundary continuity and cancellation.
6. A conversation audio session manager for microphone state, VAD, turn-taking,
   interruption and transcript synchronization.

The initial configuration in `configs/jagx-audio-native.json` is a provisional
engineering baseline, not a final architecture decision. The codec, tokenizer,
model sizes, training objective and chunking strategy must be selected using
measured quality, memory and latency experiments before large-scale training.

## Data governance and identity safeguards

- Every training source must carry provenance, license terms, language metadata
  and documented speaker consent where a person's voice is present.
- Do not train on scraped voice recordings with unclear rights or consent.
- Voice cloning is disabled in the initial configuration. Any future feature
  involving a recognizable person's voice requires explicit authorization,
  identity-protection controls, abuse evaluation and a separate approval gate.
- Keep speaker identity data separate from ordinary speech content where feasible.

## Evaluation gates

A model cannot be described as natural or production-ready based on a sample
demo alone. Evaluation must include:

- Blind human listening tests for naturalness, intelligibility, prosody,
  pronunciation and emotional appropriateness.
- Separate scores for each supported language/accent and difficult names.
- First-audio latency, real-time factor, streaming stability, interruption
  response time and long-session memory use.
- Objective audio checks for clipping, silence, distortion and chunk-boundary
  artifacts, alongside human assessment.
- Robustness tests for noisy microphones, low bandwidth, accents and code-switching.

The initial latency values in the config are targets for experiments, not
measured performance or service-level guarantees.

## Release rule

Until native JagX speech models and the complete streaming runtime pass the
evaluation gates, the product must not advertise working natural voice
conversation. No external AI voice provider fallback is permitted.
