# JagX Native Audio Features

`jagx.audio_features` provides a deterministic first signal-processing stage:
mono 16-bit PCM WAV input, bounded duration checks, Hann-windowed FFT, triangular
mel filterbank projection, log-power features, and ordered frame chunking. It
uses NumPy and Python's standard WAV reader; it adds no third-party speech or
voice provider and does not download model weights.

The output is a `float32 [time, mel_bins]` matrix. The initial 24 kHz, 100-bin,
256-sample-hop values follow the provisional audio config. They are experimental
defaults, not a claim that this is the final acoustic representation.

This is not speech recognition, forced alignment, a neural codec, a vocoder,
speech synthesis, or voice conversation. It does not make JagX speak. The next
research stage must compare feature stability and information retention, then
define text/audio alignment targets and a trainable native acoustic model.
