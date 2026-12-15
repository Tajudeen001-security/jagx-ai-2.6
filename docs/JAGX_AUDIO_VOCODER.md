# JagX native neural vocoder foundation

## Added

`jagx.audio_vocoder.JagXNeuralVocoder` maps log-mel features
`[batch, frames, mel_bins]` to mono waveform samples `[batch, samples]`.
Its default transposed-convolution upsampling factors are 4×4×4×4 = 256,
matching the current 256-sample feature hop. An optional `target_samples`
argument crops or pads the output to an exact requested length.

The generator uses convolutional upsampling and residual dilated-convolution
blocks. It is a compact HiFi-GAN-inspired architecture, not a reproduction
of a pretrained or externally supplied model.

## Status and limitations

- Architecture only; all weights are randomly initialized and untrained.
- No audio has been generated or listened to as a quality test.
- No discriminator, adversarial training loop, multi-resolution STFT loss,
  waveform dataset loader, or trained checkpoint is included.
- Output is not guaranteed to sound like speech; untrained output is noise-like.
- Naturalness, Nigerian English pronunciation, speaker consistency, pitch,
  prosody, latency, and real-time performance remain unmeasured.
- This does not complete JagX voice or make it production-ready.

## Training and evaluation required

Train the vocoder on consented, licensed waveform/log-mel pairs. Use waveform
and multi-resolution spectral losses, then add carefully balanced adversarial
and feature-matching losses if appropriate. Validate on speaker-disjoint data;
measure clipping, loudness, signal quality, real-time factor, and blind human
naturalness ratings. Do not clone identifiable voices without explicit
authorization.

## Feature-hop alignment

The default output rate is 256 samples per input frame. If the feature
extractor's `frame_hop_samples` changes, configure upsampling factors whose
product equals that hop. Exact output cropping/padding corrects sample count,
not acoustic alignment or quality.
