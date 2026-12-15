# JagX neural audio decoder foundation

## Added

`jagx.audio_decoder.JagXAudioDecoder` maps quantized latent frames shaped
`[batch, latent_frames, latent_channels]` back to log-mel feature frames
shaped `[batch, time, mel_bins]`. It uses learned convolutional projections
and temporal interpolation. Pass `target_frames` to recover the exact input
feature length when the encoder's stride-4 reduction rounded the frame count.

The intended feature pipeline is:

1. WAV waveform to log-mel features.
2. Neural encoder to latent frames.
3. Residual vector quantizer to discrete code indices and quantized latents.
4. Neural decoder to reconstructed log-mel features.

## Status and limitations

- Decoder architecture only; weights are randomly initialized and untrained.
- Reconstructs log-mel features, not waveform audio.
- No neural vocoder, waveform decoder, entropy coding, streaming state, or
  trained codec checkpoint exists yet.
- Feature reconstruction quality, pitch/prosody preservation, speaker detail,
  latency, and naturalness have not been measured.
- This milestone does not make JagX capable of speaking yet.

## Next training work

Train encoder, quantizer, and decoder jointly on consented, licensed audio.
Evaluate log-mel and multi-resolution spectral losses, codebook utilization,
speaker-disjoint validation, and listening tests. A separate waveform
synthesizer/vocoder will still be needed to turn reconstructed features into
audible speech.
