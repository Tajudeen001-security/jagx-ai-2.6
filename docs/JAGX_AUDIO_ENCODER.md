# JagX neural audio encoder foundation

## Added

`jagx.audio_encoder.JagXAudioEncoder` accepts log-mel features shaped
`[batch, time, mel_bins]`, applies a convolutional stem and two temporal
stride-2 stages, and returns latent frames shaped
`[batch, approximately time/4, latent_channels]`.

The output can be passed directly to the residual vector quantizer. The
architecture is intentionally small and inspectable as a first trainable
encoder component.

## Status and limitations

- Architecture code only; weights are randomly initialized and untrained.
- No decoder, waveform reconstruction loss, adversarial/perceptual objective,
  entropy model, bitrate control, streaming state, or trained checkpoint.
- It does not perform speech recognition or generate audio.
- The stride-4 temporal reduction is a design choice to be validated against
  reconstruction quality, speaker detail, prosody, and latency.
- Natural, human-sounding speech requires a jointly trained encoder/decoder
  system and careful listening evaluation; this milestone does not provide it.

## Training direction

Train encoder and quantizer with a decoder and multi-resolution waveform or
spectral reconstruction losses on consented, licensed speech. Track codebook
utilization, reconstruction error, clipping, speaker-disjoint validation,
latency, and blind listener ratings. Preserve the existing dataset provenance
and consent gates.
