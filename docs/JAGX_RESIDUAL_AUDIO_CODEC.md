# JagX trainable audio codec building block

## Added

`jagx.audio_codec.ResidualVectorQuantizer` implements residual vector
quantization over latent tensors shaped `[batch, frames, channels]`. It uses
multiple learned embedding codebooks in sequence. Each stage quantizes the
remaining residual and emits one integer code ID per frame.

The layer returns:
- straight-through quantized latent frames;
- a scalar codebook plus commitment loss;
- integer code indices shaped `[batch, frames, num_codebooks]`.

Codebook embeddings are trained with ordinary gradient descent. The loss is
intended to be combined with encoder/decoder reconstruction objectives.

## Not a complete neural audio codec

This milestone does not include a waveform encoder, decoder, neural vocoder,
entropy model, bitrate controller, streaming packet format, or trained weights.
It does not convert tokens back into sound and cannot yet speak. It is a
trainable building block whose numerical behaviour still needs runtime testing.

A production natural-voice codec will need an encoder/decoder trained on
consented, licensed speech; waveform and perceptual losses; codebook usage and
collapse monitoring; bitrate/latency measurements; speaker and prosody
conditioning; and blind listening evaluation.

## Training safeguards

Use only audio admitted by the existing dataset intake audit. Preserve
speaker-disjoint train/validation splits and source hashes. Do not enable voice
cloning. Keep this component separate from any real-time vehicle, aircraft, or
robot control path.
