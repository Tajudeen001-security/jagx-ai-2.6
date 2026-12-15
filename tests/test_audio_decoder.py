import pytest
import torch

from jagx.audio_encoder import JagXAudioEncoder
from jagx.audio_codec import ResidualVectorQuantizer
from jagx.audio_decoder import JagXAudioDecoder


def test_encoder_quantizer_decoder_reconstructs_feature_shape():
    encoder = JagXAudioEncoder(mel_bins=20, hidden_channels=32, latent_channels=16)
    quantizer = ResidualVectorQuantizer(channels=16, num_codebooks=2, codebook_size=32)
    decoder = JagXAudioDecoder(latent_channels=16, hidden_channels=32, mel_bins=20)
    features = torch.randn(2, 41, 20)
    latents = encoder(features)
    quantized, vq_loss, indices = quantizer(latents)
    reconstructed = decoder(quantized, target_frames=features.shape[1])
    assert reconstructed.shape == features.shape
    assert indices.shape == (2, 11, 2)
    assert torch.isfinite(vq_loss)
    assert torch.isfinite(reconstructed).all()


def test_decoder_default_length_is_four_times_latent_frames():
    decoder = JagXAudioDecoder(latent_channels=8, hidden_channels=16, mel_bins=12)
    output = decoder(torch.randn(2, 7, 8))
    assert output.shape == (2, 28, 12)


def test_decoder_backpropagates():
    decoder = JagXAudioDecoder(latent_channels=8, hidden_channels=16, mel_bins=12)
    latents = torch.randn(1, 5, 8, requires_grad=True)
    decoder(latents, target_frames=19).square().mean().backward()
    assert latents.grad is not None
    assert torch.isfinite(latents.grad).all()
    assert decoder.output_projection.weight.grad is not None


def test_decoder_rejects_invalid_inputs():
    decoder = JagXAudioDecoder(latent_channels=8, hidden_channels=16, mel_bins=12)
    with pytest.raises(ValueError, match="match latent_channels"):
        decoder(torch.randn(1, 4, 7))
    invalid = torch.zeros(1, 4, 8)
    invalid[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        decoder(invalid)
    with pytest.raises(ValueError, match="positive integer"):
        decoder(torch.randn(1, 4, 8), target_frames=0)


def test_decoder_constructor_rejects_invalid_dimensions():
    with pytest.raises(ValueError, match="positive integers"):
        JagXAudioDecoder(latent_channels=0)
