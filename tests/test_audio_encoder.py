import pytest
import torch

from jagx.audio_encoder import JagXAudioEncoder
from jagx.audio_codec import ResidualVectorQuantizer


def test_encoder_outputs_latents_and_connects_to_residual_vq():
    encoder = JagXAudioEncoder(mel_bins=20, hidden_channels=32, latent_channels=16)
    quantizer = ResidualVectorQuantizer(channels=16, num_codebooks=2, codebook_size=32)
    features = torch.randn(2, 40, 20)
    latents = encoder(features)
    quantized, loss, indices = quantizer(latents)
    assert latents.shape == (2, 10, 16)
    assert quantized.shape == latents.shape
    assert indices.shape == (2, 10, 2)
    assert torch.isfinite(loss)


def test_encoder_backpropagates_to_input_and_parameters():
    encoder = JagXAudioEncoder(mel_bins=12, hidden_channels=16, latent_channels=8)
    features = torch.randn(1, 24, 12, requires_grad=True)
    encoder(features).square().mean().backward()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()
    assert encoder.stem.weight.grad is not None


def test_encoder_rejects_wrong_dimensions_and_nonfinite_values():
    encoder = JagXAudioEncoder(mel_bins=10, hidden_channels=16, latent_channels=8)
    with pytest.raises(ValueError, match="match mel_bins"):
        encoder(torch.randn(1, 20, 9))
    invalid = torch.zeros(1, 20, 10)
    invalid[0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        encoder(invalid)


def test_encoder_constructor_rejects_invalid_dimensions():
    with pytest.raises(ValueError, match="positive integers"):
        JagXAudioEncoder(mel_bins=0)
