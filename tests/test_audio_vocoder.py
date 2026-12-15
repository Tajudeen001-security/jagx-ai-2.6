import pytest
import torch

from jagx.audio_vocoder import JagXNeuralVocoder


def test_vocoder_generates_expected_waveform_length():
    vocoder = JagXNeuralVocoder(mel_bins=20, initial_channels=32)
    mel = torch.randn(2, 5, 20)
    waveform = vocoder(mel)
    assert waveform.shape == (2, 5 * 256)
    assert torch.isfinite(waveform).all()
    assert waveform.abs().max() <= 1.0


def test_vocoder_can_restore_exact_sample_length():
    vocoder = JagXNeuralVocoder(mel_bins=12, initial_channels=32)
    waveform = vocoder(torch.randn(1, 3, 12), target_samples=701)
    assert waveform.shape == (1, 701)


def test_vocoder_backpropagates():
    vocoder = JagXNeuralVocoder(mel_bins=10, initial_channels=32)
    mel = torch.randn(1, 2, 10, requires_grad=True)
    vocoder(mel).abs().mean().backward()
    assert mel.grad is not None
    assert torch.isfinite(mel.grad).all()
    assert vocoder.pre.weight.grad is not None


def test_vocoder_rejects_invalid_inputs():
    vocoder = JagXNeuralVocoder(mel_bins=10, initial_channels=32)
    with pytest.raises(ValueError, match="match mel_bins"):
        vocoder(torch.randn(1, 4, 9))
    invalid = torch.zeros(1, 4, 10)
    invalid[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        vocoder(invalid)
    with pytest.raises(ValueError, match="positive integer"):
        vocoder(torch.randn(1, 4, 10), target_samples=0)


def test_vocoder_rejects_bad_upsampling_configuration():
    with pytest.raises(ValueError, match="upsample_factors"):
        JagXNeuralVocoder(upsample_factors=(4, 1))
