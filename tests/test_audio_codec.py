import pytest
import torch

from jagx.audio_codec import ResidualVectorQuantizer


def test_residual_vq_shapes_and_code_ranges():
    layer = ResidualVectorQuantizer(channels=8, num_codebooks=3, codebook_size=16)
    values = torch.randn(2, 5, 8)
    quantized, loss, indices = layer(values)
    assert quantized.shape == values.shape
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert indices.shape == (2, 5, 3)
    assert int(indices.min()) >= 0
    assert int(indices.max()) < 16


def test_straight_through_path_propagates_input_gradient():
    layer = ResidualVectorQuantizer(channels=4, num_codebooks=2, codebook_size=8)
    values = torch.randn(2, 3, 4, requires_grad=True)
    quantized, loss, _ = layer(values)
    (quantized.square().mean() + loss).backward()
    assert values.grad is not None
    assert torch.isfinite(values.grad).all()
    assert any(codebook.weight.grad is not None for codebook in layer.codebooks)


def test_vq_rejects_wrong_rank_and_channel_count():
    layer = ResidualVectorQuantizer(channels=4)
    with pytest.raises(ValueError, match="batch, frames, channels"):
        layer(torch.randn(4, 4))
    with pytest.raises(ValueError, match="match configured"):
        layer(torch.randn(2, 3, 5))


def test_vq_rejects_nonfinite_latents():
    layer = ResidualVectorQuantizer(channels=2)
    values = torch.zeros(1, 2, 2)
    values[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        layer(values)


def test_vq_constructor_validates_configuration():
    with pytest.raises(ValueError, match="positive integers"):
        ResidualVectorQuantizer(channels=0)
    with pytest.raises(ValueError, match="at least two"):
        ResidualVectorQuantizer(channels=4, codebook_size=1)
