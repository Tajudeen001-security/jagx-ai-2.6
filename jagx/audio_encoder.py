"""Native neural encoder from log-mel frames to codec latent frames.

This is an untrained architecture component. It is not a complete audio codec
and must not be used to claim speech synthesis or natural voice capability.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _EncoderStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        groups = 8 if out_channels % 8 == 0 else 1
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=5, stride=stride, padding=2),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)


class JagXAudioEncoder(nn.Module):
    """Encode [batch, time, mel_bins] features into [batch, latent_frames, channels].

    Two stride-2 stages reduce time resolution by approximately four. The
    output is suitable as input to ResidualVectorQuantizer after training.
    """

    def __init__(
        self, *, mel_bins: int = 100, hidden_channels: int = 128,
        latent_channels: int = 128,
    ) -> None:
        super().__init__()
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
               for v in (mel_bins, hidden_channels, latent_channels)):
            raise ValueError("encoder dimensions must be positive integers")
        self.mel_bins = mel_bins
        self.latent_channels = latent_channels
        self.stem = nn.Conv1d(mel_bins, hidden_channels, kernel_size=7, padding=3)
        self.stages = nn.Sequential(
            _EncoderStage(hidden_channels, hidden_channels, stride=2),
            _EncoderStage(hidden_channels, hidden_channels, stride=2),
        )
        self.projection = nn.Conv1d(hidden_channels, latent_channels, kernel_size=3, padding=1)
        self.output_norm = nn.LayerNorm(latent_channels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if not isinstance(features, torch.Tensor) or features.ndim != 3:
            raise ValueError("features must be a [batch, time, mel_bins] tensor")
        if (features.shape[0] == 0 or features.shape[1] == 0
                or features.shape[2] != self.mel_bins):
            raise ValueError("feature dimensions must be non-empty and match mel_bins")
        if not torch.is_floating_point(features) or not torch.isfinite(features).all():
            raise ValueError("features must be finite floating-point values")
        values = features.transpose(1, 2)
        values = self.stem(values)
        values = self.stages(values)
        values = self.projection(values).transpose(1, 2)
        return self.output_norm(values)
