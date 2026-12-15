"""Native neural decoder from quantized latent frames to log-mel features.

The module reconstructs acoustic features only. A waveform vocoder, training
objectives, and trained weights are still required for audible speech output.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _DecoderStage(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = 8 if channels % 8 == 0 else 1
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=5, padding=2),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)


class JagXAudioDecoder(nn.Module):
    """Decode [batch, latent_frames, channels] into [batch, time, mel_bins].

    Two interpolation stages expand the latent sequence by four. Supplying
    target_frames restores the exact original feature-frame count, including
    encoder inputs whose lengths were not divisible by four.
    """

    def __init__(
        self, *, latent_channels: int = 128, hidden_channels: int = 128,
        mel_bins: int = 100,
    ) -> None:
        super().__init__()
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
               for v in (latent_channels, hidden_channels, mel_bins)):
            raise ValueError("decoder dimensions must be positive integers")
        self.latent_channels = latent_channels
        self.mel_bins = mel_bins
        self.input_projection = nn.Conv1d(latent_channels, hidden_channels, kernel_size=3, padding=1)
        self.stages = nn.Sequential(
            _DecoderStage(hidden_channels),
            _DecoderStage(hidden_channels),
        )
        self.output_projection = nn.Conv1d(hidden_channels, mel_bins, kernel_size=7, padding=3)

    def forward(
        self, latents: torch.Tensor, *, target_frames: int | None = None
    ) -> torch.Tensor:
        if not isinstance(latents, torch.Tensor) or latents.ndim != 3:
            raise ValueError("latents must be a [batch, frames, channels] tensor")
        if (latents.shape[0] == 0 or latents.shape[1] == 0
                or latents.shape[2] != self.latent_channels):
            raise ValueError("latent dimensions must be non-empty and match latent_channels")
        if not torch.is_floating_point(latents) or not torch.isfinite(latents).all():
            raise ValueError("latents must be finite floating-point values")
        if target_frames is not None and (
            isinstance(target_frames, bool) or not isinstance(target_frames, int)
            or target_frames <= 0
        ):
            raise ValueError("target_frames must be a positive integer")
        length = target_frames if target_frames is not None else latents.shape[1] * 4
        values = self.input_projection(latents.transpose(1, 2))
        values = F.interpolate(values, scale_factor=2, mode="linear", align_corners=False)
        values = self.stages[0](values)
        values = F.interpolate(values, size=length, mode="linear", align_corners=False)
        values = self.stages[1](values)
        return self.output_projection(values).transpose(1, 2)
