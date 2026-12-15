"""Native neural waveform synthesizer foundation for JagX speech.

This compact HiFi-GAN-inspired generator maps log-mel frames to mono PCM
samples. It is architecture-only and untrained; audible, natural speech
requires consented training data, adversarial/reconstruction objectives,
quality evaluation, and trained weights.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _VocoderResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        padding = dilation
        self.layers = nn.Sequential(
            nn.LeakyReLU(0.1),
            nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation, padding=padding),
            nn.LeakyReLU(0.1),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.layers(values)


class JagXNeuralVocoder(nn.Module):
    """Generate [batch, samples] mono waveforms from [batch, frames, mel_bins].

    The default upsampling factors multiply to 256 samples per mel frame,
    matching AudioConfig.frame_hop_samples=256. Configure factors explicitly
    when using a different feature hop.
    """

    def __init__(
        self, *, mel_bins: int = 100, initial_channels: int = 128,
        upsample_factors: tuple[int, ...] = (4, 4, 4, 4),
    ) -> None:
        super().__init__()
        if (isinstance(mel_bins, bool) or not isinstance(mel_bins, int) or mel_bins <= 0
                or isinstance(initial_channels, bool) or not isinstance(initial_channels, int)
                or initial_channels < 8):
            raise ValueError("mel_bins must be positive and initial_channels at least eight")
        if (not isinstance(upsample_factors, tuple) or not upsample_factors
                or any(isinstance(v, bool) or not isinstance(v, int) or v < 2
                       for v in upsample_factors)):
            raise ValueError("upsample_factors must be a non-empty tuple of integers >= 2")
        channels = [max(8, initial_channels // (2 ** (i + 1)))
                    for i in range(len(upsample_factors))]
        self.mel_bins = mel_bins
        self.upsample_factors = upsample_factors
        self.samples_per_frame = 1
        for factor in upsample_factors:
            self.samples_per_frame *= factor

        self.pre = nn.Conv1d(mel_bins, initial_channels, kernel_size=7, padding=3)
        stages = []
        current = initial_channels
        for factor, output_channels in zip(upsample_factors, channels):
            stages.append(nn.Sequential(
                nn.LeakyReLU(0.1),
                nn.ConvTranspose1d(
                    current, output_channels, kernel_size=factor * 2,
                    stride=factor, padding=factor // 2,
                ),
                _VocoderResidualBlock(output_channels, dilation=1),
                _VocoderResidualBlock(output_channels, dilation=3),
            ))
            current = output_channels
        self.upsampling = nn.Sequential(*stages)
        self.post = nn.Sequential(
            nn.LeakyReLU(0.1),
            nn.Conv1d(current, 1, kernel_size=7, padding=3),
            nn.Tanh(),
        )

    def forward(
        self, mel: torch.Tensor, *, target_samples: int | None = None
    ) -> torch.Tensor:
        if not isinstance(mel, torch.Tensor) or mel.ndim != 3:
            raise ValueError("mel must be a [batch, frames, mel_bins] tensor")
        if mel.shape[0] == 0 or mel.shape[1] == 0 or mel.shape[2] != self.mel_bins:
            raise ValueError("mel dimensions must be non-empty and match mel_bins")
        if not torch.is_floating_point(mel) or not torch.isfinite(mel).all():
            raise ValueError("mel must contain finite floating-point values")
        if target_samples is not None and (
            isinstance(target_samples, bool) or not isinstance(target_samples, int)
            or target_samples <= 0
        ):
            raise ValueError("target_samples must be a positive integer")

        values = self.pre(mel.transpose(1, 2))
        values = self.upsampling(values)
        waveform = self.post(values).squeeze(1)
        expected = target_samples if target_samples is not None else (
            mel.shape[1] * self.samples_per_frame
        )
        if waveform.shape[-1] > expected:
            waveform = waveform[..., :expected]
        elif waveform.shape[-1] < expected:
            waveform = torch.nn.functional.pad(waveform, (0, expected - waveform.shape[-1]))
        return waveform
