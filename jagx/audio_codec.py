"""Trainable residual vector-quantization layer for JagX audio experiments.

This is a neural codec building block, not a complete codec. It maps latent
frames to residual codebook indices; an encoder, decoder, waveform objective,
training corpus, and trained checkpoint are still required.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualVectorQuantizer(nn.Module):
    """Residual VQ over [batch, frames, channels] latent tensors.

    Codebooks are learned with ordinary gradient descent. This implementation
    deliberately omits EMA updates, entropy coding, and waveform decoding.
    """

    def __init__(
        self,
        *,
        channels: int,
        num_codebooks: int = 4,
        codebook_size: int = 512,
        commitment_weight: float = 0.25,
    ) -> None:
        super().__init__()
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
               for v in (channels, num_codebooks, codebook_size)):
            raise ValueError("channels, num_codebooks and codebook_size must be positive integers")
        if codebook_size < 2:
            raise ValueError("codebook_size must be at least two")
        if (isinstance(commitment_weight, bool)
                or not isinstance(commitment_weight, (int, float))
                or commitment_weight < 0 or not torch.isfinite(torch.tensor(float(commitment_weight)))):
            raise ValueError("commitment_weight must be finite and non-negative")
        self.channels = channels
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.commitment_weight = float(commitment_weight)
        self.codebooks = nn.ModuleList([
            nn.Embedding(codebook_size, channels) for _ in range(num_codebooks)
        ])
        for codebook in self.codebooks:
            nn.init.uniform_(codebook.weight, -1.0 / codebook_size, 1.0 / codebook_size)

    def forward(self, latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return straight-through quantized latents, VQ loss, and [B,T,Q] IDs."""
        if not isinstance(latents, torch.Tensor) or latents.ndim != 3:
            raise ValueError("latents must be a [batch, frames, channels] tensor")
        if latents.shape[0] == 0 or latents.shape[1] == 0 or latents.shape[2] != self.channels:
            raise ValueError("latent dimensions must be non-empty and match configured channels")
        if not torch.is_floating_point(latents) or not torch.isfinite(latents).all():
            raise ValueError("latents must be finite floating-point values")

        residual = latents
        quantized_sum = torch.zeros_like(latents)
        all_indices = []
        codebook_loss = latents.new_zeros(())
        commitment_loss = latents.new_zeros(())

        for codebook in self.codebooks:
            flat = residual.reshape(-1, self.channels)
            weights = codebook.weight
            distances = (
                flat.float().pow(2).sum(dim=1, keepdim=True)
                + weights.float().pow(2).sum(dim=1).unsqueeze(0)
                - 2.0 * flat.float() @ weights.float().t()
            )
            indices = distances.argmin(dim=1)
            selected = codebook(indices).view_as(residual)
            codebook_loss = codebook_loss + F.mse_loss(selected, residual.detach())
            commitment_loss = commitment_loss + F.mse_loss(residual, selected.detach())
            quantized_sum = quantized_sum + selected
            residual = residual - selected.detach()
            all_indices.append(indices.view(latents.shape[0], latents.shape[1]))

        quantized_st = latents + (quantized_sum - latents).detach()
        loss = codebook_loss / self.num_codebooks + (
            self.commitment_weight * commitment_loss / self.num_codebooks
        )
        indices_tensor = torch.stack(all_indices, dim=-1)
        return quantized_st, loss, indices_tensor
