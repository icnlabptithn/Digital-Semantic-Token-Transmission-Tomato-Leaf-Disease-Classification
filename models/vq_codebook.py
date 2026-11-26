"""Vector Quantization codebook for digital semantic token transmission (Eq. 2).

Equation (Eq. 2):
    q_i = argmin_{j in {0,...,M-1}} ||u_i - e_j||^2

The forward pass returns hard-quantized embeddings q_hat with a straight-through
gradient estimator so backprop flows through the encoder (backbone + projector).

Two loss terms follow VQ-VAE (van den Oord et al. 2017):
    commitment_loss = ||u - sg(e_q)||^2   (encoder commits to chosen code)
    codebook_loss   = ||sg(u) - e_q||^2   (codebook moves towards encoder)

where sg() is stop-gradient (detach).  Total VQ loss = codebook_loss + beta * commitment_loss.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn


class VQCodebook(nn.Module):
    """Codebook with straight-through gradient estimator.

    Args:
        num_codes: M — number of codewords.
        dim: Dimension of each codeword (= channel_dim in config).
        commitment_loss_weight: beta — weight for the commitment term.
    """

    def __init__(
        self,
        num_codes: int = 256,
        dim: int = 32,
        commitment_loss_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_codes = int(num_codes)
        self.dim = int(dim)
        self.beta = float(commitment_loss_weight)

        # Codebook entries E: [M, d]
        self.embedding = nn.Embedding(self.num_codes, self.dim)
        nn.init.uniform_(self.embedding.weight, -1.0 / self.num_codes, 1.0 / self.num_codes)

    def forward(self, u: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Quantize continuous token embeddings.

        Args:
            u: Float tensor [B, K, d] — projected token embeddings (channel_dim).

        Returns dict with keys:
            q_indices:       Long tensor [B, K] — nearest codebook index per token.
            q_hat:           Float tensor [B, K, d] — dequantized embeddings
                             (straight-through: same values as u in forward,
                             gradients flow through as if no quantization).
            commitment_loss: Scalar — beta * ||u - sg(e_q)||^2, averaged over B*K*d.
            codebook_loss:   Scalar — ||sg(u) - e_q||^2, averaged over B*K*d.
            vq_loss:         Scalar — codebook_loss + commitment_loss (use this for backprop).
        """
        B, K, d = u.shape
        assert d == self.dim, f"Expected dim={self.dim}, got {d}"

        # ── 1. Find nearest code (Eq. 2) ──────────────────────────────────────
        # Flatten to [B*K, d] for batched distance computation
        u_flat = u.reshape(B * K, d)                     # [N, d]  N = B*K
        e = self.embedding.weight                         # [M, d]

        # ||u - e||^2 = ||u||^2 + ||e||^2 - 2 u^T e  (no sqrt needed for argmin)
        dist = (
            u_flat.pow(2).sum(dim=1, keepdim=True)        # [N, 1]
            + e.pow(2).sum(dim=1).unsqueeze(0)             # [1, M]
            - 2.0 * u_flat @ e.t()                         # [N, M]
        )  # [N, M]
        q_indices_flat = dist.argmin(dim=1)               # [N]
        q_indices = q_indices_flat.reshape(B, K)          # [B, K]

        # ── 2. Look up quantized embeddings ───────────────────────────────────
        e_q_flat = self.embedding(q_indices_flat)         # [N, d]
        e_q = e_q_flat.reshape(B, K, d)                   # [B, K, d]

        # ── 3. Straight-through estimator ─────────────────────────────────────
        # q_hat = u in the forward pass (same values), but backward treats e_q as u.
        q_hat = u + (e_q - u).detach()                   # [B, K, d]

        # ── 4. VQ losses ──────────────────────────────────────────────────────
        codebook_loss   = F.mse_loss(u.detach(), e_q)
        commitment_loss = F.mse_loss(u, e_q.detach())
        vq_loss = codebook_loss + self.beta * commitment_loss

        return {
            "q_indices":       q_indices,
            "q_hat":           q_hat,
            "commitment_loss": commitment_loss,
            "codebook_loss":   codebook_loss,
            "vq_loss":         vq_loss,
        }

    def lookup(self, indices: torch.Tensor) -> torch.Tensor:
        """Decode indices back to embeddings (no gradient needed, used at receiver).

        Args:
            indices: Long tensor [B, K].

        Returns:
            Float tensor [B, K, d].
        """
        return self.embedding(indices)

    def extra_repr(self) -> str:
        return f"num_codes={self.num_codes}, dim={self.dim}, beta={self.beta}"
