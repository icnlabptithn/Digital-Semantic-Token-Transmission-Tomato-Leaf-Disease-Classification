"""Repetition coding baseline (Eq. 5).

Equation:
    B_ch = rho * B_src     coded bits = repetition factor * source bits (Eq. 5)

Encoder: repeat each source bit rho times.
Decoder: majority vote per source bit across rho received copies.
  - rho=1: no coding (identity).
  - rho=2: even repetition -> ties broken towards 0.
  - rho=3: true majority vote.
"""

from __future__ import annotations

import torch


def coded_bit_count(source_bits: int, rho: int) -> int:
    """Return B_ch = rho * B_src (Eq. 5)."""
    return rho * source_bits


def repetition_encode(bits: torch.Tensor, rho: int) -> torch.Tensor:
    """Repeat each bit rho times.

    Args:
        bits: Float tensor [B, N] with values in {0.0, 1.0}.
        rho:  Repetition factor (1 = no coding).

    Returns:
        Float tensor [B, N*rho].
        Layout: [b0 b0 ... b0 b1 b1 ... b1 ...]  (rho copies of each bit).
    """
    if rho == 1:
        return bits
    # [B, N] -> [B, N, 1] -> [B, N, rho] -> [B, N*rho]
    return bits.unsqueeze(-1).expand(-1, -1, rho).reshape(bits.shape[0], -1)


def repetition_decode(bits: torch.Tensor, rho: int) -> torch.Tensor:
    """Majority-vote decode rho-repeated bits.

    Args:
        bits: Float tensor [B, N*rho] with values in {0.0, 1.0}.
        rho:  Repetition factor used during encoding.

    Returns:
        Float tensor [B, N] with values in {0.0, 1.0}.
        Tie (sum == rho/2, only possible for even rho): decoded as 0.
    """
    if rho == 1:
        return bits
    B = bits.shape[0]
    N = bits.shape[1] // rho
    groups = bits.reshape(B, N, rho)         # [B, N, rho]
    vote = groups.sum(dim=-1)                # [B, N]  sum of ones
    # majority: 1 if sum > rho/2, else 0
    return (vote > rho / 2.0).float()
