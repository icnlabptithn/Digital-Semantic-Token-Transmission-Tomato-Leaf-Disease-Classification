"""Bit-level utilities: index <-> bitstream conversion (Eq. 3, 4).

Equations:
    b = ceil(log2 M)           bits per token (Eq. 3)
    B_src = K * b              total source bits (Eq. 4)

Key invariant: bits_to_index(index_to_bits(indices, b), b) == indices  for all indices < 2^b.
Padding: if M is not a power of 2 some bit patterns map to indices >= M (invalid).
         The modem/channel may produce such patterns; the caller must handle them.
"""

from __future__ import annotations

import math

import torch


def bits_per_code(num_codes: int) -> int:
    """Return b = ceil(log2 M)."""
    if num_codes < 2:
        raise ValueError(f"num_codes must be >= 2, got {num_codes}")
    return math.ceil(math.log2(num_codes))


def source_bit_count(top_k: int, num_codes: int) -> int:
    """Return B_src = K * ceil(log2 M) (Eq. 4)."""
    return top_k * bits_per_code(num_codes)


def index_to_bits(indices: torch.Tensor, b: int) -> torch.Tensor:
    """Convert integer code indices to a flat bitstream (MSB first).

    Args:
        indices: Long tensor of shape [B, K] — values in [0, 2^b).
        b: Number of bits per index = ceil(log2 M).

    Returns:
        Float tensor of shape [B, K*b] with values in {0.0, 1.0}, MSB first.
    """
    if indices.dtype not in (torch.int32, torch.int64):
        indices = indices.long()
    B, K = indices.shape
    # shifts: [b-1, b-2, ..., 0]  shape [b]
    shifts = torch.arange(b - 1, -1, -1, dtype=torch.long, device=indices.device)
    # [B, K, 1] >> [1, 1, b]  -> [B, K, b]
    bits = (indices.unsqueeze(-1) >> shifts.view(1, 1, b)) & 1
    return bits.float().reshape(B, K * b)


def bits_to_index(bits: torch.Tensor, b: int) -> torch.Tensor:
    """Convert flat bitstream back to code indices (MSB first).

    Args:
        bits: Float tensor of shape [B, K*b] with values in {0.0, 1.0}.
              Hard decisions (0/1) are assumed — soft values are rounded.
        b: Number of bits per index.

    Returns:
        Long tensor of shape [B, K].
    """
    B = bits.shape[0]
    K = bits.shape[1] // b
    bits_int = bits.round().long().reshape(B, K, b)  # [B, K, b]
    # powers: [2^(b-1), 2^(b-2), ..., 2^0]  shape [b]
    powers = (2 ** torch.arange(b - 1, -1, -1, dtype=torch.long, device=bits.device))
    indices = (bits_int * powers.view(1, 1, b)).sum(dim=-1)  # [B, K]
    return indices
