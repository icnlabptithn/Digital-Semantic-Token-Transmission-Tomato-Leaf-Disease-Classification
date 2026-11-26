"""Hard modem: BPSK / QPSK / 16-QAM Gray-coded (Eq. 6).

Equation:
    N_sym = ceil(B_ch / m)     channel symbols needed (Eq. 6)

All constellations are unit-average-energy normalized.
Training uses a soft surrogate (not in this file); evaluation/sanity use hard decisions here.

Gray coding for 16-QAM:
    Each symbol encodes 4 bits as (I, Q) each carrying 2 bits via Gray-coded QPSK on each axis.
    Constellation points: real/imag in {-3, -1, +1, +3} / sqrt(10) for unit energy.
"""

from __future__ import annotations

import math

import torch

SUPPORTED_SCHEMES = ("bpsk", "qpsk", "16qam")

# ── 16-QAM Gray-coded look-up tables ─────────────────────────────────────────
# 2-bit Gray code for one axis: 00->-3, 01->-1, 11->+1, 10->+3
# (standard Gray-coded QAM axis mapping)
_GRAY2LEVEL = {
    (0, 0): -3,
    (0, 1): -1,
    (1, 1): +1,
    (1, 0): +3,
}
_LEVEL2GRAY = {v: k for k, v in _GRAY2LEVEL.items()}
_QAM16_NORM = math.sqrt(10.0)   # normalise to unit average energy E[|s|^2]=1

# Pre-built tensors (populated lazily on first call, reused thereafter)
_QAM16_CONSTELLATION: torch.Tensor | None = None   # [16, 2]  (real, imag)
_QAM16_BITS: torch.Tensor | None = None            # [16, 4]  bit patterns


def _build_qam16_tables() -> tuple[torch.Tensor, torch.Tensor]:
    """Build 16-QAM Gray-coded constellation and bit tables (once)."""
    constellation = []
    bits_table = []
    # Enumerate all 16 symbols in natural index order (MSB = 1st I bit)
    for idx in range(16):
        b0, b1, b2, b3 = (idx >> 3) & 1, (idx >> 2) & 1, (idx >> 1) & 1, idx & 1
        re = _GRAY2LEVEL[(b0, b1)] / _QAM16_NORM
        im = _GRAY2LEVEL[(b2, b3)] / _QAM16_NORM
        constellation.append([re, im])
        bits_table.append([b0, b1, b2, b3])
    c = torch.tensor(constellation, dtype=torch.float32)   # [16, 2]
    b = torch.tensor(bits_table,    dtype=torch.float32)   # [16, 4]
    return c, b


def _qam16_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    global _QAM16_CONSTELLATION, _QAM16_BITS
    if _QAM16_CONSTELLATION is None:
        _QAM16_CONSTELLATION, _QAM16_BITS = _build_qam16_tables()
    return _QAM16_CONSTELLATION.to(device), _QAM16_BITS.to(device)


# ── public API ────────────────────────────────────────────────────────────────

def bits_per_symbol(scheme: str) -> int:
    """Return m: bits per complex symbol."""
    s = scheme.lower()
    if s == "bpsk":   return 1
    if s == "qpsk":   return 2
    if s == "16qam":  return 4
    raise ValueError(f"Unknown scheme '{scheme}'. Supported: {SUPPORTED_SCHEMES}")


def num_symbols(num_bits: int, scheme: str) -> int:
    """Return N_sym = ceil(B_ch / m)."""
    return math.ceil(num_bits / bits_per_symbol(scheme))


def modulate(bits: torch.Tensor, scheme: str) -> torch.Tensor:
    """Map bits to complex baseband symbols (hard, unit-energy, Gray-coded for 16-QAM).

    Args:
        bits: Float tensor [B, N_bits] with values in {0.0, 1.0}.
              N_bits must be divisible by m = bits_per_symbol(scheme).
        scheme: 'bpsk' | 'qpsk' | '16qam'.

    Returns:
        Complex tensor [B, N_sym] dtype=torch.complex64.
    """
    s = scheme.lower()
    B, N_bits = bits.shape
    m = bits_per_symbol(s)
    if N_bits % m != 0:
        raise ValueError(f"N_bits={N_bits} not divisible by m={m} for {scheme}")
    N_sym = N_bits // m
    b = bits.round().long()   # ensure hard {0,1}

    if s == "bpsk":
        # 0 -> +1,  1 -> -1   (unit energy)
        re = 1.0 - 2.0 * b.float().squeeze(-1)   # [B, N_sym]
        return torch.complex(re, torch.zeros_like(re))

    if s == "qpsk":
        # Pair bits: (b0, b1) -> (re, im),  Gray: 00->++, 01->-+, 11->--, 10>+-
        # Axis: 0 -> +1/sqrt(2),  1 -> -1/sqrt(2)
        b_r = b[:, 0::2].float()   # [B, N_sym]  I bits
        b_i = b[:, 1::2].float()   # [B, N_sym]  Q bits
        scale = 1.0 / math.sqrt(2.0)
        re = (1.0 - 2.0 * b_r) * scale
        im = (1.0 - 2.0 * b_i) * scale
        return torch.complex(re, im)

    # 16-QAM
    con, _ = _qam16_tables(bits.device)
    # Group 4 bits per symbol -> symbol index via natural binary (table already Gray-coded)
    b4 = b.reshape(B, N_sym, 4)                     # [B, N_sym, 4]
    powers = torch.tensor([8, 4, 2, 1], device=bits.device)
    idx = (b4 * powers).sum(dim=-1)                  # [B, N_sym]
    sym_ri = con[idx]                                 # [B, N_sym, 2]
    return torch.complex(sym_ri[..., 0], sym_ri[..., 1])


def demodulate(symbols: torch.Tensor, scheme: str) -> torch.Tensor:
    """Hard-decision demodulation back to bits.

    Args:
        symbols: Complex tensor [B, N_sym].
        scheme: 'bpsk' | 'qpsk' | '16qam'.

    Returns:
        Float tensor [B, N_bits] with values in {0.0, 1.0}.
    """
    s = scheme.lower()
    B, N_sym = symbols.shape
    re = symbols.real   # [B, N_sym]
    im = symbols.imag   # [B, N_sym]

    if s == "bpsk":
        # +1 -> 0,  -1 -> 1   (sign decision)
        bits = (re < 0.0).float()          # [B, N_sym]
        return bits                         # [B, N_sym*1]

    if s == "qpsk":
        b_r = (re < 0.0).float()           # [B, N_sym]
        b_i = (im < 0.0).float()           # [B, N_sym]
        # Interleave: b_r[:,0], b_i[:,0], b_r[:,1], b_i[:,1], ...
        bits = torch.stack([b_r, b_i], dim=2).reshape(B, N_sym * 2)
        return bits

    # 16-QAM: nearest constellation point (ML = minimum Euclidean distance)
    con, bits_lut = _qam16_tables(symbols.device)   # [16,2], [16,4]
    # symbols as [B, N_sym, 1, 2] vs constellation [1, 1, 16, 2]
    sym_ri = torch.stack([re, im], dim=-1).unsqueeze(2)   # [B, N_sym, 1, 2]
    con_exp = con.unsqueeze(0).unsqueeze(0)               # [1, 1, 16, 2]
    dist = (sym_ri - con_exp).pow(2).sum(dim=-1)          # [B, N_sym, 16]
    idx = dist.argmin(dim=-1)                             # [B, N_sym]
    bits = bits_lut[idx]                                  # [B, N_sym, 4]
    return bits.reshape(B, N_sym * 4)
