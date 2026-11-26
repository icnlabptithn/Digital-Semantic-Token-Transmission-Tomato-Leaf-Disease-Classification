"""Simple differentiable channels for semantic communication baselines."""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn


class IdentityChannel(nn.Module):
    def __init__(self, csi_dim: int = 4) -> None:
        super().__init__()
        self.csi_dim = csi_dim

    def sample_csi(self, batch_size: int, device: torch.device, fixed_snr_db: Optional[float] = None) -> Dict[str, torch.Tensor]:
        snr_db = torch.full((batch_size,), 99.0 if fixed_snr_db is None else float(fixed_snr_db), device=device)
        csi_vec = torch.zeros(batch_size, self.csi_dim, device=device)
        csi_vec[:, 0] = snr_db / 30.0
        return {"snr_db": snr_db, "csi_vec": csi_vec}

    def forward(self, tx: torch.Tensor, csi: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        return tx


class AWGNChannel(nn.Module):
    """Real-valued AWGN channel operating on latent symbols.

    Input shape: [B, N, D]. Noise power is computed per sample from the actual
    latent-symbol power, so the nominal SNR is coupled to the transmitter output.
    """

    def __init__(
        self,
        snr_min_db: float = 0.0,
        snr_max_db: float = 20.0,
        csi_dim: int = 4,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.snr_min_db = float(snr_min_db)
        self.snr_max_db = float(snr_max_db)
        self.csi_dim = int(csi_dim)
        self.eps = float(eps)

    def sample_csi(self, batch_size: int, device: torch.device, fixed_snr_db: Optional[float] = None) -> Dict[str, torch.Tensor]:
        if fixed_snr_db is None:
            snr_db = torch.empty(batch_size, device=device).uniform_(self.snr_min_db, self.snr_max_db)
        else:
            snr_db = torch.full((batch_size,), float(fixed_snr_db), device=device)
        csi_vec = torch.zeros(batch_size, self.csi_dim, device=device)
        csi_vec[:, 0] = snr_db / 30.0
        return {"snr_db": snr_db, "csi_vec": csi_vec}

    def forward(self, tx: torch.Tensor, csi: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        if csi is None or "snr_db" not in csi:
            csi = self.sample_csi(tx.shape[0], tx.device)
        # Cast snr_db to tx.dtype to keep all arithmetic in the same floating-point
        # type (prevents implicit promotions and errors under mixed-precision training).
        snr_db = csi["snr_db"].to(device=tx.device, dtype=tx.dtype).view(-1, 1, 1)
        snr_linear = torch.pow(torch.tensor(10.0, device=tx.device, dtype=tx.dtype), snr_db / 10.0)
        power = tx.pow(2).mean(dim=(1, 2), keepdim=True).clamp_min(self.eps)
        noise_var = power / snr_linear
        noise = torch.randn_like(tx) * torch.sqrt(noise_var)
        return tx + noise
