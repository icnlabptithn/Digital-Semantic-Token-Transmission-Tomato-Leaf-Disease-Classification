"""TDL-style channel wrapper for FR1 semantic-communication experiments.

This module implements a PyTorch tapped-delay-line fading channel with an API
compatible with the deployment plan. It is suitable for controlled ablation of
semantic gates under multipath fading, but it is not a full TR 38.901 OFDM/CDL
implementation. Replace this class with a Sionna-backed adapter for strict 3GPP
compliance while preserving the same `sample_csi` and `forward` interface.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import nn


_TDL_PROFILES = {
    # Relative delays and average powers are compact engineering profiles for
    # reproducible multipath stress tests. They intentionally remain short so
    # token-level latent sequences are not destroyed by excessive delay spread.
    "TDL-A": {
        "profile_id": 0.25,
        "relative_delays": [0.0, 0.3, 0.9, 1.7, 2.5, 3.8],
        "powers_db": [0.0, -1.5, -3.5, -7.0, -10.0, -15.0],
    },
    "TDL-C": {
        "profile_id": 0.50,
        "relative_delays": [0.0, 0.2, 0.5, 1.6, 2.3, 5.0, 6.6],
        "powers_db": [-2.0, -0.5, 0.0, -3.0, -8.0, -12.0, -18.0],
    },
    "CDL-A-STYLE": {
        "profile_id": 0.75,
        "relative_delays": [0.0, 0.1, 0.4, 1.2, 2.0, 3.0, 4.8, 7.2],
        "powers_db": [0.0, -0.8, -2.0, -4.5, -7.5, -10.0, -13.5, -17.0],
    },
}


class TDLStyleChannel(nn.Module):
    def __init__(
        self,
        profile: str = "TDL-A",
        snr_min_db: float = 0.0,
        snr_max_db: float = 20.0,
        carrier_frequency_ghz: float = 3.5,
        delay_spread_ns: float = 100.0,
        sample_period_ns: float = 25.0,
        doppler_hz: float = 0.0,
        csi_dim: int = 4,
        normalize_fading_output: bool = True,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        profile = profile.upper()
        if profile not in _TDL_PROFILES:
            raise ValueError(f"Unsupported profile={profile}. Supported: {sorted(_TDL_PROFILES)}")
        self.profile = profile
        self.snr_min_db = float(snr_min_db)
        self.snr_max_db = float(snr_max_db)
        self.carrier_frequency_ghz = float(carrier_frequency_ghz)
        self.delay_spread_ns = float(delay_spread_ns)
        self.sample_period_ns = float(sample_period_ns)
        self.doppler_hz = float(doppler_hz)
        self.csi_dim = int(csi_dim)
        self.normalize_fading_output = bool(normalize_fading_output)
        self.eps = float(eps)

        delays, powers = self._build_taps()
        self.register_buffer("delay_samples", delays.long())
        self.register_buffer("tap_powers", powers.float())
        self.profile_id = float(_TDL_PROFILES[self.profile]["profile_id"])

    def _build_taps(self) -> Tuple[torch.Tensor, torch.Tensor]:
        p = _TDL_PROFILES[self.profile]
        relative_delays = torch.tensor(p["relative_delays"], dtype=torch.float32)
        powers_db = torch.tensor(p["powers_db"], dtype=torch.float32)
        powers = torch.pow(torch.tensor(10.0), powers_db / 10.0)
        powers = powers / powers.sum().clamp_min(self.eps)
        delay_ns = relative_delays * self.delay_spread_ns
        delay_samples = torch.round(delay_ns / max(self.sample_period_ns, self.eps)).long()
        delay_samples = torch.unique(delay_samples, sorted=True)
        if delay_samples.numel() < powers.numel():
            # Aggregate powers when multiple relative delays collapse to the same token index.
            agg = torch.zeros_like(delay_samples, dtype=torch.float32)
            raw = torch.round(delay_ns / max(self.sample_period_ns, self.eps)).long()
            for i, d in enumerate(delay_samples):
                agg[i] = powers[raw == d].sum()
            powers = agg / agg.sum().clamp_min(self.eps)
        return delay_samples, powers

    def sample_csi(self, batch_size: int, device: torch.device, fixed_snr_db: Optional[float] = None) -> Dict[str, torch.Tensor]:
        if fixed_snr_db is None:
            snr_db = torch.empty(batch_size, device=device).uniform_(self.snr_min_db, self.snr_max_db)
        else:
            snr_db = torch.full((batch_size,), float(fixed_snr_db), device=device)
        csi_vec = torch.zeros(batch_size, self.csi_dim, device=device)
        csi_vec[:, 0] = snr_db / 30.0
        if self.csi_dim > 1:
            csi_vec[:, 1] = self.profile_id
        if self.csi_dim > 2:
            csi_vec[:, 2] = self.delay_spread_ns / 1000.0
        if self.csi_dim > 3:
            csi_vec[:, 3] = self.doppler_hz / 1000.0
        return {"snr_db": snr_db, "csi_vec": csi_vec}

    def _random_taps(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        # Sample Rayleigh fading coefficients: h_k ~ N(0, tap_powers[k]).
        # tap_powers sums to 1 (normalised in _build_taps), so the expected total
        # received power already equals the transmitted power.
        # Do NOT L2-normalise the tap vector: doing so would collapse all profiles
        # (TDL-A, TDL-C, CDL-A-STYLE) to unit-norm realisations and erase the
        # characteristic per-tap power ratios that distinguish the profiles.
        powers = self.tap_powers.to(device=device, dtype=dtype).view(1, -1)
        return torch.randn(batch_size, powers.shape[1], device=device, dtype=dtype) * torch.sqrt(powers)

    def _apply_tdl(self, tx: torch.Tensor) -> torch.Tensor:
        batch_size, n_tokens, _ = tx.shape
        taps = self._random_taps(batch_size, tx.device, tx.dtype)
        y = torch.zeros_like(tx)
        for tap_idx, delay in enumerate(self.delay_samples.to(tx.device)):
            d = int(delay.item())
            if d >= n_tokens:
                continue
            coeff = taps[:, tap_idx].view(batch_size, 1, 1)
            if d == 0:
                y = y + coeff * tx
            else:
                y[:, d:, :] = y[:, d:, :] + coeff * tx[:, :-d, :]
        if self.normalize_fading_output:
            tx_power = tx.pow(2).mean(dim=(1, 2), keepdim=True).clamp_min(self.eps)
            y_power = y.pow(2).mean(dim=(1, 2), keepdim=True).clamp_min(self.eps)
            y = y * torch.sqrt(tx_power / y_power)
        return y

    def forward(self, tx: torch.Tensor, csi: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        if csi is None or "snr_db" not in csi:
            csi = self.sample_csi(tx.shape[0], tx.device)
        faded = self._apply_tdl(tx)
        # Cast snr_db to tx.dtype so that all arithmetic stays in the same
        # floating-point type (avoids implicit promotions and potential errors
        # when tx is float16 / bfloat16 in mixed-precision training).
        snr_db = csi["snr_db"].to(device=tx.device, dtype=tx.dtype).view(-1, 1, 1)
        snr_linear = torch.pow(torch.tensor(10.0, device=tx.device, dtype=tx.dtype), snr_db / 10.0)
        power = faded.pow(2).mean(dim=(1, 2), keepdim=True).clamp_min(self.eps)
        noise_var = power / snr_linear
        noise = torch.randn_like(faded) * torch.sqrt(noise_var)
        return faded + noise
