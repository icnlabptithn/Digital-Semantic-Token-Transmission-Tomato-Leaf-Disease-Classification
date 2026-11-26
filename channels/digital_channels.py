"""Digital channels: AWGN and TR 38.901 Rel-19 compact TDL for symbol-level transmission.

Scope (Section III of the paper):
    Single-stream I/Q tapped-delay model — NOT full 3GPP physical layer.
    No OFDM resource grid, CDL array response, MIMO beamforming, channel estimation,
    link adaptation, HARQ, or scheduler. Replace with Sionna/QuaDRiGa adapter for
    publication-grade physical-layer claims, keeping the same forward() API.

API contract:
    noisy_symbols, csi_dict = channel(symbols, snr_db)
    csi_dict = {"csi_vec": Tensor[B, 4]}

CSI vector layout (4 dims):
    [0] rms_delay_norm   — RMS delay spread normalised to [0,1] w.r.t. 1000 ns
    [1] k_factor         — Rician K-factor (0 for NLOS profiles)
    [2] doppler_norm     — Doppler frequency normalised to [0,1] w.r.t. 100 Hz
    [3] snr_est_norm     — SNR estimate normalised to [0,1] w.r.t. SNR in [−10, 30] dB
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
from torch import nn

from digital.tr38901_profiles import get_profile


# ── helpers ───────────────────────────────────────────────────────────────────

def _snr_db_to_noise_std(snr_db: float | torch.Tensor, signal_power: float = 1.0) -> torch.Tensor:
    """Return per-real-dimension noise std for complex AWGN at given SNR."""
    if not isinstance(snr_db, torch.Tensor):
        snr_db = torch.tensor(float(snr_db))
    snr_lin = 10.0 ** (snr_db / 10.0)
    # noise power per complex dim = signal_power / (2 * SNR)
    return torch.sqrt(signal_power / (2.0 * snr_lin))


def _make_snr_batch(snr_db: float | torch.Tensor, B: int, device: torch.device) -> torch.Tensor:
    """Return [B] tensor of SNR values."""
    if isinstance(snr_db, (int, float)):
        return torch.full((B,), float(snr_db), device=device)
    t = snr_db.to(device).float()
    if t.ndim == 0:
        return t.expand(B)
    return t


def _snr_norm(snr_db: torch.Tensor, lo: float = -10.0, hi: float = 30.0) -> torch.Tensor:
    """Normalise SNR in dB to [0, 1]."""
    return ((snr_db - lo) / (hi - lo)).clamp(0.0, 1.0)


# ── AWGN Channel ──────────────────────────────────────────────────────────────

class AWGNChannel(nn.Module):
    """Additive White Gaussian Noise channel for complex baseband symbols.

    Adds independent Gaussian noise to real and imaginary parts.
    Signal power is assumed to be 1.0 (unit-energy constellations from modem.py).
    """

    def sample_csi(
        self,
        snr_db: float | torch.Tensor,
        batch_size: int,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """Transmitter-side CSI for a target SNR, available before transmission.

        It depends only on quantities the transmitter already knows (the
        configured channel and the operating SNR), never on the realised noise,
        so a gate may condition on it without violating causality.
        """
        snr_batch = _make_snr_batch(snr_db, batch_size, device)
        # CSI: [rms_delay=0, k_factor=0, doppler=0, snr_norm]
        csi_vec = torch.zeros(batch_size, 4, device=device)
        csi_vec[:, 3] = _snr_norm(snr_batch)
        return {"csi_vec": csi_vec}

    def forward(
        self,
        symbols: torch.Tensor,
        snr_db: float | torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            symbols: Complex tensor [B, N_sym].
            snr_db:  Scalar or Tensor[B] — SNR in dB.

        Returns:
            noisy_symbols: Complex tensor [B, N_sym].
            csi_dict: {"csi_vec": Tensor[B, 4]}.
        """
        B = symbols.shape[0]
        snr_batch = _make_snr_batch(snr_db, B, symbols.device)   # [B]

        # Per-sample noise std  [B, 1]
        noise_std = _snr_db_to_noise_std(snr_batch).to(symbols.device).view(B, 1)

        noise_r = torch.randn_like(symbols.real) * noise_std
        noise_i = torch.randn_like(symbols.imag) * noise_std
        noisy = torch.complex(symbols.real + noise_r, symbols.imag + noise_i)

        return noisy, self.sample_csi(snr_batch, B, symbols.device)


# ── TR 38.901 Rel-19 TDL Channel ─────────────────────────────────────────────

class TR38901Rel19TDLChannel(nn.Module):
    """Compact single-stream TDL channel from TR 38.901 Release 19.

    Simulates I/Q tapped-delay Rayleigh fading for symbol sequences.
    Each forward call draws fresh i.i.d. complex Gaussian tap gains (block-fading
    per batch item), convolves with the symbol sequence, normalises power, then
    adds AWGN.

    The tap delays are converted to sample indices at the configured sample rate;
    fractional delays are rounded to the nearest integer sample.

    Args:
        profile:               'TDL-A' or 'TDL-C'  (Rel-19 tap tables).
        carrier_frequency_ghz: fc (used for CSI metadata only in this model).
        delay_spread_ns:       DS — scales the normalised delays.
        sample_period_ns:      Ts — determines the delay-tap grid.
        doppler_hz:            Max Doppler (used for CSI metadata only).
        csi_dim:               Must be 4 (layout fixed by API contract).
        normalize_power:       Normalise fading output to unit average power.
        equalize:              Apply frequency-domain MMSE equalization after
                               the channel (eliminates ISI floor for training).
    """

    def __init__(
        self,
        profile: str = "TDL-C",
        carrier_frequency_ghz: float = 3.5,
        delay_spread_ns: float = 100.0,
        sample_period_ns: float = 25.0,
        doppler_hz: float = 0.0,
        csi_dim: int = 4,
        normalize_power: bool = True,
        equalize: bool = False,
        # ── CSI mismatch modes ──────────────────────────────────────────
        csi_mode: str = "perfect",   # perfect | noisy | quantized | outdated
        csi_noise_std: float = 0.1,  # additive Gaussian noise std on each CSI dim
        csi_quant_bits: int = 2,     # uniform quantization: 2^bits levels in [0,1]
        csi_delay_steps: int = 3,    # outdated: CSI lags this many forward() calls
    ) -> None:
        super().__init__()
        assert csi_dim == 4, "CSI vector must be 4-dimensional (API contract)"
        assert csi_mode in ("perfect", "noisy", "quantized", "outdated"), \
            f"csi_mode must be one of perfect/noisy/quantized/outdated, got '{csi_mode}'"
        self.profile_name          = profile.upper()
        self.carrier_frequency_ghz = float(carrier_frequency_ghz)
        self.delay_spread_ns       = float(delay_spread_ns)
        self.sample_period_ns      = float(sample_period_ns)
        self.doppler_hz            = float(doppler_hz)
        self.normalize_power       = bool(normalize_power)
        self.equalize              = bool(equalize)
        self.csi_mode              = csi_mode
        self.csi_noise_std         = float(csi_noise_std)
        self.csi_quant_bits        = int(csi_quant_bits)
        self.csi_delay_steps       = int(csi_delay_steps)
        self._csi_history: list    = []   # ring buffer for outdated mode

        # Load tap table and compute absolute delay samples
        prof = get_profile(self.profile_name)
        norm_delays  = prof["norm_delays"]                           # [L]
        powers_db    = prof["powers_db"]                             # [L]
        self.k_factor = float(prof["k_factor"])

        # Absolute delays in ns
        abs_delays_ns = norm_delays * self.delay_spread_ns           # [L]
        # Convert to integer sample indices (round)
        tap_samples = (abs_delays_ns / self.sample_period_ns).round().astype(int)

        # Linear tap powers (normalised so total = 1)
        tap_powers_lin = 10.0 ** (powers_db / 10.0)
        tap_powers_lin = tap_powers_lin / tap_powers_lin.sum()

        # Build sparse tap vector indexed by max_delay_samples+1 length
        max_tap = int(tap_samples.max()) + 1
        tap_power_vec = torch.zeros(max_tap, dtype=torch.float32)
        for s, p in zip(tap_samples, tap_powers_lin):
            tap_power_vec[s] = tap_power_vec[s] + float(p)   # merge taps at same sample

        # Store as buffers (moved with .to(device))
        self.register_buffer("tap_power_vec", tap_power_vec)          # [max_tap]

        # RMS delay spread for CSI (normalised to 1000 ns)
        rms_delay_ns = float(
            ((norm_delays * self.delay_spread_ns) ** 2 * tap_powers_lin).sum() ** 0.5
        )
        self._rms_delay_norm = min(rms_delay_ns / 1000.0, 1.0)
        self._doppler_norm   = min(self.doppler_hz / 100.0, 1.0)

    def _corrupt_csi(self, csi_vec: torch.Tensor) -> torch.Tensor:
        """Apply CSI mismatch according to self.csi_mode. Returns corrupted [B, 4]."""
        if self.csi_mode == "perfect":
            return csi_vec

        if self.csi_mode == "noisy":
            noise = torch.randn_like(csi_vec) * self.csi_noise_std
            return (csi_vec + noise).clamp(0.0, 1.0)

        if self.csi_mode == "quantized":
            levels = 2 ** self.csi_quant_bits
            # Round each dim to nearest quantization level in [0, 1]
            return (csi_vec * (levels - 1)).round() / (levels - 1)

        if self.csi_mode == "outdated":
            # Push perfect CSI into history; return csi_delay_steps steps ago
            self._csi_history.append(csi_vec.detach().clone())
            if len(self._csi_history) > self.csi_delay_steps + 1:
                self._csi_history.pop(0)
            # Use oldest available (most outdated)
            return self._csi_history[0]

        return csi_vec  # fallback

    def _build_csi_vec(self, snr_batch: torch.Tensor, B: int, device: torch.device) -> torch.Tensor:
        """Clean 4-dim CSI vector. Dims 0-2 are static channel configuration;
        only dim 3 (SNR) varies at run time."""
        csi_vec = torch.zeros(B, 4, device=device)
        csi_vec[:, 0] = self._rms_delay_norm
        csi_vec[:, 1] = self.k_factor
        csi_vec[:, 2] = self._doppler_norm
        csi_vec[:, 3] = _snr_norm(snr_batch)
        return csi_vec

    def sample_csi(
        self,
        snr_db: float | torch.Tensor,
        batch_size: int,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """Transmitter-side CSI for a target SNR, available before transmission.

        This is the only place `csi_mode` takes effect. The gate is the sole
        consumer of CSI, so corrupting a copy that nothing reads would measure
        nothing at all.
        """
        snr_batch = _make_snr_batch(snr_db, batch_size, device)
        csi_vec = self._corrupt_csi(self._build_csi_vec(snr_batch, batch_size, device))
        return {"csi_vec": csi_vec, "csi_mode": self.csi_mode}

    def _draw_taps(self, B: int, device: torch.device) -> torch.Tensor:
        """Draw complex Gaussian fading gains scaled by tap power. Returns [B, max_tap]."""
        L = self.tap_power_vec.shape[0]
        std = torch.sqrt(self.tap_power_vec / 2.0).to(device)  # [L] per-real-dim std
        h_r = torch.randn(B, L, device=device) * std
        h_i = torch.randn(B, L, device=device) * std
        return torch.complex(h_r, h_i)   # [B, L]

    def _mmse_equalize(
        self,
        received: torch.Tensor,
        h: torch.Tensor,
        snr_batch: torch.Tensor,
    ) -> torch.Tensor:
        """Frequency-domain MMSE single-carrier equalization.

        Inverts ISI introduced by the TDL channel. Uses the same linear-
        convolution FFT length as _convolve so the channel model is consistent.

        X_hat[k] = conj(H[k]) / (|H[k]|^2 + 1/SNR) * Y[k]
        """
        B, N = received.shape
        L = h.shape[1]
        fft_len = N + L - 1

        H = torch.fft.fft(h, n=fft_len)        # [B, fft_len] complex
        Y = torch.fft.fft(received, n=fft_len)  # [B, fft_len] complex

        snr_lin = (10.0 ** (snr_batch / 10.0)).view(B, 1).to(received.device)
        H_abs2 = (H * H.conj()).real.clamp_min(1e-12)
        W = H.conj() / (H_abs2 + 1.0 / snr_lin.clamp_min(1e-6))
        return torch.fft.ifft(W * Y, n=fft_len)[..., :N]   # [B, N] complex

    def _convolve(self, symbols: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Convolve [B, N_sym] complex symbols with [B, L] complex taps.

        Uses linear (non-circular) convolution via real FFT on each real/imag part
        independently, exploiting the identity:
            (a+jb)*(c+jd) = (ac-bd) + j(ad+bc)
        """
        B, N = symbols.shape
        L    = h.shape[1]
        N_out = N  # keep same length (truncate multipath tail — per-frame block fading)

        # Pad to N + L - 1 for linear convolution, then take first N samples
        fft_len = N + L - 1

        # Work in float32 (torch FFT on complex float32)
        sr, si = symbols.real, symbols.imag
        hr, hi = h.real,       h.imag

        Sr = torch.fft.rfft(sr, n=fft_len)
        Si = torch.fft.rfft(si, n=fft_len)
        Hr = torch.fft.rfft(hr, n=fft_len)
        Hi = torch.fft.rfft(hi, n=fft_len)

        # Complex multiply in frequency domain
        Yr = Sr * Hr - Si * Hi
        Yi = Sr * Hi + Si * Hr

        yr = torch.fft.irfft(Yr, n=fft_len)[..., :N_out]
        yi = torch.fft.irfft(Yi, n=fft_len)[..., :N_out]
        return torch.complex(yr, yi)   # [B, N]

    def forward(
        self,
        symbols: torch.Tensor,
        snr_db: float | torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            symbols: Complex tensor [B, N_sym].
            snr_db:  Scalar or Tensor[B].

        Returns:
            noisy_symbols: Complex tensor [B, N_sym].
            csi_dict: {"csi_vec": Tensor[B, 4]}.
        """
        B = symbols.shape[0]
        device = symbols.device
        snr_batch = _make_snr_batch(snr_db, B, device)   # [B]

        # ── 1. Draw i.i.d. block-fading taps ─────────────────────────────────
        h = self._draw_taps(B, device)                    # [B, L]

        if self.equalize:
            # Normalise h to unit power so the MMSE model is internally consistent.
            # With unit-power h, the faded output has ~unit average power for long x.
            h_power = (h.real ** 2 + h.imag ** 2).sum(dim=1, keepdim=True).clamp_min(1e-8)
            h = h / torch.sqrt(h_power)

        # ── 2. Convolve symbols with channel ─────────────────────────────────
        faded = self._convolve(symbols, h)                # [B, N_sym]

        # ── 3. Normalise faded power to 1 (skipped when equalize=True; h is
        #        already normalised so power is approx. correct) ──────────────
        if self.normalize_power and not self.equalize:
            power = (faded.real ** 2 + faded.imag ** 2).mean(dim=1, keepdim=True).clamp_min(1e-8)
            faded = faded / torch.sqrt(power)

        # ── 4. Add AWGN ───────────────────────────────────────────────────────
        noise_std = _snr_db_to_noise_std(snr_batch).to(device).view(B, 1)
        noise = torch.complex(
            torch.randn_like(faded.real) * noise_std,
            torch.randn_like(faded.imag) * noise_std,
        )
        noisy = faded + noise

        # ── 5. Frequency-domain MMSE equalization (optional) ──────────────────
        if self.equalize:
            noisy = self._mmse_equalize(noisy, h, snr_batch)

        # ── 6. Build CSI vector [B, 4] ────────────────────────────────────────
        # Returned for logging only. The transmitter-side gate reads CSI from
        # sample_csi(), which is where csi_mode is applied.
        csi_vec = self._build_csi_vec(snr_batch, B, device)

        return noisy, {"csi_vec": csi_vec, "csi_mode": self.csi_mode}


# ── Factory ───────────────────────────────────────────────────────────────────

def build_digital_channel(cfg: dict) -> nn.Module:
    """Build AWGN or TDL channel from config dict (channel: section of YAML)."""
    ch_type = str(cfg.get("type", "awgn")).lower()
    if ch_type == "awgn":
        return AWGNChannel()
    if ch_type in ("tdl", "tr38901_rel19_tdl"):
        return TR38901Rel19TDLChannel(
            profile=cfg.get("profile", "TDL-C"),
            carrier_frequency_ghz=float(cfg.get("carrier_frequency_ghz", 3.5)),
            delay_spread_ns=float(cfg.get("delay_spread_ns", 100.0)),
            sample_period_ns=float(cfg.get("sample_period_ns", 25.0)),
            doppler_hz=float(cfg.get("doppler_hz", 0.0)),
            csi_dim=int(cfg.get("csi_dim", 4)),
            normalize_power=bool(cfg.get("normalize_power", True)),
            equalize=bool(cfg.get("equalize", False)),
            csi_mode=str(cfg.get("csi_mode", "perfect")),
            csi_noise_std=float(cfg.get("csi_noise_std", 0.1)),
            csi_quant_bits=int(cfg.get("csi_quant_bits", 2)),
            csi_delay_steps=int(cfg.get("csi_delay_steps", 3)),
        )
    raise ValueError(f"Unknown digital channel type '{ch_type}'. Supported: awgn, tr38901_rel19_tdl")
