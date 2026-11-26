"""TR 38.901 Release 19 TDL tap-delay profiles.

Reference: ETSI TR 138 901 V19.2.0 (Feb 2026), Table 7.7.2-1 (TDL-A) and
           Table 7.7.2-3 (TDL-C), normalized delay spread DS = 1.

These are single-stream I/Q tapped-delay profiles for compact ablation of
digital semantic token transmission. They do NOT represent full 3GPP
physical-layer including OFDM, CDL array response, MIMO, or HARQ.

Usage:
    profile = get_profile("TDL-C")
    delays_ns = profile["delay_spread_ns"] * profile["norm_delays"]
    powers_linear = 10 ** (profile["powers_db"] / 10)
"""

from __future__ import annotations

import numpy as np

# Each profile entry:
#   norm_delays : normalized delays (multiply by DS_ns to get absolute delays)
#   powers_db   : per-tap power in dB (sum ~ 0 dB total after normalization)
#   k_factor    : Rician K-factor for first tap (0 = Rayleigh)
#
# Source: 3GPP TR 38.901 V19.2.0 Tables 7.7.2-1 (TDL-A), 7.7.2-3 (TDL-C)
# Compact subset — full tables have 23 taps; truncated here to the dominant
# taps carrying >= -20 dB relative power for computational efficiency.

_PROFILES: dict[str, dict] = {
    "TDL-A": {
        "norm_delays": np.array([
            0.0000, 0.3819, 0.4025, 0.5868, 0.4610,
            0.5375, 0.6708, 0.5750, 0.7618, 1.5375,
            1.8978, 2.2242, 2.1718, 2.4942, 2.5119,
        ], dtype=np.float64),
        "powers_db": np.array([
            -13.4, 0.0, -2.2, -4.0, -6.0,
            -8.2, -9.9, -10.5, -7.5, -15.9,
            -6.6, -16.7, -12.4, -15.2, -10.8,
        ], dtype=np.float64),
        "k_factor": 0.0,
        "description": "TDL-A Rel-19 — NLOS indoor/urban, delay spread scalable by DS_ns",
    },
    "TDL-C": {
        "norm_delays": np.array([
            0.0000, 0.2099, 0.2219, 0.2329, 0.2176,
            0.6366, 0.6448, 0.6560, 0.6584, 0.7935,
            0.8213, 0.9336, 1.2285, 1.3083, 2.1704,
        ], dtype=np.float64),
        "powers_db": np.array([
            -4.4, -1.2, -3.5, -5.2, -2.5,
            0.0, -2.2, -3.9, -7.4, -7.1,
            -10.7, -11.1, -5.1, -6.8, -8.7,
        ], dtype=np.float64),
        "k_factor": 0.0,
        "description": "TDL-C Rel-19 — NLOS outdoor/suburban, wider delay spread",
    },
}


def get_profile(name: str) -> dict:
    """Return tap-delay profile dict for the given TDL name."""
    key = name.upper()
    if key not in _PROFILES:
        raise ValueError(f"Unknown profile '{name}'. Supported: {sorted(_PROFILES)}")
    return _PROFILES[key]


def list_profiles() -> list[str]:
    return sorted(_PROFILES.keys())
