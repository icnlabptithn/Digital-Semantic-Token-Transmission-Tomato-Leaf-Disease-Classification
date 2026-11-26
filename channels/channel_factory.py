from __future__ import annotations

from typing import Any, Dict

from .simple_channels import IdentityChannel, AWGNChannel
from .ch_3gpp import TDLStyleChannel


def build_channel(cfg: Dict[str, Any]):
    channel_cfg = cfg.get("channel", cfg)
    channel_type = str(channel_cfg.get("type", "awgn")).lower()
    model_type = str(cfg.get("model", {}).get("type", "semcom")).lower()

    # Digital SemCom pipeline uses channels with API: forward(symbols, snr_db) -> (noisy, csi_dict).
    # Always route to digital_channels for digital_semcom models, regardless of channel.type.
    if model_type == "digital_semcom" or channel_type in {"tr38901_rel19_tdl", "digital_awgn"}:
        from .digital_channels import build_digital_channel
        return build_digital_channel(channel_cfg)

    # Legacy latent SemCom channels: forward(tx_signal, csi) -> rx_signal
    csi_dim = int(channel_cfg.get("csi_dim", cfg.get("model", {}).get("csi_dim", 4)))
    if channel_type in {"none", "identity", "clean"}:
        return IdentityChannel(csi_dim=csi_dim)
    if channel_type == "awgn":
        return AWGNChannel(
            snr_min_db=channel_cfg.get("snr_min_db", 0.0),
            snr_max_db=channel_cfg.get("snr_max_db", 20.0),
            csi_dim=csi_dim,
        )
    if channel_type in {"tdl", "3gpp_tdl", "tdl_style", "cdl_style"}:
        return TDLStyleChannel(
            profile=channel_cfg.get("profile", "TDL-A"),
            snr_min_db=channel_cfg.get("snr_min_db", 0.0),
            snr_max_db=channel_cfg.get("snr_max_db", 20.0),
            carrier_frequency_ghz=channel_cfg.get("carrier_frequency_ghz", 3.5),
            delay_spread_ns=channel_cfg.get("delay_spread_ns", 100.0),
            sample_period_ns=channel_cfg.get("sample_period_ns", 25.0),
            doppler_hz=channel_cfg.get("doppler_hz", 0.0),
            csi_dim=csi_dim,
            normalize_fading_output=channel_cfg.get("normalize_fading_output", True),
        )
    raise ValueError(f"Unsupported channel type: {channel_type}")
