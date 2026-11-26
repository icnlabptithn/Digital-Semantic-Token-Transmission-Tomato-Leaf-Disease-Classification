"""Quantization blocks for later digital semantic-transmission experiments."""

from __future__ import annotations

import torch
from torch import nn


class StraightThroughUniformQuantizer(nn.Module):
    """Uniform quantizer with a straight-through gradient estimator.

    This is intentionally lightweight. It keeps the stage-3/4 AWGN and TDL
    pipelines runnable while allowing stage-7 equal-bit experiments.
    """

    def __init__(self, bits: int = 4, clip_value: float = 2.5, enabled: bool = False) -> None:
        super().__init__()
        self.bits = int(bits)
        self.clip_value = float(clip_value)
        self.enabled = bool(enabled)
        if self.bits < 1:
            raise ValueError("bits must be >= 1")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        q_levels = 2 ** self.bits - 1
        x_clip = torch.clamp(x, -self.clip_value, self.clip_value)
        x_norm = (x_clip + self.clip_value) / (2.0 * self.clip_value)
        x_quant = torch.round(x_norm * q_levels) / q_levels
        x_dequant = x_quant * (2.0 * self.clip_value) - self.clip_value
        return x + (x_dequant - x).detach()
