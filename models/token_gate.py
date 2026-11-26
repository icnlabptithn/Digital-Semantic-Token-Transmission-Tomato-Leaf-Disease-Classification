"""Token gate for semantic-rate control.

The gate estimates one importance score per semantic token. During training the
module can use a straight-through top-K mask so gradients still flow through the
sigmoid scores. During inference it uses a hard top-K mask.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn


class TokenGate(nn.Module):
    def __init__(
        self,
        token_dim: int,
        csi_dim: int = 4,
        hidden_dim: int = 128,
        use_csi: bool = True,
        top_k: Optional[int] = None,
        soft_train: bool = True,
        random_select: bool = False,
        select_mode: str = "learned",
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.csi_dim = int(csi_dim)
        self.use_csi = bool(use_csi)
        self.top_k = top_k
        self.soft_train = bool(soft_train)
        self.random_select = bool(random_select)
        # "learned" ranks by the scorer, "static" always sends the same evenly
        # spaced tokens, "random" redraws them every call.  "static" is the
        # content-independent baseline that keeps the payload matched, so it
        # isolates *which* tokens are sent from *how many*.
        self.select_mode = "random" if random_select else str(select_mode)
        if self.select_mode not in ("learned", "static", "random"):
            raise ValueError(
                f"select_mode must be one of learned/static/random, got '{select_mode}'"
            )
        in_dim = self.token_dim + (self.csi_dim if self.use_csi else 0)
        self.scorer = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def _hard_topk(self, scores: torch.Tensor, top_k: Optional[int]) -> torch.Tensor:
        batch_size, num_tokens = scores.shape
        if top_k is None or top_k >= num_tokens:
            return torch.ones_like(scores)
        k = max(1, int(top_k))
        if self.select_mode == "static":
            # Evenly spaced over the flattened grid: distinct by construction, and
            # spatially spread so the baseline is not handicapped by picking one
            # corner of the image.
            idx = (torch.arange(k, device=scores.device) * num_tokens) // k
            idx = idx.unsqueeze(0).expand(batch_size, -1)
        elif self.select_mode == "random":
            rand = torch.rand_like(scores)
            idx = torch.topk(rand, k=k, dim=1).indices
        else:
            idx = torch.topk(scores, k=k, dim=1).indices
        mask = torch.zeros_like(scores)
        mask.scatter_(1, idx, 1.0)
        return mask

    def forward(self, tokens: torch.Tensor, csi: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        batch_size, num_tokens, _ = tokens.shape
        if self.use_csi:
            if csi is None or "csi_vec" not in csi:
                raise ValueError("CSI-aware token gate requires csi['csi_vec'].")
            csi_vec = csi["csi_vec"].to(tokens.device, dtype=tokens.dtype)
            csi_expand = csi_vec.unsqueeze(1).expand(batch_size, num_tokens, csi_vec.shape[-1])
            gate_in = torch.cat([tokens, csi_expand], dim=-1)
        else:
            gate_in = tokens
        alpha = torch.sigmoid(self.scorer(gate_in).squeeze(-1))
        hard = self._hard_topk(alpha, self.top_k)
        if self.training and self.soft_train:
            # Straight-through estimator: hard decision in the forward pass,
            # sigmoid score in the backward pass.
            effective = hard.detach() - alpha.detach() + alpha
        else:
            effective = hard
        return {"alpha": alpha, "mask_hard": hard, "mask_effective": effective}
