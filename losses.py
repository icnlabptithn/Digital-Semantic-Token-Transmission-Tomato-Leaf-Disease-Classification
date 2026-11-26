"""Loss functions for tomato-leaf Vision SemCom.

Total loss:
    L = L_cls + lambda_r L_rate + lambda_s L_sparse + lambda_b L_rob
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def compute_losses(outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], cfg: dict) -> Tuple[torch.Tensor, Dict[str, float]]:
    loss_cfg = cfg.get("loss", {})
    labels = batch["label"].to(outputs["logits"].device)

    cls_loss = F.cross_entropy(outputs["logits"], labels)
    total = cls_loss
    log = {"loss_cls": float(cls_loss.detach().cpu())}

    if "rate_soft" in outputs:
        budget_bits = float(loss_cfg.get("budget_bits", cfg.get("model", {}).get("budget_bits", 1e9)))
        lambda_rate = float(loss_cfg.get("lambda_rate", 0.0))
        rate = outputs["rate_soft"]
        rate_loss = torch.relu(rate - budget_bits).pow(2).mean() / max(budget_bits, 1.0) ** 2
        total = total + lambda_rate * rate_loss
        log["loss_rate"] = float(rate_loss.detach().cpu())
        log["rate_mean"] = float(outputs.get("rate", rate).detach().mean().cpu())
        log["rate_soft_mean"] = float(rate.detach().mean().cpu())
    else:
        log["loss_rate"] = 0.0
        log["rate_mean"] = 0.0
        log["rate_soft_mean"] = 0.0

    if "mask_scores" in outputs:
        lambda_sparse = float(loss_cfg.get("lambda_sparse", 0.0))
        sparse_loss = outputs["mask_scores"].mean()
        total = total + lambda_sparse * sparse_loss
        log["loss_sparse"] = float(sparse_loss.detach().cpu())
        log["tokens_kept_mean"] = float(outputs.get("mask_hard", outputs["mask_scores"]).sum(dim=1).detach().mean().cpu())
    else:
        log["loss_sparse"] = 0.0
        log["tokens_kept_mean"] = 0.0

    if "vq_loss" in outputs:
        lambda_commit = float(loss_cfg.get("lambda_commit", 0.25))
        vq_loss = outputs["vq_loss"]
        total = total + lambda_commit * vq_loss
        log["loss_vq"] = float(vq_loss.detach().cpu())
    else:
        log["loss_vq"] = 0.0

    if "logits_rob" in outputs and float(loss_cfg.get("lambda_rob", 0.0)) > 0:
        lambda_rob = float(loss_cfg.get("lambda_rob", 0.0))
        p1 = F.softmax(outputs["logits"], dim=-1)
        p2 = F.softmax(outputs["logits_rob"], dim=-1)
        rob_loss = (p1 - p2).pow(2).sum(dim=-1).mean()
        total = total + lambda_rob * rob_loss
        log["loss_rob"] = float(rob_loss.detach().cpu())
    else:
        log["loss_rob"] = 0.0

    log["loss_total"] = float(total.detach().cpu())
    return total, log
