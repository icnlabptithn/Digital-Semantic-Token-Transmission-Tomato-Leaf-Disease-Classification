"""Evaluation utilities for tomato-leaf Vision SemCom."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

try:
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
except Exception:  # pragma: no cover
    accuracy_score = f1_score = confusion_matrix = classification_report = None

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

from losses import compute_losses


def move_batch_to_device(batch: Dict[str, object], device: torch.device) -> Dict[str, object]:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True) if torch.is_tensor(v) else v
    return out


def _macro_f1_fallback(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    labels = np.unique(np.concatenate([y_true, y_pred]))
    f1s = []
    for label in labels:
        tp = np.sum((y_true == label) & (y_pred == label))
        fp = np.sum((y_true != label) & (y_pred == label))
        fn = np.sum((y_true == label) & (y_pred != label))
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1s.append(2 * precision * recall / max(precision + recall, 1e-12))
    return float(np.mean(f1s)) if f1s else 0.0


def compute_metrics(y_true: Iterable[int], y_pred: Iterable[int]) -> Dict[str, float]:
    y_true = np.asarray(list(y_true), dtype=int)
    y_pred = np.asarray(list(y_pred), dtype=int)
    if y_true.size == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0}
    if accuracy_score is not None:
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        }
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": _macro_f1_fallback(y_true, y_pred),
    }


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    cfg: dict,
    device: torch.device,
    fixed_snr_db: Optional[float] = None,
) -> Dict[str, float]:
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    losses: Dict[str, List[float]] = {}
    extras: Dict[str, List[float]] = {}   # BER, IER, and other digital metrics
    for batch in tqdm(loader, desc="eval", leave=False):
        batch = move_batch_to_device(batch, device)
        outputs = model(batch["image"], fixed_snr_db=fixed_snr_db)
        _, loss_dict = compute_losses(outputs, batch, cfg)
        for k, v in loss_dict.items():
            losses.setdefault(k, []).append(float(v))
        # Collect digital-pipeline metrics if present
        for key in ("ber", "ier"):
            if key in outputs:
                extras.setdefault(key, []).append(float(outputs[key].detach().cpu()))
        pred = outputs["logits"].argmax(dim=1)
        y_true.extend(batch["label"].detach().cpu().tolist())
        y_pred.extend(pred.detach().cpu().tolist())
    metrics = compute_metrics(y_true, y_pred)
    for k, values in losses.items():
        metrics[k] = float(np.mean(values)) if values else 0.0
    for k, values in extras.items():
        metrics[k] = float(np.mean(values)) if values else 0.0
    return metrics


@torch.no_grad()
def collect_predictions(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    fixed_snr_db: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    for batch in tqdm(loader, desc="predict", leave=False):
        batch = move_batch_to_device(batch, device)
        outputs = model(batch["image"], fixed_snr_db=fixed_snr_db)
        y_true.extend(batch["label"].detach().cpu().tolist())
        y_pred.extend(outputs["logits"].argmax(dim=1).detach().cpu().tolist())
    return np.asarray(y_true), np.asarray(y_pred)


def save_json(obj: Dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def write_csv_rows(rows: List[Dict[str, object]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def compute_overhead_metrics(cfg: dict) -> Dict[str, object]:
    """Compute source_bits, coded_bits, channel_symbols from config.

    Uses digital.* section of the config.  Returns {} if not a digital pipeline.
    """
    dig = cfg.get("digital", {})
    if not dig:
        return {}

    model_cfg = cfg.get("model", {})
    gate_cfg  = model_cfg.get("gate", {})
    vq_cfg    = model_cfg.get("vq", {})

    mod_map = {"bpsk": 1, "qpsk": 2, "16qam": 4, "64qam": 6}
    modulation   = str(dig.get("modulation", "qpsk")).lower()
    bits_per_sym = mod_map.get(modulation, 2)
    repetition   = int(dig.get("repetition", 1))

    # Transmitted token count K: the gate's top_k when the gate is enabled, the
    # whole grid otherwise.  Deriving this from loss.budget_bits instead (which is
    # hard-coded to the gated budget in every config) reports 192 bits for un-gated
    # runs that actually send 392, making un-matched comparisons look matched.
    grid_size  = int(model_cfg.get("grid_size", 7))
    num_tokens = grid_size * grid_size
    if bool(gate_cfg.get("enabled", True)):
        tokens_sent = min(int(gate_cfg.get("top_k", model_cfg.get("top_k", num_tokens))), num_tokens)
    else:
        tokens_sent = num_tokens

    num_codes     = int(vq_cfg.get("num_codes", model_cfg.get("num_codes", 256)))
    bits_per_code = max(1, math.ceil(math.log2(max(2, num_codes))))

    source_bits     = tokens_sent * bits_per_code
    coded_bits      = source_bits * repetition
    channel_symbols = math.ceil(coded_bits / bits_per_sym)

    return {
        "modulation":      modulation,
        "repetition":      repetition,
        "bits_per_sym":    bits_per_sym,
        "tokens_total":    num_tokens,
        "tokens_sent":     tokens_sent,
        "num_codes":       num_codes,
        "bits_per_code":   bits_per_code,
        "source_bits":     source_bits,
        "coded_bits":      coded_bits,
        "channel_symbols": channel_symbols,
    }


def evaluate_snr_sweep(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    cfg: dict,
    device: torch.device,
    snr_points: Iterable[float],
) -> List[Dict[str, float]]:
    overhead = compute_overhead_metrics(cfg)
    n_sym    = overhead.get("channel_symbols", None)
    rows = []
    for snr in snr_points:
        metrics = evaluate(model, loader, cfg, device, fixed_snr_db=float(snr))
        row = {"snr_db": float(snr), **metrics}
        # Overhead metrics (same for every SNR point of this config)
        if overhead:
            row.update({
                "tokens_total":    overhead["tokens_total"],
                "tokens_sent":     overhead["tokens_sent"],
                "num_codes":       overhead["num_codes"],
                "bits_per_code":   overhead["bits_per_code"],
                "source_bits":     overhead["source_bits"],
                "coded_bits":      overhead["coded_bits"],
                "channel_symbols": overhead["channel_symbols"],
                "modulation":      overhead["modulation"],
                "repetition":      overhead["repetition"],
                "bits_per_sym":    overhead["bits_per_sym"],
            })
            # Efficiency: task performance per 100 channel symbols
            if n_sym and n_sym > 0:
                row["acc_per_100_sym"] = round(metrics.get("accuracy", 0.0) * 100 / n_sym, 5)
                row["f1_per_100_sym"]  = round(metrics.get("macro_f1", 0.0)  * 100 / n_sym, 5)
        rows.append(row)
    return rows


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    idx_to_label: Dict[int, str],
    out_png: str | Path,
    out_json: Optional[str | Path] = None,
) -> None:
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    labels = [idx_to_label[i] for i in sorted(idx_to_label.keys())]
    if confusion_matrix is not None:
        cm = confusion_matrix(y_true, y_pred, labels=list(sorted(idx_to_label.keys())))
    else:
        n = len(labels)
        cm = np.zeros((n, n), dtype=int)
        for t, p in zip(y_true, y_pred):
            cm[int(t), int(p)] += 1
    if out_json is not None:
        save_json({"labels": labels, "matrix": cm.tolist()}, out_json)
    if plt is None:
        return
    fig = plt.figure(figsize=(max(6, len(labels) * 0.8), max(5, len(labels) * 0.7)))
    ax = fig.add_subplot(111)
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


@torch.no_grad()
def save_token_mask_visualization(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    out_png: str | Path,
    max_samples: int = 8,
    fixed_snr_db: Optional[float] = None,
) -> None:
    if plt is None:
        return
    model.eval()
    batch = next(iter(loader))
    batch = move_batch_to_device(batch, device)
    outputs = model(batch["image"], fixed_snr_db=fixed_snr_db)
    if "mask_scores" not in outputs:
        return
    scores = outputs["mask_scores"][:max_samples].detach().cpu().numpy()
    n = scores.shape[1]
    g = int(np.sqrt(n))
    if g * g != n:
        return
    fig = plt.figure(figsize=(2.2 * min(max_samples, scores.shape[0]), 2.5))
    for i in range(min(max_samples, scores.shape[0])):
        ax = fig.add_subplot(1, min(max_samples, scores.shape[0]), i + 1)
        ax.imshow(scores[i].reshape(g, g), vmin=0, vmax=1)
        ax.set_title(f"sample {i}")
        ax.axis("off")
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
