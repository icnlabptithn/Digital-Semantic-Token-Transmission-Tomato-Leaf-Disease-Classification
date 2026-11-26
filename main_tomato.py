"""Entry point for tomato-leaf Vision Semantic Communication experiments."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
from pathlib import Path
from typing import Dict, Optional

# cuBLAS needs a fixed workspace before the CUDA context is created, otherwise
# matmul reductions stay non-deterministic.  This must run before `import torch`.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import yaml
from tqdm import tqdm

from channels import build_channel
from dataset_tomato import build_dataloaders, save_label_map
from losses import compute_losses
from models.vision_semcom import build_model
from performance_tomato import (
    collect_predictions,
    evaluate,
    evaluate_snr_sweep,
    move_batch_to_device,
    save_confusion_matrix,
    save_json,
    save_token_mask_visualization,
    write_csv_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tomato-leaf Vision SemCom training/evaluation")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "validate", "test"])
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path for validate/test/resume")
    parser.add_argument("--run-dir", type=str, default=None, help="Override output run directory")
    parser.add_argument("--seed", type=int, default=None, help="Override runtime.seed from YAML for multi-seed experiments")
    return parser.parse_args()


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Same seed must reproduce the same run bit-for-bit, otherwise the paired
    # multi-seed comparisons are meaningless.  DETERMINISM_STRICT=1 turns the
    # remaining non-deterministic kernels into hard errors so they can be found.
    strict = os.environ.get("DETERMINISM_STRICT", "0") == "1"
    torch.use_deterministic_algorithms(True, warn_only=not strict)


def get_device(cfg: dict) -> torch.device:
    requested = str(cfg.get("runtime", {}).get("device", "auto"))
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def prepare_run_dir(cfg: dict, config_path: str | Path, run_dir_override: Optional[str] = None) -> Path:
    run_dir = Path(run_dir_override or cfg.get("runtime", {}).get("run_dir", "runs/tomato_debug"))
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, run_dir / "config.yaml")
    # Save the effective configuration after command-line overrides.
    # This file is the audit source for multi-seed reproducibility, so it has to
    # record the directory the run actually wrote to, not the one the YAML asked
    # for -- otherwise a --run-dir override leaves a misleading trail.
    cfg.setdefault("runtime", {})["run_dir"] = str(run_dir).replace("\\", "/")
    with (run_dir / "resolved_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return run_dir


def build_optimizer(cfg: dict, model: torch.nn.Module):
    optim_cfg = cfg.get("optimizer", {})
    name = str(optim_cfg.get("name", "adamw")).lower()
    lr = float(optim_cfg.get("lr", 1e-4))
    weight_decay = float(optim_cfg.get("weight_decay", 1e-4))
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def append_log(path: Path, row: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def save_checkpoint(path: Path, model, optimizer, epoch: int, best_metric: float, cfg: dict, label_to_idx: Dict[str, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "epoch": epoch,
            "best_metric": best_metric,
            "cfg": cfg,
            "label_to_idx": label_to_idx,
        },
        path,
    )


def load_checkpoint(path: str | Path, model, optimizer=None, map_location="cpu") -> dict:
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model"], strict=True)
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt


def train_one_epoch(model, loader, optimizer, cfg, device: torch.device) -> Dict[str, float]:
    model.train()
    accum: Dict[str, list] = {}
    lambda_rob = float(cfg.get("loss", {}).get("lambda_rob", 0.0))
    pbar = tqdm(loader, desc="train", leave=False)
    for batch in pbar:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(batch["image"])
        if lambda_rob > 0:
            if "rate" in outputs:
                # SemCom model: run a second stochastic forward pass with a fresh
                # channel realisation to compute the robustness (consistency) loss.
                outputs_rob = model(batch["image"])
                outputs["logits_rob"] = outputs_rob["logits"]
            else:
                # Pure classifier has no channel, so the robustness loss cannot be
                # applied.  Warn once so the misconfiguration is visible rather than
                # silently producing zero rob-loss.
                import warnings
                warnings.warn(
                    "lambda_rob > 0 but the model does not expose a 'rate' key "
                    "(likely TomatoClassifier). The robustness loss will be zero. "
                    "Set lambda_rob: 0.0 in the classifier config to suppress this warning.",
                    stacklevel=2,
                )
        loss, loss_dict = compute_losses(outputs, batch, cfg)
        loss.backward()
        grad_clip = cfg.get("optimizer", {}).get("grad_clip_norm", None)
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
        optimizer.step()
        for k, v in loss_dict.items():
            accum.setdefault(k, []).append(float(v))
        pbar.set_postfix(loss=loss_dict.get("loss_total", 0.0))
    return {k: float(np.mean(v)) for k, v in accum.items()}


def train(cfg: dict, args: argparse.Namespace) -> None:
    set_seed(int(cfg.get("runtime", {}).get("seed", 2026)))
    device = get_device(cfg)
    run_dir = prepare_run_dir(cfg, args.config, args.run_dir)

    train_loader, val_loader, test_loader, label_to_idx = build_dataloaders(cfg)
    save_label_map(label_to_idx, run_dir / "label_map.json")
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}

    channel = build_channel(cfg)
    model = build_model(cfg, num_classes=len(label_to_idx), channel=channel).to(device)
    optimizer = build_optimizer(cfg, model)

    start_epoch = 1
    best_metric = -1.0
    if args.checkpoint is not None:
        ckpt = load_checkpoint(args.checkpoint, model, optimizer, map_location=device)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_metric = float(ckpt.get("best_metric", -1.0))

    epochs = int(cfg.get("runtime", {}).get("epochs", 30))
    metric_name = str(cfg.get("runtime", {}).get("selection_metric", "macro_f1"))
    for epoch in range(start_epoch, epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, cfg, device)
        val_metrics = evaluate(model, val_loader, cfg, device)
        row = {"epoch": epoch}
        row.update({f"train_{k}": v for k, v in train_metrics.items()})
        row.update({f"val_{k}": v for k, v in val_metrics.items()})
        append_log(run_dir / "train_log.csv", row)

        current = float(val_metrics.get(metric_name, val_metrics.get("macro_f1", 0.0)))
        save_checkpoint(run_dir / "last.pt", model, optimizer, epoch, max(best_metric, current), cfg, label_to_idx)
        if current > best_metric:
            best_metric = current
            save_checkpoint(run_dir / "best.pt", model, optimizer, epoch, best_metric, cfg, label_to_idx)
        print(f"epoch={epoch:03d} val_accuracy={val_metrics.get('accuracy', 0):.4f} val_macro_f1={val_metrics.get('macro_f1', 0):.4f} best={best_metric:.4f}")

    # Final test from best checkpoint.
    load_checkpoint(run_dir / "best.pt", model, optimizer=None, map_location=device)
    test_metrics = evaluate(model, test_loader, cfg, device)
    save_json(test_metrics, run_dir / "test_metrics.json")
    y_true, y_pred = collect_predictions(model, test_loader, device)
    save_confusion_matrix(y_true, y_pred, idx_to_label, run_dir / "confusion_matrix.png", run_dir / "confusion_matrix.json")
    if cfg.get("model", {}).get("type", "semcom") != "classifier":
        snr_points = cfg.get("eval", {}).get("snr_points", [-5, 0, 5, 10, 15, 20])
        rows = evaluate_snr_sweep(model, test_loader, cfg, device, snr_points=snr_points)
        write_csv_rows(rows, run_dir / "snr_sweep.csv")
        save_token_mask_visualization(model, test_loader, device, run_dir / "token_scores.png")
    print(json.dumps(test_metrics, indent=2))


def validate_or_test(cfg: dict, args: argparse.Namespace) -> None:
    if args.checkpoint is None:
        raise ValueError("--checkpoint is required for validate/test mode")
    set_seed(int(cfg.get("runtime", {}).get("seed", 2026)))
    device = get_device(cfg)
    run_dir = Path(args.run_dir or Path(args.checkpoint).parent)
    run_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader, label_to_idx = build_dataloaders(cfg)
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    channel = build_channel(cfg)
    model = build_model(cfg, num_classes=len(label_to_idx), channel=channel).to(device)
    load_checkpoint(args.checkpoint, model, optimizer=None, map_location=device)

    loader = val_loader if args.mode == "validate" else test_loader
    metrics = evaluate(model, loader, cfg, device)
    out_name = "val_metrics.json" if args.mode == "validate" else "test_metrics.json"
    save_json(metrics, run_dir / out_name)
    y_true, y_pred = collect_predictions(model, loader, device)
    save_confusion_matrix(y_true, y_pred, idx_to_label, run_dir / f"{args.mode}_confusion_matrix.png", run_dir / f"{args.mode}_confusion_matrix.json")
    if cfg.get("model", {}).get("type", "semcom") != "classifier":
        snr_points = cfg.get("eval", {}).get("snr_points", [-5, 0, 5, 10, 15, 20])
        rows = evaluate_snr_sweep(model, loader, cfg, device, snr_points=snr_points)
        write_csv_rows(rows, run_dir / f"{args.mode}_snr_sweep.csv")
        save_token_mask_visualization(model, loader, device, run_dir / f"{args.mode}_token_scores.png")
    print(json.dumps(metrics, indent=2))


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg.setdefault("runtime", {})["seed"] = int(args.seed)
    if args.mode == "train":
        train(cfg, args)
    else:
        validate_or_test(cfg, args)


if __name__ == "__main__":
    main()
