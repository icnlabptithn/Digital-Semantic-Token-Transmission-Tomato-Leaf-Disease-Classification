#!/usr/bin/env python3
"""E2 — matched-resource conventional digital image baseline.

Conventional chain, end to end:

    image -> JPEG (resolution and quality) -> repetition coding -> QPSK
          -> AWGN or compact TDL channel -> demodulation -> repetition decoding
          -> JPEG decode -> the same MobileNetV3-Small classifier

Resource matching is on **channel symbols per image**,
not on nominal compression quality. Within a symbol budget the baseline is free
to trade resolution, JPEG quality and repetition factor against each other.

The operating point is chosen **per (budget, SNR) on the actual channel**, not on
a clean channel: the configuration that looks best without noise is not the one
that survives fading, and picking it would understate the baseline. A real
adaptive transmitter knows its SNR -- the semantic gate is given the same
information -- so letting the conventional system adapt too keeps the comparison
fair, and makes it as strong as it can be.

Two accountings are reported because JPEG's fixed ~2.3 kbit of headers and tables
dominates every low-rate point:

    scan  entropy-coded data only, receiver holds the tables (optimistic bound)
    full  the complete self-contained JPEG file (realistic)

A frame whose data does not survive the channel cannot be decoded at all. Those
frames fall back to the training-set majority class -- the best a receiver can do
with no image -- and the failure rate is reported alongside accuracy.

Usage:
    python scripts/run_e2_baseline.py \
        --classifier-ckpt runs/e2/E2_classifier/seed_2026/best.pt \
        --accounting scan --config-cache runs/e2/_operating_points.json \
        --out runs/e2/_sweep/scan_seed2026.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from channels import build_channel                        # noqa: E402
from digital.coding import repetition_decode, repetition_encode  # noqa: E402
from digital.modem import bits_per_symbol, demodulate, modulate  # noqa: E402
from models.vision_semcom import build_model              # noqa: E402

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# Channel symbols per image. The semantic system operates at 96, so it sits
# exactly on the grid and each step doubles -- readable on a log axis.
BUDGETS_DEFAULT = [96, 192, 384, 768, 1536, 3072, 6144]
RESOLUTIONS_DEFAULT = [8, 16, 32, 64, 112, 224]
QUALITIES_DEFAULT = [1, 10, 25, 50, 75, 95]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Conventional digital image baseline sweep")
    p.add_argument("--classifier-ckpt", required=True)
    p.add_argument("--config", default="configs/e2/E2_classifier.yaml")
    p.add_argument("--channel-config", default="configs/e1/E1_A4_gate_csi.yaml")
    p.add_argument("--budgets", type=int, nargs="+", default=BUDGETS_DEFAULT)
    p.add_argument("--resolutions", type=int, nargs="+", default=RESOLUTIONS_DEFAULT)
    p.add_argument("--qualities", type=int, nargs="+", default=QUALITIES_DEFAULT)
    p.add_argument("--repetitions", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--accounting", choices=["full", "scan"], default="scan")
    p.add_argument("--snr-points", type=float, nargs="+", default=[-5, 0, 5, 10, 15, 20])
    p.add_argument("--modulation", default="qpsk")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--limit", type=int, default=None, help="Use only the first N test images")
    p.add_argument("--select-subset", type=int, default=128,
                   help="Images used when searching for the operating point")
    p.add_argument("--config-cache", default=None,
                   help="JSON of the chosen (resolution, quality, repetition) per "
                        "(accounting, budget, SNR). Written if absent, reused if present, so "
                        "the operating point is a design choice held fixed across seeds.")
    p.add_argument("--guard-symbols", type=int, default=0,
                   help="zero-valued guard symbols appended to every frame and counted in the "
                        "budget (9 = L-1 for TDL-C at DS=100 ns); removes the frame-end "
                        "truncation loss of the released channel model")
    p.add_argument("--out", required=True)
    return p.parse_args()


# ── data ──────────────────────────────────────────────────────────────────────

def load_test_set(cfg: dict, limit: Optional[int]) -> Tuple[List[Image.Image], List[str]]:
    data_cfg = cfg.get("data", {})
    root = Path(data_cfg.get("root_dir", "."))
    rows = list(csv.DictReader(open(root / data_cfg["test_csv"], encoding="utf-8")))
    if limit:
        rows = rows[:limit]
    images, labels = [], []
    for r in rows:
        path = Path(r["image_path"].replace(chr(92), "/"))
        if not path.is_absolute():
            path = root / path
        images.append(Image.open(path).convert("RGB"))
        labels.append(r["label"])
    return images, labels


# ── source coding ─────────────────────────────────────────────────────────────

def jpeg_encode(img: Image.Image, resolution: int, quality: int) -> bytes:
    # optimize=False keeps the standard Huffman tables. With optimize=True PIL
    # derives per-image tables, so the header differs from image to image and the
    # shared-table assumption behind 'scan' accounting silently breaks: splicing
    # one image's header onto another's scan still decodes, but yields garbage.
    buf = io.BytesIO()
    img.resize((resolution, resolution), Image.BILINEAR).save(
        buf, format="JPEG", quality=quality, optimize=False
    )
    return buf.getvalue()


def split_jpeg(data: bytes) -> Tuple[bytes, bytes]:
    """Split into (header, entropy-coded scan) at the SOS marker."""
    i = data.find(b"\xff\xda")
    if i < 0:
        return b"", data
    seg_len = int.from_bytes(data[i + 2:i + 4], "big")
    cut = i + 2 + seg_len
    return data[:cut], data[cut:]


def decode_image(payload: bytes, header: bytes, out_size: int) -> Optional[Image.Image]:
    try:
        img = Image.open(io.BytesIO(header + payload))
        img.load()
        return img.convert("RGB").resize((out_size, out_size), Image.BILINEAR)
    except Exception:
        return None


# ── channel ───────────────────────────────────────────────────────────────────

def bytes_to_bits(data: bytes, device: torch.device) -> torch.Tensor:
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    return torch.from_numpy(bits.copy()).float().unsqueeze(0).to(device)


def bits_to_bytes(bits: torch.Tensor) -> bytes:
    arr = bits.squeeze(0).round().clamp(0, 1).to(torch.uint8).cpu().numpy()
    return np.packbits(arr[: (len(arr) // 8) * 8]).tobytes()


def transmit(data: bytes, channel, snr_db: float, modulation: str, rho: int,
             device: torch.device, guard: int = 0) -> Tuple[bytes, int]:
    bits = bytes_to_bits(data, device)
    coded = repetition_encode(bits, rho)
    m = bits_per_symbol(modulation)
    n_sym = math.ceil(coded.shape[1] / m)
    pad = n_sym * m - coded.shape[1]
    if pad:
        coded = torch.cat([coded, torch.zeros(1, pad, device=device)], dim=1)
    sym = modulate(coded, modulation)
    if guard:
        sym = torch.cat([sym, torch.zeros(1, guard, dtype=sym.dtype, device=device)], dim=1)
    noisy, _ = channel(sym, snr_db)
    if guard:
        noisy = noisy[:, :-guard]
    rx = demodulate(noisy, modulation)[:, : bits.shape[1] * rho]
    return bits_to_bytes(repetition_decode(rx, rho)), n_sym + guard


# ── classification ────────────────────────────────────────────────────────────

@torch.no_grad()
def classify(model, images: Sequence[Optional[Image.Image]], fallback: int,
             device: torch.device, batch_size: int = 64) -> np.ndarray:
    preds = np.full(len(images), fallback, dtype=np.int64)
    idx = [i for i, im in enumerate(images) if im is not None]
    for start in range(0, len(idx), batch_size):
        chunk = idx[start:start + batch_size]
        batch = torch.stack([
            torch.from_numpy(np.asarray(images[i], dtype=np.float32) / 255.0).permute(2, 0, 1)
            for i in chunk
        ]).to(device)
        batch = (batch - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
        preds[chunk] = model(batch)["logits"].argmax(dim=1).cpu().numpy()
    return preds


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f1s))


# ── sweep ─────────────────────────────────────────────────────────────────────

def run_over_channel(payloads: Sequence[bytes], header: bytes, rho: int, snr: float,
                     channel, model, fallback: int, image_size: int, args,
                     device: torch.device) -> Tuple[np.ndarray, float, float]:
    received, syms = [], []
    for payload in payloads:
        rx, n_sym = transmit(payload, channel, snr, args.modulation, rho, device,
                             guard=args.guard_symbols)
        received.append(rx)
        syms.append(n_sym)
    decoded = [decode_image(r, header, image_size) for r in received]
    fail = sum(1 for d in decoded if d is None) / len(decoded)
    return classify(model, decoded, fallback, device), fail, float(np.mean(syms))


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    ch_cfg = yaml.safe_load(open(args.channel_config, encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_size = int(cfg["data"].get("image_size", 224))

    ckpt = torch.load(args.classifier_ckpt, map_location="cpu")
    label_to_idx = ckpt.get("label_to_idx") or json.loads(
        (Path(args.classifier_ckpt).parent / "label_map.json").read_text(encoding="utf-8"))
    n_classes = len(label_to_idx)

    model = build_model(cfg, num_classes=n_classes, channel=None).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    channel = build_channel(ch_cfg).to(device)
    images, label_names = load_test_set(cfg, args.limit)
    y_true = np.array([label_to_idx[l] for l in label_names])
    fallback = Counter(y_true.tolist()).most_common(1)[0][0]

    print(f"{len(images)} test images | {n_classes} classes | device {device}")
    print(f"channel {ch_cfg.get('channel', {}).get('type')} "
          f"{ch_cfg.get('channel', {}).get('profile', '')} | {args.modulation} | "
          f"accounting={args.accounting} | rho in {args.repetitions}\n")

    # Pre-encode every candidate configuration once.
    m_bits = bits_per_symbol(args.modulation)
    grid: Dict[Tuple[int, int], Dict[str, object]] = {}
    for res in args.resolutions:
        for q in args.qualities:
            encoded = [jpeg_encode(im, res, q) for im in images]
            if args.accounting == "scan":
                heads_scans = [split_jpeg(d) for d in encoded]
                header = heads_scans[0][0]
                if any(h != header for h, _ in heads_scans):
                    raise SystemExit(
                        f"headers differ across images at {res}x{res} q{q}; the shared-table "
                        f"assumption behind 'scan' accounting does not hold")
                payloads = [s for _, s in heads_scans]
            else:
                header, payloads = b"", encoded
            grid[(res, q)] = {
                "header": header, "payloads": payloads,
                "worst_bits": max(len(p) for p in payloads) * 8,
                "mean_bits": float(np.mean([len(p) * 8 for p in payloads])),
            }

    cache_path = Path(args.config_cache) if args.config_cache else None
    cache: Dict[str, Dict[str, object]] = {}
    if cache_path and cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"reusing operating points from {cache_path}\n")

    sel = list(range(min(args.select_subset, len(images))))
    y_sel = y_true[sel]
    rows: List[Dict[str, object]] = []

    for budget in args.budgets:
        for snr in args.snr_points:
            key = f"{args.accounting}:{budget}:{snr:g}"
            chosen = cache.get(key)

            if chosen is None:
                # Search on the actual channel: the configuration that wins without
                # noise is not the one that survives it.
                best = None
                for (res, q), g in grid.items():
                    rho = next((r for r in sorted(args.repetitions, reverse=True)
                                if math.ceil(g["worst_bits"] * r / m_bits) + args.guard_symbols <= budget), None)
                    if rho is None:
                        continue
                    preds, _, _ = run_over_channel(
                        [g["payloads"][i] for i in sel], g["header"], rho, float(snr),
                        channel, model, fallback, image_size, args, device)
                    acc = float((preds == y_sel).mean())
                    if best is None or acc > best[0]:
                        best = (acc, res, q, rho)
                if best is None:
                    print(f"budget {budget:5d} sym, SNR {snr:5.1f}: nothing fits")
                    rows.append({
                        "accounting": args.accounting, "symbol_budget": budget, "snr_db": snr,
                        "resolution": "", "quality": "", "repetition": "", "accuracy": "",
                        "macro_f1": "", "channel_symbols": "", "mean_source_bits": "",
                        "decode_failure_rate": 1.0, "feasible": False,
                    })
                    cache[key] = {"feasible": False}
                    continue
                _, res, q, rho = best
                chosen = {"resolution": res, "quality": q, "repetition": rho, "feasible": True}
                cache[key] = chosen

            if not chosen.get("feasible", True):
                rows.append({
                    "accounting": args.accounting, "symbol_budget": budget, "snr_db": snr,
                    "resolution": "", "quality": "", "repetition": "", "accuracy": "",
                    "macro_f1": "", "channel_symbols": "", "mean_source_bits": "",
                    "decode_failure_rate": 1.0, "feasible": False,
                })
                continue

            res, q, rho = chosen["resolution"], chosen["quality"], chosen["repetition"]
            g = grid[(res, q)]
            preds, fail, mean_sym = run_over_channel(
                g["payloads"], g["header"], rho, float(snr),
                channel, model, fallback, image_size, args, device)
            acc = float((preds == y_true).mean())
            rows.append({
                "accounting": args.accounting, "symbol_budget": budget, "snr_db": snr,
                "resolution": res, "quality": q, "repetition": rho,
                "accuracy": round(acc, 6),
                "macro_f1": round(macro_f1(y_true, preds, n_classes), 6),
                "channel_symbols": round(mean_sym, 2),
                "mean_source_bits": round(float(g["mean_bits"]), 1),
                "decode_failure_rate": round(fail, 4),
                "feasible": True,
            })
            print(f"budget {budget:5d} sym, SNR {snr:5.1f} dB: {res}x{res} q{q} rho={rho} "
                  f"-> acc {acc:.4f}  decode-fail {fail:6.2%}  N_sym {mean_sym:.0f}")

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
