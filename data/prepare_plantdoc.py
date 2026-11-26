#!/usr/bin/env python3
"""Rebuild the 2843 tomato leaf crops from the public PlantDoc object-detection release.

Every crop in data/tomato/crops_manifest.csv is one bounding box of PlantDoc:
`<set>_<row>.jpg` is data row <row> (0-based) of <set>_labels.csv. The crop is
cut with Pillow and stored as JPEG quality 95; the SHA-256 of its decoded RGB
pixels is then compared with the image used in the paper. A few PlantDoc file
names differ only in letter case, so a case-sensitive file system is required
(Linux; on Windows or macOS use a case-sensitive folder or WSL). The manifest
column source_image names the file that was actually used.

    git clone https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset
    git -C PlantDoc-Object-Detection-Dataset checkout 4730a233a555b30ee98e0879c63ad25d82407455
    python data/prepare_plantdoc.py --plantdoc PlantDoc-Object-Detection-Dataset

Use Pillow 12.2.0 (see requirements.txt): other libjpeg-turbo builds decode JPEG
slightly differently, so the checksums may not match.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import sys
from pathlib import Path
from urllib.parse import unquote

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
BOX = ("xmin", "ymin", "xmax", "ymax")


def find_source(folder: Path, name: str) -> Path:
    for candidate in (folder / name, folder / unquote(name)):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(folder / name)


def crop_bytes(source: Path, box) -> bytes:
    img = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    x0, y0, x1, y1 = box
    img = img.crop((x0, y0, min(x1, img.width), min(y1, img.height)))   # clip to the image
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=95)
    return buf.getvalue()


def pixel_hash(data: bytes) -> str:
    if not data:
        return ""
    return hashlib.sha256(Image.open(io.BytesIO(data)).convert("RGB").tobytes()).hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plantdoc", required=True, type=Path, help="clone of PlantDoc-Object-Detection-Dataset")
    p.add_argument("--manifest", type=Path, default=ROOT / "data/tomato/crops_manifest.csv")
    p.add_argument("--out", type=Path, default=ROOT, help="image_path values are relative to this folder")
    p.add_argument("--verify-only", action="store_true", help="only check the checksums of existing crops")
    a = p.parse_args()

    labels = {s: list(csv.DictReader(open(a.plantdoc / f"{s}_labels.csv", encoding="utf-8", errors="replace")))
              for s in ("train", "test")}
    rows = list(csv.DictReader(open(a.manifest, encoding="utf-8")))
    bad, missing = [], []
    for i, r in enumerate(rows, 1):
        target = a.out / r["image_path"]
        if a.verify_only:
            data = target.read_bytes() if target.is_file() else b""
        else:
            ann = labels[r["plantdoc_set"]][int(r["row"])]
            assert ann["filename"].lower() == r["source_image"].lower() and ann["class"] == r["label"], f"label file changed: {r}"
            try:
                data = crop_bytes(find_source(a.plantdoc / r["plantdoc_set"].upper(), r["source_image"]),
                                  [int(ann[k]) for k in BOX])
            except FileNotFoundError as e:
                missing.append(str(e))
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        if pixel_hash(data) != r["pixel_sha256"]:
            bad.append(r["image_path"])
        if i % 500 == 0:
            print(f"{i}/{len(rows)}", flush=True)
    print(f"{len(rows) - len(bad) - len(missing)}/{len(rows)} crops match the paper; "
          f"{len(bad)} differ; {len(missing)} source images missing")
    for x in (bad + missing)[:20]:
        print("  ", x)
    return 1 if bad or missing else 0


if __name__ == "__main__":
    sys.exit(main())
