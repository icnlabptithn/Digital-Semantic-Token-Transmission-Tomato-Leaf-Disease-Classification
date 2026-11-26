"""Dataset and dataloader utilities for tomato-leaf image classification.

The dataset contract follows the project plan:
    sample = {
        "image": Tensor[C,H,W],
        "label": LongTensor scalar,
        "source": str,
        "path": str,
    }
"""

from __future__ import annotations

import io
import json
import random
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import pandas as pd
import torch
import numpy as np
from PIL import Image, UnidentifiedImageError, ImageOps, ImageEnhance
from torch.utils.data import Dataset, DataLoader


def _seed_worker(worker_id: int) -> None:
    """Module-level so it is picklable under Python 3.14 spawn on Windows."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

try:
    from torchvision import transforms
except Exception as exc:  # pragma: no cover
    transforms = None
    _TORCHVISION_IMPORT_ERROR = exc
else:
    _TORCHVISION_IMPORT_ERROR = None


class _FallbackTransform:
    def __init__(self, image_size: int = 224, augment: bool = False) -> None:
        self.image_size = int(image_size)
        self.augment = bool(augment)
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __call__(self, img: Image.Image) -> torch.Tensor:
        img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        if self.augment:
            if torch.rand(()) < 0.5:
                img = ImageOps.mirror(img)
            if torch.rand(()) < 0.2:
                img = ImageOps.flip(img)
            angle = float(torch.empty(1).uniform_(-15.0, 15.0).item())
            img = img.rotate(angle)
            brightness = float(torch.empty(1).uniform_(0.85, 1.15).item())
            contrast = float(torch.empty(1).uniform_(0.85, 1.15).item())
            saturation = float(torch.empty(1).uniform_(0.90, 1.10).item())
            img = ImageEnhance.Brightness(img).enhance(brightness)
            img = ImageEnhance.Contrast(img).enhance(contrast)
            img = ImageEnhance.Color(img).enhance(saturation)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        return (x - self.mean) / self.std


class TomatoLeafDataset(Dataset):
    def __init__(
        self,
        csv_path: str | Path,
        root_dir: str | Path = ".",
        split: Optional[str] = None,
        label_to_idx: Optional[Dict[str, int]] = None,
        image_size: int = 224,
        augment: bool = False,
        strict: bool = True,
        codec_aug: Optional[dict] = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.root_dir = Path(root_dir)
        self.image_size = int(image_size)
        self.augment = bool(augment)
        self.strict = bool(strict)

        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {self.csv_path}")

        df = pd.read_csv(self.csv_path)
        required = {"image_path", "label"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"{self.csv_path} is missing required columns: {sorted(missing)}")
        if split is not None and "split" in df.columns:
            df = df[df["split"].astype(str) == split].copy()
        if "source" not in df.columns:
            df["source"] = "unknown"
        df["label"] = df["label"].astype(str)
        if len(df) == 0:
            raise ValueError(f"No samples found in {self.csv_path} for split={split}")

        if label_to_idx is None:
            labels = sorted(df["label"].unique().tolist())
            self.label_to_idx = {label: idx for idx, label in enumerate(labels)}
        else:
            self.label_to_idx = dict(label_to_idx)
            unknown = sorted(set(df["label"].unique()) - set(self.label_to_idx.keys()))
            if unknown:
                raise ValueError(f"Unknown labels in {self.csv_path}: {unknown}")
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
        self.df = df.reset_index(drop=True)
        self.transform = build_transforms(image_size=image_size, augment=augment,
                                          codec_aug=codec_aug)

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_path(self, image_path: str) -> Path:
        path = Path(image_path)
        if path.is_absolute():
            return path
        return self.root_dir / path

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.df.iloc[idx]
        path = self._resolve_path(str(row["image_path"]))
        try:
            with Image.open(path) as img:
                img = img.convert("RGB")
                image = self.transform(img)
        except (FileNotFoundError, UnidentifiedImageError, OSError) as exc:
            if self.strict:
                raise RuntimeError(f"Failed to load image: {path}") from exc
            image = torch.zeros(3, self.image_size, self.image_size)
        label_name = str(row["label"])
        label = self.label_to_idx[label_name]
        return {
            "image": image,
            "label": torch.tensor(label, dtype=torch.long),
            "source": str(row.get("source", "unknown")),
            "path": str(path),
            "label_name": label_name,
        }

    def class_counts(self) -> pd.Series:
        return self.df["label"].value_counts().sort_index()

    def source_counts(self) -> pd.Series:
        return self.df["source"].value_counts().sort_index()


class RandomCodecDegradation:
    """Downscale to a random resolution, JPEG-compress, and scale back up.

    The receiver of a conventional image pipeline never sees sharp full-resolution
    frames -- it sees whatever survived compression and the channel. A classifier
    trained only on clean images is therefore evaluated off its training
    distribution, which understates the conventional baseline for a reason that
    has nothing to do with communication. Applying the same degradation during
    training removes that handicap.
    """

    def __init__(self, image_size: int, resolutions: Sequence[int], qualities: Sequence[int],
                 p: float = 0.8) -> None:
        self.image_size = int(image_size)
        self.resolutions = list(resolutions)
        self.qualities = list(qualities)
        self.p = float(p)

    def __call__(self, img):
        if random.random() > self.p:
            return img
        res = random.choice(self.resolutions)
        quality = random.choice(self.qualities)
        buf = io.BytesIO()
        img.resize((res, res), Image.BILINEAR).save(
            buf, format="JPEG", quality=quality, optimize=False
        )
        buf.seek(0)
        out = Image.open(buf).convert("RGB")
        return out.resize((self.image_size, self.image_size), Image.BILINEAR)


def build_transforms(image_size: int = 224, augment: bool = False,
                     codec_aug: Optional[dict] = None):
    if transforms is None:
        return _FallbackTransform(image_size=image_size, augment=augment)
    if augment:
        stages = [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.03),
        ]
        if codec_aug and codec_aug.get("enabled", False):
            stages.append(RandomCodecDegradation(
                image_size=image_size,
                resolutions=codec_aug.get("resolutions", [8, 16, 32, 64, 112, 224]),
                qualities=codec_aug.get("qualities", [1, 10, 25, 50, 75, 95]),
                p=float(codec_aug.get("p", 0.8)),
            ))
        stages += [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
        return transforms.Compose(stages)
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def _dataset_cfg(cfg: dict) -> dict:
    return cfg.get("data", cfg)


def build_dataloaders(cfg: dict) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, int]]:
    data_cfg = _dataset_cfg(cfg)
    root_dir = data_cfg.get("root_dir", ".")
    image_size = int(data_cfg.get("image_size", 224))
    batch_size = int(data_cfg.get("batch_size", 32))
    num_workers = int(data_cfg.get("num_workers", 4))
    strict = bool(data_cfg.get("strict", True))

    train_set = TomatoLeafDataset(
        csv_path=data_cfg.get("train_csv", "data/tomato/train.csv"),
        root_dir=root_dir,
        split=None,
        label_to_idx=None,
        image_size=image_size,
        augment=bool(data_cfg.get("augment_train", True)),
        strict=strict,
        codec_aug=data_cfg.get("codec_aug"),
    )
    label_to_idx = train_set.label_to_idx
    val_set = TomatoLeafDataset(
        csv_path=data_cfg.get("val_csv", "data/tomato/val.csv"),
        root_dir=root_dir,
        split=None,
        label_to_idx=label_to_idx,
        image_size=image_size,
        augment=False,
        strict=strict,
    )
    test_set = TomatoLeafDataset(
        csv_path=data_cfg.get("test_csv", "data/tomato/test.csv"),
        root_dir=root_dir,
        split=None,
        label_to_idx=label_to_idx,
        image_size=image_size,
        augment=False,
        strict=strict,
    )

    seed = int(cfg.get("runtime", {}).get("seed", 2026))

    generator = torch.Generator()
    generator.manual_seed(seed)

    # Worker fetches occasionally deadlock when two training processes spawn the
    # test loader's workers at the same moment; a run then hangs forever instead of
    # failing. A timeout turns that into an exception the runner can retry. It does
    # not touch the generator, so runs stay bit-for-bit reproducible.
    worker_timeout = float(data_cfg.get("worker_timeout_s", 300.0)) if num_workers > 0 else 0.0

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        # Keep worker processes alive between epochs to avoid per-epoch
        # spawn/join overhead when num_workers > 0.
        persistent_workers=(num_workers > 0),
        worker_init_fn=_seed_worker,
        generator=generator,
        timeout=worker_timeout,
    )
    train_loader = DataLoader(
        train_set,
        shuffle=True,
        drop_last=bool(data_cfg.get("drop_last", False)),
        **loader_kwargs,
    )
    # All three loaders must keep the same worker settings. They share one
    # generator, and every DataLoader with num_workers > 0 draws a base seed from
    # it when it builds an iterator -- even with shuffle=False. Changing the worker
    # count on val/test therefore shifts the train loader's shuffling in later
    # epochs and silently changes the whole run.
    val_loader = DataLoader(val_set, shuffle=False, drop_last=False, **loader_kwargs)
    test_loader = DataLoader(test_set, shuffle=False, drop_last=False, **loader_kwargs)
    return train_loader, val_loader, test_loader, label_to_idx


def save_label_map(label_to_idx: Dict[str, int], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(label_to_idx, f, indent=2, ensure_ascii=False)


def load_label_map(path: str | Path) -> Dict[str, int]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
