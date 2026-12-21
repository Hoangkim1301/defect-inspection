"""Supervised segmentation data: (image, binary mask) pairs with train/val/test splits.

Adapters:
- `mvtec_supervised`: anomalous test images of MVTec AD with their masks, split per defect type with a
  fixed seed (60/20/20). Handy because the data is already downloaded, but NOT comparable with the
  unsupervised protocol (the model sees labelled defects).
- `ksdd2`: KolektorSDD2 layout *as I remember it* -- `<root>/train/<id>.png` + `<id>_GT.png` and the same
  in `<root>/test`; **verify against the download and check its licence**. Train is split into train/val.
- `folder`: `<root>/images/<name>.<ext>` + `<root>/masks/<name>.png`, split by hash of the name.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from defect_inspection.data.mvtec import list_items as mvtec_list
from defect_inspection.data.transforms import load_image, load_mask

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass(frozen=True)
class SegItem:
    image: Path
    mask: Path | None
    defect_type: str = "defect"


def _split_names(items: list[SegItem], seed: int, fractions=(0.6, 0.2, 0.2)) -> dict[str, list[SegItem]]:
    """Stratified by defect_type, deterministic given seed."""
    rng = np.random.default_rng(seed)
    out: dict[str, list[SegItem]] = {"train": [], "val": [], "test": []}
    by_type: dict[str, list[SegItem]] = {}
    for it in items:
        by_type.setdefault(it.defect_type, []).append(it)
    for _, group in sorted(by_type.items()):
        group = sorted(group, key=lambda i: str(i.image))
        order = rng.permutation(len(group))
        n_tr = round(fractions[0] * len(group))
        n_va = round(fractions[1] * len(group))
        for rank, idx in enumerate(order):
            key = "train" if rank < n_tr else "val" if rank < n_tr + n_va else "test"
            out[key].append(group[idx])
    return out


def mvtec_supervised(root: str | Path, category: str, seed: int = 0) -> dict[str, list[SegItem]]:
    items = [SegItem(i.image, i.mask, i.defect_type) for i in mvtec_list(root, category, "test") if i.label == 1]
    return _split_names(items, seed)


def ksdd2(root: str | Path, seed: int = 0, val_fraction: float = 0.2) -> dict[str, list[SegItem]]:
    root = Path(root)

    def collect(split: str) -> list[SegItem]:
        d = root / split
        if not d.is_dir():
            raise FileNotFoundError(f"{d} not found; check the KolektorSDD2 layout")
        items = []
        for p in sorted(d.glob("*.png")):
            if p.stem.endswith("_GT"):
                continue
            gt = d / f"{p.stem}_GT.png"
            items.append(SegItem(p, gt if gt.exists() else None))
        return items

    train_all = collect("train")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(train_all))
    n_val = round(val_fraction * len(train_all))
    return {
        "train": [train_all[i] for i in order[n_val:]],
        "val": [train_all[i] for i in order[:n_val]],
        "test": collect("test"),
    }


def folder(root: str | Path, seed: int = 0) -> dict[str, list[SegItem]]:
    root = Path(root)
    items = []
    for p in sorted((root / "images").iterdir()):
        if p.suffix.lower() in IMG_EXT:
            m = root / "masks" / f"{p.stem}.png"
            items.append(SegItem(p, m if m.exists() else None))
    rng = np.random.default_rng(seed)
    out: dict[str, list[SegItem]] = {"train": [], "val": [], "test": []}
    for it in items:
        h = int(hashlib.sha1(it.image.stem.encode()).hexdigest(), 16) % 10
        out["train" if h < 6 else "val" if h < 8 else "test"].append(it)
    del rng
    return out


def get_split(name: str, root: str | Path, seed: int = 0, category: str | None = None):
    if name == "mvtec_supervised":
        return mvtec_supervised(root, category or "bottle", seed)
    if name == "ksdd2":
        return ksdd2(root, seed)
    if name == "folder":
        return folder(root, seed)
    raise ValueError(f"unknown segmentation dataset {name!r}")


def load_items(items: list[SegItem], image_size: int, resize_mode: str = "letterbox") -> tuple[np.ndarray, np.ndarray]:
    """Square `image_size` inputs; returns images (N,3,S,S) float32 and masks (N,S,S) uint8."""
    x = np.stack([load_image(i.image, image_size, image_size, resize_mode) for i in items])
    m = np.stack([load_mask(i.mask, image_size, image_size, resize_mode) for i in items])
    return x, m
