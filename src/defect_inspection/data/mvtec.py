"""MVTec AD loader (listing is torch-free; tensors are built only when a sample is read).

Expected layout (as in the official archive):
    root/<category>/train/good/*.png
    root/<category>/test/<defect_type>/*.png      (defect_type == "good" for normal)
    root/<category>/ground_truth/<defect_type>/<name>_mask.png
MVTec AD is CC BY-NC-SA 4.0 (non-commercial). Download it yourself and accept the terms.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class Item:
    image: Path
    mask: Path | None  # None for normal images
    label: int  # 1 = anomalous
    defect_type: str


def list_items(root: str | Path, category: str, split: str) -> list[Item]:
    base = Path(root) / category
    if not (base / split).is_dir():
        raise FileNotFoundError(f"{base / split} not found; check dataset.root and category")
    items: list[Item] = []
    for d in sorted(p for p in (base / split).iterdir() if p.is_dir()):
        for img in sorted(d.glob("*.png")):
            if d.name == "good":
                items.append(Item(img, None, 0, "good"))
            else:
                mask = base / "ground_truth" / d.name / f"{img.stem}_mask.png"
                if not mask.exists():
                    raise FileNotFoundError(f"missing mask for {img}: {mask}")
                items.append(Item(img, mask, 1, d.name))
    if not items:
        raise FileNotFoundError(f"no images under {base / split}")
    return items


def load_image(path: Path, image_size: int, crop_size: int) -> np.ndarray:
    """Resize (short side -> image_size), center crop, ImageNet normalise. Returns CHW float32."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = image_size / min(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    return _normalise(_center_crop(np.asarray(im), crop_size))


def load_mask(path: Path | None, image_size: int, crop_size: int, shape_hw: tuple[int, int]) -> np.ndarray:
    """Binary mask with the same resize/crop as the image. None -> zeros of crop size."""
    if path is None:
        return np.zeros((crop_size, crop_size), dtype=np.uint8)
    im = Image.open(path).convert("L")
    w, h = im.size
    s = image_size / min(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.NEAREST)
    return (_center_crop(np.asarray(im), crop_size) > 0).astype(np.uint8)


def _center_crop(a: np.ndarray, size: int) -> np.ndarray:
    h, w = a.shape[:2]
    top, left = max(0, (h - size) // 2), max(0, (w - size) // 2)
    return a[top : top + size, left : left + size]


def _normalise(rgb_uint8: np.ndarray) -> np.ndarray:
    x = rgb_uint8.astype(np.float32) / 255.0
    return ((x - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1).copy()
