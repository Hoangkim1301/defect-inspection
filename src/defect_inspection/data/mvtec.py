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

from defect_inspection.data.transforms import (  # noqa: F401  (re-exported for callers)
    IMAGENET_MEAN,
    IMAGENET_STD,
    load_image,
    load_mask,
)

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]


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
