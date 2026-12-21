"""VisA loader (official one-class split).

Layout assumed (from the VisA release; **verify against your download**):
    root/split_csv/1cls.csv            columns: object, split, label, image, mask
    root/<object>/Data/Images/{Normal,Anomaly}/<name>.JPG
    root/<object>/Data/Masks/Anomaly/<name>.png
`image` and `mask` in the CSV are paths relative to `root`; `label` is "normal" or "anomaly";
`split` is "train" or "test". Licence believed CC BY 4.0 -- verify before use.
"""
from __future__ import annotations

import csv
from pathlib import Path

from defect_inspection.data.mvtec import Item

CATEGORIES = [
    "candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2",
    "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
]
SPLIT_CSV = Path("split_csv") / "1cls.csv"


def list_items(root: str | Path, category: str, split: str, split_csv: str | Path | None = None) -> list[Item]:
    root = Path(root)
    csv_path = Path(split_csv) if split_csv else root / SPLIT_CSV
    if not csv_path.is_file():
        raise FileNotFoundError(f"VisA split file not found: {csv_path}")
    items: list[Item] = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row["object"] != category or row["split"] != split:
                continue
            anomalous = row["label"].strip().lower() == "anomaly"
            image = root / row["image"]
            mask = root / row["mask"] if anomalous and row.get("mask") else None
            if anomalous and mask is None:
                raise ValueError(f"anomalous VisA row without mask: {row['image']}")
            items.append(Item(image, mask, int(anomalous), "anomaly" if anomalous else "good"))
    if not items:
        raise FileNotFoundError(f"no VisA items for {category}/{split} in {csv_path}")
    return sorted(items, key=lambda i: str(i.image))
