"""Dataset name -> (categories, list_items)."""
from __future__ import annotations

from defect_inspection.data import mvtec, visa

DATASETS = {"mvtec_ad": mvtec, "visa": visa}


def get_dataset(name: str):
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; available: {sorted(DATASETS)}")
    return DATASETS[name]
