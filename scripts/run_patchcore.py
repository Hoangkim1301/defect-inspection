"""Run PatchCore on MVTec AD categories and write results json + markdown table.

    python scripts/run_patchcore.py configs/patchcore_mvtec.yaml --categories bottle --out reports/week1
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from defect_inspection.data.mvtec import CATEGORIES, list_items, load_image, load_mask
from defect_inspection.eval.metrics import image_auroc, pixel_auroc, pro_score
from defect_inspection.eval.report import results_table


def load_split(root, cat, split, size, crop):
    items = list_items(root, cat, split)
    x = np.stack([load_image(i.image, size, crop) for i in items])
    m = np.stack([load_mask(i.mask, size, crop, None) for i in items])
    return items, x, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--categories", nargs="*", default=None, help="default: category in config; 'all' = 15")
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", default="reports/week1")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    ds, mc = cfg["dataset"], cfg["model"]
    cats = a.categories or [ds["category"]]
    if cats == ["all"]:
        cats = CATEGORIES
    root = a.root or ds["root"]

    from defect_inspection.models.patchcore import PatchCore  # needs torch

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for cat in cats:
        t0 = time.time()
        _, xtr, _ = load_split(root, cat, "train", ds["image_size"], ds["crop_size"])
        items, xte, mte = load_split(root, cat, "test", ds["image_size"], ds["crop_size"])
        model = PatchCore(device=a.device, coreset_ratio=mc["coreset_ratio"])
        model.fit(xtr)
        scores, maps = model.predict(xte)
        labels = np.array([i.label for i in items])
        results[cat] = {
            "image_auroc": image_auroc(labels, scores),
            "pixel_auroc": pixel_auroc(mte, maps),
            "pro": pro_score(mte, maps),
            "seconds": round(time.time() - t0, 1),
        }
        print(cat, results[cat], flush=True)
        (out / "results.json").write_text(json.dumps(results, indent=2))
    (out / "results.md").write_text(results_table(results) + "\n")
    print(results_table(results))


if __name__ == "__main__":
    main()
