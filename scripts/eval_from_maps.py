"""Recompute metrics from saved `<cat>_maps.npz` files (no model, no torch needed).

    python scripts/eval_from_maps.py outputs/all
"""
import argparse
import json
from pathlib import Path

import numpy as np

from defect_inspection.eval.metrics import image_auroc, pixel_auroc, pro_score
from defect_inspection.eval.report import results_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--n-thresholds", type=int, default=200)
    a = ap.parse_args()
    results = {}
    for f in sorted(Path(a.out_dir).glob("*_maps.npz")):
        d = np.load(f)
        results[f.name.removesuffix("_maps.npz")] = {
            "image_auroc": image_auroc(d["labels"], d["scores"]),
            "pixel_auroc": pixel_auroc(d["masks"], d["maps"]),
            "pro": pro_score(d["masks"], d["maps"], n_thresholds=a.n_thresholds),
        }
    print(results_table(results))
    (Path(a.out_dir) / "results_recomputed.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
