"""Compare PRO implementations on saved `<cat>_maps.npz` files.

    python scripts/check_pro.py outputs/mvtec_ad/patchcore --categories bottle tile wood

Columns: own (200 thr), own (1000 thr), histogram (5000 bins), and anomalib AUPRO if importable.
The anomalib column is skipped (not computed) when anomalib is not installed.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from defect_inspection.eval.metrics import pro_score, pro_score_hist


def anomalib_pro(masks, maps):
    try:
        import torch
        from anomalib.metrics import AUPRO
    except Exception:  # noqa: BLE001  (not installed or API differs)
        return None
    m = AUPRO(fpr_limit=0.3)
    m.update(torch.from_numpy(maps).float(), torch.from_numpy(masks.astype(np.int64)))
    return float(m.compute())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--categories", nargs="*")
    a = ap.parse_args()
    rows = {}
    for f in sorted(Path(a.out_dir).glob("*_maps.npz")):
        cat = f.name.removesuffix("_maps.npz")
        if a.categories and cat not in a.categories:
            continue
        d = np.load(f)
        masks, maps = d["masks"], d["maps"]
        rows[cat] = {
            "own_200": pro_score(masks, maps, n_thresholds=200),
            "own_1000": pro_score(masks, maps, n_thresholds=1000),
            "hist_5000": pro_score_hist(masks, maps, n_bins=5000),
            "anomalib": anomalib_pro(masks, maps),
        }
        print(cat, rows[cat], flush=True)
    keys = ["own_200", "own_1000", "hist_5000", "anomalib"]
    lines = ["| category | " + " | ".join(keys) + " | max abs diff (own_200 vs others) |", "|---|" + "---|" * (len(keys) + 1)]
    for c, r in rows.items():
        others = [v for k, v in r.items() if k != "own_200" and v is not None]
        diff = max(abs(r["own_200"] - v) for v in others)
        lines.append(f"| {c} | " + " | ".join("n/a" if r[k] is None else f"{r[k]:.4f}" for k in keys) + f" | {diff:.4f} |")
    print("\n".join(lines))
    (Path(a.out_dir) / "pro_check.json").write_text(json.dumps(rows, indent=2))
    (Path(a.out_dir) / "pro_check.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
