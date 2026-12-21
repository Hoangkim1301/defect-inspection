"""Run PatchCore on MVTec AD categories and write results json + markdown table.

    python scripts/run_patchcore.py configs/patchcore_mvtec.yaml --categories bottle --out reports/patchcore_mvtec
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from defect_inspection.data.mvtec import (
    CATEGORIES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    list_items,
    load_image,
    load_mask,
)
from defect_inspection.eval.metrics import image_auroc, pixel_auroc, pro_score
from defect_inspection.eval.report import results_table


def load_split(root, cat, split, size, crop):
    items = list_items(root, cat, split)
    x = np.stack([load_image(i.image, size, crop) for i in items])
    m = np.stack([load_mask(i.mask, size, crop, None) for i in items])
    return items, x, m


def save_heatmaps(out_dir, xte, mte, maps, scores, n=6):
    """Save the n highest-scoring test images as image | mask | anomaly map PNGs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    for rank, i in enumerate(np.argsort(-scores)[:n]):
        img = (xte[i].transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN).clip(0, 1)
        fig, ax = plt.subplots(1, 3, figsize=(9, 3))
        for a, d, t in zip(ax, (img, mte[i], maps[i]), ("image", "mask", f"score {scores[i]:.2f}")):
            a.imshow(d, cmap=None if d.ndim == 3 else ("gray" if t == "mask" else "jet"))
            a.set_title(t)
            a.axis("off")
        fig.savefig(out_dir / f"top{rank}_idx{i}.png", dpi=80, bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--categories", nargs="*", default=None, help="default: category in config; 'all' = 15")
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", default="reports/patchcore_mvtec")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true", help="recompute categories already in results.json")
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
    res_file = out / "results.json"
    results = json.loads(res_file.read_text()) if res_file.exists() and not a.force else {}
    for cat in cats:
        if cat in results and (out / f"{cat}_maps.npz").exists():
            print(cat, "already done (results.json and maps), skipping; use --force to recompute", flush=True)
            continue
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
        import torch

        np.savez_compressed(  # raw maps so metrics (esp. PRO) can be recomputed without the model
            out / f"{cat}_maps.npz",
            maps=maps.astype(np.float32),
            masks=mte.astype(np.uint8),
            labels=labels,
            scores=scores.astype(np.float32),
            defect_types=np.array([i.defect_type for i in items]),
            files=np.array([i.image.name for i in items]),
        )
        torch.save(model.bank.cpu(), out / f"{cat}_patchcore_bank.pt")  # memory bank (coreset features)
        save_heatmaps(out / "heatmaps" / cat, xte, mte, maps, scores)
        res_file.write_text(json.dumps(results, indent=2))
    (out / "results.md").write_text(results_table(results) + "\n")
    print(results_table(results))


if __name__ == "__main__":
    main()
