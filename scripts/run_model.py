"""Run an anomaly model on a dataset and save results, raw maps and heatmaps.

    python scripts/run_model.py configs/patchcore_mvtec.yaml --root /content/mvtec_ad \
        --categories all --out outputs/mvtec_ad/patchcore

Config sections: dataset{name, root, category, image_size, crop_size, resize_mode}, model{name,...}, seed.
Categories already in results.json *and* with a maps file are skipped unless --force.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import yaml

from defect_inspection.data.registry import get_dataset
from defect_inspection.data.transforms import load_image, load_mask
from defect_inspection.eval.metrics import image_auroc, pixel_auroc, pro_score
from defect_inspection.eval.report import results_table
from defect_inspection.models.registry import build_model


def load_split(ds, root, cat, split, size, crop, mode):
    items = ds.list_items(root, cat, split)
    x = np.stack([load_image(i.image, size, crop, mode) for i in items])
    m = np.stack([load_mask(i.mask, size, crop, mode) for i in items])
    return items, x, m


def save_heatmaps(out_dir, xte, mte, maps, scores, n=6):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from defect_inspection.data.transforms import IMAGENET_MEAN, IMAGENET_STD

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


def env_info(device):
    import torch

    info = {"python": platform.python_version(), "torch": torch.__version__, "device": device}
    if device.startswith("cuda") and torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def main(argv=None, default_model=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--categories", nargs="*", default=None, help="default: category in config; 'all' = every category")
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", default="outputs/run")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    dcfg, mcfg = cfg["dataset"], dict(cfg["model"])
    mname = default_model or mcfg["name"]
    ds = get_dataset(dcfg["name"])
    cats = a.categories or [dcfg["category"]]
    if cats == ["all"]:
        cats = ds.CATEGORIES
    root = a.root or dcfg["root"]
    size, crop, mode = dcfg["image_size"], dcfg["crop_size"], dcfg.get("resize_mode", "center_crop")
    seed = cfg.get("seed", 0)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res_file = out / "results.json"
    results = json.loads(res_file.read_text()) if res_file.exists() and not a.force else {}
    (out / "run_config.json").write_text(json.dumps({"config": cfg, "env": env_info(a.device), "seed": seed}, indent=2))
    for cat in cats:
        if cat in results and (out / f"{cat}_maps.npz").exists():
            print(cat, "already done, skipping; use --force to recompute", flush=True)
            continue
        t0 = time.time()
        _, xtr, _ = load_split(ds, root, cat, "train", size, crop, mode)
        items, xte, mte = load_split(ds, root, cat, "test", size, crop, mode)
        model = build_model(mname, mcfg, device=a.device, seed=seed)
        cal = cfg.get("threshold") or {}
        hold = None
        if cal.get("holdout_fraction", 0) > 0:  # held-out normal TRAIN images, never used for fitting
            perm = np.random.default_rng(seed).permutation(len(xtr))
            n_h = max(1, round(cal["holdout_fraction"] * len(xtr)))
            hold, xtr = xtr[perm[:n_h]], xtr[perm[n_h:]]
        model.fit(xtr)
        scores, maps = model.predict(xte)
        labels = np.array([i.label for i in items])
        if hold is not None:
            hs, _ = model.predict(hold)
            thr = float(np.percentile(hs, cal.get("percentile", 99)))
            fpr = float((scores[labels == 0] >= thr).mean()) if (labels == 0).any() else None
            tpr = float((scores[labels == 1] >= thr).mean()) if (labels == 1).any() else None
            (out / f"{cat}_threshold.json").write_text(json.dumps({
                "value": thr, "method": f"{cal.get('percentile', 99)}th percentile of held-out normal train scores",
                "calibrated_on": f"{len(hold)} held-out train/good images", "test_fpr_at_threshold": fpr,
                "test_tpr_at_threshold": tpr}, indent=2))
        results[cat] = {
            "image_auroc": image_auroc(labels, scores),
            "pixel_auroc": pixel_auroc(mte, maps),
            "pro": pro_score(mte, maps),
            "seconds": round(time.time() - t0, 1),
        }
        print(cat, results[cat], flush=True)
        np.savez_compressed(
            out / f"{cat}_maps.npz", maps=maps.astype(np.float32), masks=mte.astype(np.uint8), labels=labels,
            scores=scores.astype(np.float32), defect_types=np.array([i.defect_type for i in items]),
            files=np.array([i.image.name for i in items]),
        )
        import torch

        state = model.state_dict() if hasattr(model, "state_dict") else {"bank": model.bank.cpu()}
        torch.save(state, out / f"{cat}_{mname}_state.pt")
        save_heatmaps(out / "heatmaps" / cat, xte, mte, maps, scores)
        res_file.write_text(json.dumps(results, indent=2))
    (out / "results.md").write_text(results_table(results) + "\n")
    print(results_table(results))


if __name__ == "__main__":
    main()
