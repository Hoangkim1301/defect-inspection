"""Error analysis from saved maps, plus optional overlays of the worst cases.

    python scripts/analyze_errors.py outputs/mvtec_ad/patchcore --categories tile wood pill \
        --root /content/mvtec_ad --out docs/error_analysis_patchcore.md
"""
import argparse
import json
from pathlib import Path

import numpy as np

from defect_inspection.eval.error_analysis import analyse_category, to_markdown


def overlays(cat, npz, root, out_dir, k=4):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    from defect_inspection.data.transforms import preprocess_image

    labels, scores = npz["labels"], npz["scores"]
    an = np.where(labels == 1)[0]
    picks = list(an[np.argsort(scores[an])[:k]]) + list(np.where(labels == 0)[0][np.argsort(-scores[labels == 0])[:k]])
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in picks:
        t, f = str(npz["defect_types"][i]), str(npz["files"][i])
        p = Path(root) / cat / "test" / t / f
        if not p.exists():
            continue
        img, _ = preprocess_image(Image.open(p), 256, npz["maps"].shape[-1])
        from defect_inspection.data.transforms import IMAGENET_MEAN, IMAGENET_STD

        rgb = (img.transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN).clip(0, 1)
        fig, ax = plt.subplots(1, 3, figsize=(9, 3))
        ax[0].imshow(rgb); ax[0].set_title(f"{t}/{f}", fontsize=7)
        ax[1].imshow(npz["masks"][i], cmap="gray"); ax[1].set_title("mask")
        ax[2].imshow(npz["maps"][i], cmap="jet"); ax[2].set_title(f"score {scores[i]:.2f}")
        for a in ax:
            a.axis("off")
        fig.savefig(out_dir / f"{cat}_{t}_{Path(f).stem}.png", dpi=80, bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--categories", nargs="*")
    ap.add_argument("--root", default=None, help="dataset root, enables overlay PNGs of the worst cases")
    ap.add_argument("--out", default=None, help="markdown output path")
    a = ap.parse_args()
    results = {}
    for f in sorted(Path(a.out_dir).glob("*_maps.npz")):
        cat = f.name.removesuffix("_maps.npz")
        if a.categories and cat not in a.categories:
            continue
        npz = dict(np.load(f))
        results[cat] = analyse_category(npz)
        if a.root:
            overlays(cat, npz, a.root, Path(a.out_dir) / "error_overlays")
    md = to_markdown(results)
    Path(a.out or Path(a.out_dir) / "error_analysis.md").write_text(md)
    (Path(a.out_dir) / "error_analysis.json").write_text(json.dumps(results, indent=2, default=str))
    print(md)


if __name__ == "__main__":
    main()
