"""Threshold-free error analysis from saved `<cat>_maps.npz` data (no model needed).

No threshold is chosen on the test set: per-defect-type AUROC compares that defect type against all
normal test images, and the worst cases are listed by rank.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from defect_inspection.eval.metrics import image_auroc, pixel_auroc, pro_score_hist


def analyse_category(d: dict, k: int = 5) -> dict:
    """`d` has keys maps, masks, labels, scores, defect_types, files (as in the npz)."""
    labels, scores = np.asarray(d["labels"]), np.asarray(d["scores"])
    types, files = np.asarray(d["defect_types"]), np.asarray(d["files"])
    masks, maps = np.asarray(d["masks"]), np.asarray(d["maps"])
    normal = labels == 0
    out: dict = {"n_normal": int(normal.sum()), "n_anomalous": int((~normal).sum()), "by_type": {}}
    for t in sorted(set(types[labels == 1])):
        sel = types == t
        idx = sel | normal
        entry = {"n": int(sel.sum()), "image_auroc_vs_normal": image_auroc(labels[idx], scores[idx])}
        if sel.sum() and masks[sel].any():
            entry["pixel_auroc"] = pixel_auroc(masks[sel], maps[sel])
            entry["pro"] = pro_score_hist(masks[sel], maps[sel])
        out["by_type"][str(t)] = entry
    an = np.where(labels == 1)[0]
    ne = np.where(labels == 0)[0]
    out["lowest_scored_anomalous"] = [(str(types[i]), str(files[i]), float(scores[i])) for i in an[np.argsort(scores[an])[:k]]]
    out["highest_scored_normal"] = [(str(files[i]), float(scores[i])) for i in ne[np.argsort(-scores[ne])[:k]]]
    area = masks[an].reshape(len(an), -1).mean(1) if len(an) else np.array([])
    if len(an) > 2 and np.ptp(area) > 0:
        rho, p = spearmanr(area, scores[an])
        out["spearman_defect_area_vs_score"] = {"rho": float(rho), "p": float(p), "n": len(an)}
    return out


def to_markdown(results: dict[str, dict]) -> str:
    lines = ["# Error analysis (threshold-free)", ""]
    for cat, r in results.items():
        lines += [f"## {cat}", f"normal: {r['n_normal']}, anomalous: {r['n_anomalous']}", "",
                  "| defect type | n | image AUROC vs normal | pixel AUROC | PRO |", "|---|---|---|---|---|"]
        for t, e in r["by_type"].items():
            lines.append(f"| {t} | {e['n']} | {e['image_auroc_vs_normal']:.3f} | "
                         f"{e.get('pixel_auroc', float('nan')):.3f} | {e.get('pro', float('nan')):.3f} |")
        sp = r.get("spearman_defect_area_vs_score")
        if sp:
            lines.append(f"\nSpearman(defect area, image score) over anomalous images: rho={sp['rho']:.2f} (p={sp['p']:.3g}, n={sp['n']})")
        lines.append("\nLowest-scored anomalous images: " + ", ".join(f"{t}/{f} ({s:.2f})" for t, f, s in r["lowest_scored_anomalous"]))
        lines.append("\nHighest-scored normal images: " + ", ".join(f"{f} ({s:.2f})" for f, s in r["highest_scored_normal"]) + "\n")
    return "\n".join(lines)
