"""Metrics: image AUROC, pixel AUROC, PRO (per-region overlap, FPR limit 0.3)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score

_trapz = getattr(np, "trapezoid", None) or np.trapz


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """labels: 1 = anomalous, 0 = normal."""
    return float(roc_auc_score(labels, scores))


def pixel_auroc(masks: np.ndarray, maps: np.ndarray) -> float:
    """masks: (N,H,W) binary, maps: (N,H,W) anomaly scores."""
    return float(roc_auc_score(masks.reshape(-1).astype(np.uint8), maps.reshape(-1)))


def pro_score(masks: np.ndarray, maps: np.ndarray, fpr_limit: float = 0.3, n_thresholds: int = 200) -> float:
    """Area under PRO-vs-FPR curve for FPR in [0, fpr_limit], normalised by fpr_limit.

    Thresholds are n_thresholds quantiles of the score range (approximation of the exact curve).
    """
    masks = masks.astype(bool)
    comps = []  # (image idx, region mask)
    for i, m in enumerate(masks):
        lab, n = ndimage.label(m)
        comps += [(i, lab == k) for k in range(1, n + 1)]
    if not comps:
        raise ValueError("PRO needs at least one anomalous region")
    lo, hi = float(maps.min()), float(maps.max())
    thresholds = np.linspace(lo, hi, n_thresholds)[::-1]  # high -> low threshold
    neg = ~masks
    n_neg = neg.sum()
    fprs, pros = [0.0], [0.0]
    for t in thresholds:
        pred = maps >= t
        fprs.append(float((pred & neg).sum() / n_neg))
        pros.append(float(np.mean([(pred[i] & r).sum() / r.sum() for i, r in comps])))
    fprs, pros = np.array(fprs), np.array(pros)
    keep = fprs <= fpr_limit
    f, p = fprs[keep], pros[keep]
    if f[-1] < fpr_limit and keep.sum() < len(fprs):  # interpolate to the limit
        j = keep.sum()
        w = (fpr_limit - fprs[j - 1]) / max(fprs[j] - fprs[j - 1], 1e-12)
        f = np.append(f, fpr_limit)
        p = np.append(p, pros[j - 1] + w * (pros[j] - pros[j - 1]))
    return float(_trapz(p, f) / fpr_limit)
