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


def pro_score_hist(masks: np.ndarray, maps: np.ndarray, fpr_limit: float = 0.3, n_bins: int = 5000) -> float:
    """PRO via per-region score histograms (independent of `pro_score`, much faster).

    For threshold t_k (bin edges, descending): PRO(t) = mean over regions of the fraction of region
    pixels with score >= t; FPR(t) = fraction of normal pixels with score >= t. Area under PRO(FPR)
    for FPR <= fpr_limit, divided by fpr_limit. Exact up to the bin resolution `n_bins`.
    This is an independent re-implementation, not the official MVTec evaluation code.
    """
    masks = masks.astype(bool)
    lo, hi = float(maps.min()), float(maps.max())
    if hi <= lo:
        return 0.0
    edges = np.linspace(lo, hi, n_bins + 1)

    def tail_fraction(values: np.ndarray) -> np.ndarray:
        h, _ = np.histogram(values, bins=edges)
        c = np.cumsum(h[::-1])[::-1]  # count of values >= edges[k]
        return np.append(c, 0) / max(len(values), 1)

    region_curves = []
    for i, m in enumerate(masks):
        lab, n = ndimage.label(m)
        for k in range(1, n + 1):
            region_curves.append(tail_fraction(maps[i][lab == k]))
    if not region_curves:
        raise ValueError("PRO needs at least one anomalous region")
    pro = np.mean(region_curves, axis=0)
    fpr = tail_fraction(maps[~masks])
    f_all, p_all = fpr[::-1], pro[::-1]
    keep = f_all <= fpr_limit
    f, p = f_all[keep], p_all[keep]
    if f[-1] < fpr_limit and keep.sum() < len(f_all):
        j = keep.sum()
        fo, po = f_all[j], p_all[j]
        w = (fpr_limit - f[-1]) / max(fo - f[-1], 1e-12)
        f, p = np.append(f, fpr_limit), np.append(p, p[-1] + w * (po - p[-1]))
    return float(_trapz(p, f) / fpr_limit)
