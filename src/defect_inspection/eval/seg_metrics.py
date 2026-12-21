"""Segmentation metrics on probability maps (numpy)."""
from __future__ import annotations

import numpy as np

from defect_inspection.eval.metrics import image_auroc, pixel_auroc


def iou(masks: np.ndarray, probs: np.ndarray, thr: float) -> float:
    """Dataset-level IoU (sum over all pixels); 1.0 when both prediction and mask are empty."""
    p, m = probs >= thr, masks.astype(bool)
    union = (p | m).sum()
    return float((p & m).sum() / union) if union else 1.0


def dice(masks: np.ndarray, probs: np.ndarray, thr: float) -> float:
    p, m = probs >= thr, masks.astype(bool)
    denom = p.sum() + m.sum()
    return float(2 * (p & m).sum() / denom) if denom else 1.0


def best_threshold(masks: np.ndarray, probs: np.ndarray, grid: np.ndarray | None = None) -> tuple[float, float]:
    """Threshold maximising Dice on the given (validation!) data. Returns (threshold, dice)."""
    grid = np.linspace(0.05, 0.95, 19) if grid is None else grid
    scores = [dice(masks, probs, t) for t in grid]
    k = int(np.argmax(scores))
    return float(grid[k]), float(scores[k])


def segmentation_report(masks: np.ndarray, probs: np.ndarray, thr: float) -> dict[str, float]:
    labels = masks.reshape(len(masks), -1).any(1).astype(int)
    out = {"iou": iou(masks, probs, thr), "dice": dice(masks, probs, thr), "threshold": float(thr)}
    if masks.any():
        out["pixel_auroc"] = pixel_auroc(masks, probs)
    if 0 < labels.sum() < len(labels):
        out["image_auroc_from_max_prob"] = image_auroc(labels, probs.reshape(len(probs), -1).max(1))
    return out
