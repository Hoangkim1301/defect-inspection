"""Image-level metrics. Pixel AUROC and PRO are added in week 1."""
import numpy as np
from sklearn.metrics import roc_auc_score


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """labels: 1 = anomalous, 0 = normal."""
    return float(roc_auc_score(labels, scores))
