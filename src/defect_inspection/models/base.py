"""Common interface for anomaly-detection models."""
from __future__ import annotations

from typing import Protocol

import numpy as np


class AnomalyModel(Protocol):
    def fit(self, images: np.ndarray) -> None:
        """images: (N,3,H,W) float32, normalised, normal samples only."""

    def predict(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (image_scores (N,), anomaly_maps (N,H,W) at input resolution)."""
