"""ONNX Runtime inference helpers without torch (numpy/scipy post-processing)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter


def resize_bilinear(a: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """2D bilinear resize with half-pixel centres, like torch F.interpolate(align_corners=False)."""
    in_h, in_w = a.shape

    def coords(n_out: int, n_in: int):
        src = np.clip((np.arange(n_out) + 0.5) * n_in / n_out - 0.5, 0, n_in - 1)
        i0 = np.floor(src).astype(int)
        i1 = np.minimum(i0 + 1, n_in - 1)
        return i0, i1, src - i0

    y0, y1, wy = coords(out_h, in_h)
    x0, x1, wx = coords(out_w, in_w)
    top = a[y0][:, x0] * (1 - wx) + a[y0][:, x1] * wx
    bot = a[y1][:, x0] * (1 - wx) + a[y1][:, x1] * wx
    return top * (1 - wy)[:, None] + bot * wy[:, None]


class PatchCoreOnnx:
    """PatchCore with an exported backbone and a numpy memory bank (kNN outside the graph)."""

    def __init__(self, onnx_path: str | Path, bank: np.ndarray, sigma: float = 4.0, threads: int | None = None):
        import onnxruntime as ort

        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self.name = self.sess.get_inputs()[0].name
        self.bank = bank.astype(np.float32)
        self.bank_sq = (self.bank**2).sum(1)
        self.sigma = sigma

    def predict(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        H, W = images.shape[-2:]
        feats = self.sess.run(None, {self.name: images})[0]  # (B, hw, D)
        h = w = round(np.sqrt(feats.shape[1]))
        maps, scores = [], []
        for f in feats:
            d2 = (f**2).sum(1)[:, None] - 2 * f @ self.bank.T + self.bank_sq[None]
            d = np.sqrt(np.clip(d2.min(1), 0, None)).reshape(h, w)
            m = resize_bilinear(d, H, W)
            m = gaussian_filter(m, sigma=self.sigma)
            maps.append(m)
            scores.append(m.max())
        return np.array(scores, dtype=np.float32), np.stack(maps).astype(np.float32)
