"""ONNX Runtime inference from a model directory (model.onnx + model card). No torch needed."""
from __future__ import annotations

import base64
import io
import time
from pathlib import Path

import numpy as np
from PIL import Image

from defect_inspection.data.transforms import preprocess_image
from defect_inspection.export.model_card import read_model_card
from defect_inspection.export.onnx_runtime import PatchCoreOnnx, resize_bilinear


def project_to_original(m: np.ndarray, info: dict) -> np.ndarray:
    """Remove letterbox padding from a model-space map and resize it to the original image size."""
    p, c, o = info["padding"], info["resized_content_size"], info["original_size"]
    content = m[p["top"] : p["top"] + c["height"], p["left"] : p["left"] + c["width"]]
    return resize_bilinear(content, o["height"], o["width"])


def overlay_png_b64(rgb: np.ndarray, m: np.ndarray, alpha: float = 0.5) -> str:
    """Blend a min-max normalised map (red/yellow ramp) over an RGB uint8 image; return PNG as base64."""
    lo, hi = float(m.min()), float(m.max())
    t = (m - lo) / (hi - lo + 1e-8)
    heat = np.stack([np.clip(2 * t, 0, 1), np.clip(2 * t - 1, 0, 1), np.zeros_like(t)], -1) * 255
    out = ((1 - alpha) * rgb + alpha * heat).clip(0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class OnnxInspector:
    def __init__(self, model_dir: str | Path, onnx_name: str | None = None, threads: int | None = None):
        import onnxruntime as ort

        self.dir = Path(model_dir)
        self.card = read_model_card(self.dir / "model_card.md")
        self.meta = self.card["defect_inspection"]
        self.kind = self.meta["kind"]
        self.pre = self.card["image_preprocessing"]
        self.size = int(self.pre["size"][0])
        onnx_file = self.dir / (onnx_name or self.meta["onnx"]["file"])
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(onnx_file), so, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.patchcore = None
        if self.kind == "patchcore":
            bank = np.load(self.dir / self.meta["bank_file"])
            self.patchcore = PatchCoreOnnx(onnx_file, bank, threads=threads)
        self.threshold = (self.meta.get("threshold") or {}).get("value")

    def preprocess(self, im: Image.Image) -> tuple[np.ndarray, dict | None]:
        x, info = preprocess_image(
            im, self.pre.get("image_size") or self.size, self.size, self.pre["resize_mode"],
            self.pre.get("pad_value", 0.0), self.pre["normalize_mean"], self.pre["normalize_std"])
        return x[None], info

    def predict(self, im: Image.Image) -> dict:
        t0 = time.perf_counter()
        x, info = self.preprocess(im)
        if self.kind == "patchcore":
            scores, maps = self.patchcore.predict(x)
            score, m = float(scores[0]), maps[0]
        elif self.kind == "efficientad":
            maps, scores = self.sess.run(None, {self.input_name: x})
            score, m = float(scores[0]), maps[0]
        else:  # seg: probability map
            m = self.sess.run(None, {self.input_name: x})[0][0]
            score = float(m.max())
        label = None if self.threshold is None else ("anomalous" if score >= self.threshold else "normal")
        return {"score": score, "label": label, "threshold": self.threshold, "map": m, "transform_info": info,
                "latency_ms": (time.perf_counter() - t0) * 1000}

    def overlay(self, im: Image.Image, result: dict, alpha: float = 0.5) -> str:
        """Overlay on the model-space input image (what the model saw)."""
        x, _ = self.preprocess(im)
        mean, std = np.array(self.pre["normalize_mean"]), np.array(self.pre["normalize_std"])
        rgb = ((x[0].transpose(1, 2, 0) * std + mean).clip(0, 1) * 255).astype(np.uint8)
        return overlay_png_b64(rgb, result["map"], alpha)
