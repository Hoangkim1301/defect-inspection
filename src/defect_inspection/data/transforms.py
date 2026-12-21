"""Image/mask preprocessing shared by all datasets.

Two resize modes:
- "center_crop": resize the short side to `image_size`, centre-crop `crop_size` (original pipeline).
- "letterbox": scale the long side to `crop_size` and pad to a square with `pad_value`
  (the only mode simxai's image-preprocessing contract supports; `image_size` is ignored).
`transform_info` uses the keys that simxai's `project_heatmap_to_original` expects.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
RESIZE_MODES = ("center_crop", "letterbox")


def _check_mode(mode: str) -> None:
    if mode not in RESIZE_MODES:
        raise ValueError(f"resize_mode must be one of {RESIZE_MODES}, got {mode!r}")


def _center_crop(a: np.ndarray, size: int) -> np.ndarray:
    h, w = a.shape[:2]
    top, left = max(0, (h - size) // 2), max(0, (w - size) // 2)
    return a[top : top + size, left : left + size]


def letterbox_geometry(width: int, height: int, size: int) -> dict:
    """Content size and padding when scaling the long side to `size` and padding to a square."""
    s = size / max(width, height)
    cw, ch = max(1, round(width * s)), max(1, round(height * s))
    left, top = (size - cw) // 2, (size - ch) // 2
    return {
        "original_size": {"width": width, "height": height},
        "resized_content_size": {"width": cw, "height": ch},
        "padding": {"left": left, "top": top, "right": size - cw - left, "bottom": size - ch - top},
        "model_input_size": {"width": size, "height": size},
    }


def _resize_pad(im: Image.Image, size: int, resample, fill) -> tuple[Image.Image, dict]:
    info = letterbox_geometry(*im.size, size)
    cw, ch = info["resized_content_size"]["width"], info["resized_content_size"]["height"]
    canvas = Image.new(im.mode, (size, size), fill)
    canvas.paste(im.resize((cw, ch), resample), (info["padding"]["left"], info["padding"]["top"]))
    return canvas, info


def preprocess_image(
    im: Image.Image, image_size: int, crop_size: int, resize_mode: str = "center_crop",
    pad_value: float = 0.0, mean=None, std=None,
) -> tuple[np.ndarray, dict | None]:
    """PIL image -> normalised CHW float32 (+ transform_info for letterbox, else None)."""
    _check_mode(resize_mode)
    im = im.convert("RGB")
    if resize_mode == "letterbox":
        fill = (round(pad_value * 255),) * 3
        canvas, info = _resize_pad(im, crop_size, Image.BILINEAR, fill)
        return _normalise(np.asarray(canvas), mean, std), info
    w, h = im.size
    s = image_size / min(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    return _normalise(_center_crop(np.asarray(im), crop_size), mean, std), None


def preprocess_mask(
    im: Image.Image | None, image_size: int, crop_size: int, resize_mode: str = "center_crop",
    size_wh: tuple[int, int] | None = None,
) -> np.ndarray:
    """PIL mask -> binary uint8 (crop, crop). `None` -> zeros (normal image)."""
    _check_mode(resize_mode)
    if im is None:
        return np.zeros((crop_size, crop_size), dtype=np.uint8)
    im = im.convert("L")
    if resize_mode == "letterbox":
        canvas, _ = _resize_pad(im, crop_size, Image.NEAREST, 0)
        return (np.asarray(canvas) > 0).astype(np.uint8)
    w, h = im.size
    s = image_size / min(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.NEAREST)
    return (_center_crop(np.asarray(im), crop_size) > 0).astype(np.uint8)


def load_image(path: Path, image_size: int, crop_size: int, resize_mode: str = "center_crop") -> np.ndarray:
    return preprocess_image(Image.open(path), image_size, crop_size, resize_mode)[0]


def load_mask(path: Path | None, image_size: int, crop_size: int, resize_mode: str = "center_crop") -> np.ndarray:
    return preprocess_mask(None if path is None else Image.open(path), image_size, crop_size, resize_mode)


def _normalise(rgb_uint8: np.ndarray, mean=None, std=None) -> np.ndarray:
    x = rgb_uint8.astype(np.float32) / 255.0
    mean = IMAGENET_MEAN if mean is None else np.asarray(mean, dtype=np.float32)
    std = IMAGENET_STD if std is None else np.asarray(std, dtype=np.float32)
    return ((x - mean) / std).transpose(2, 0, 1).copy()
