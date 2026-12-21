import numpy as np
import pytest
from PIL import Image

from defect_inspection.data.transforms import (
    letterbox_geometry,
    preprocess_image,
    preprocess_mask,
)


def test_letterbox_geometry_wide_image():
    g = letterbox_geometry(200, 100, 64)
    assert g["resized_content_size"] == {"width": 64, "height": 32}
    assert g["padding"] == {"left": 0, "top": 16, "right": 0, "bottom": 16}
    assert g["model_input_size"] == {"width": 64, "height": 64}


def test_letterbox_image_and_mask_align():
    im = Image.fromarray(np.full((100, 200, 3), 255, np.uint8))
    mask = np.zeros((100, 200), np.uint8)
    mask[:, :100] = 255
    x, info = preprocess_image(im, 0, 64, "letterbox", pad_value=0.0)
    m = preprocess_mask(Image.fromarray(mask), 0, 64, "letterbox")
    assert x.shape == (3, 64, 64) and m.shape == (64, 64) and info["padding"]["top"] == 16
    assert m[:16].sum() == 0 and m[48:].sum() == 0  # padding rows are not defect
    assert 0.4 < m.mean() / (32 / 64) < 0.6 * 2  # about half of the content is masked


def test_center_crop_unchanged_shape_and_bad_mode():
    im = Image.fromarray(np.zeros((30, 40, 3), np.uint8))
    x, info = preprocess_image(im, 32, 24)
    assert x.shape == (3, 24, 24) and info is None
    with pytest.raises(ValueError):
        preprocess_image(im, 32, 24, "stretch")
