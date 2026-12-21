import numpy as np
import pytest
from PIL import Image

from defect_inspection.data.seg_dataset import folder, ksdd2, mvtec_supervised
from defect_inspection.eval.seg_metrics import best_threshold, dice, iou, segmentation_report


def test_metrics_known_answers():
    m = np.zeros((2, 4, 4), np.uint8)
    m[0, :2, :2] = 1
    p = m.astype(float)
    assert iou(m, p, 0.5) == 1.0 and dice(m, p, 0.5) == 1.0
    half = np.zeros_like(p)
    half[0, :2, :1] = 1
    assert abs(iou(m, half, 0.5) - 0.5) < 1e-9 and abs(dice(m, half, 0.5) - 2 / 3) < 1e-9
    assert iou(np.zeros((1, 2, 2)), np.zeros((1, 2, 2)), 0.5) == 1.0  # both empty
    thr, d = best_threshold(m, p * 0.8)
    assert d == 1.0 and thr < 0.8
    rep = segmentation_report(m, p, 0.5)
    assert rep["image_auroc_from_max_prob"] == 1.0 and rep["pixel_auroc"] == 1.0


def _img(p, v=100, size=16):
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((size, size, 3), v, np.uint8)).save(p)


def test_ksdd2_layout(tmp_path):
    for split, n in (("train", 10), ("test", 4)):
        for i in range(n):
            _img(tmp_path / split / f"{i}.png")
            _img(tmp_path / split / f"{i}_GT.png")
    s = ksdd2(tmp_path, seed=0, val_fraction=0.2)
    assert len(s["train"]) == 8 and len(s["val"]) == 2 and len(s["test"]) == 4
    assert all(i.mask is not None for i in s["test"])
    assert not {i.image for i in s["train"]} & {i.image for i in s["val"]}  # no leakage


def test_folder_and_mvtec_supervised(tmp_path):
    for i in range(20):
        _img(tmp_path / "f" / "images" / f"{i}.png")
        _img(tmp_path / "f" / "masks" / f"{i}.png")
    s = folder(tmp_path / "f")
    assert sum(len(v) for v in s.values()) == 20
    r = tmp_path / "m" / "bottle"
    for t in ("a", "b"):
        for i in range(10):
            _img(r / f"test/{t}/{i}.png")
            _img(r / f"ground_truth/{t}/{i}_mask.png")
    _img(r / "test/good/0.png")
    s = mvtec_supervised(tmp_path / "m", "bottle", seed=1)
    assert {len(s["train"]), len(s["val"]), len(s["test"])} == {12, 4}
    assert s == mvtec_supervised(tmp_path / "m", "bottle", seed=1)  # deterministic
    with pytest.raises(FileNotFoundError):
        ksdd2(tmp_path / "nope")
