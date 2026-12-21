"""End-to-end run of scripts/run_model.py on fake MVTec-like data (random backbone)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("matplotlib")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import run_model


def _img(p, v, size=48):
    p.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(v))
    Image.fromarray((rng.random((size, size, 3)) * 40 + v).astype(np.uint8)).save(p)


def test_run_model_patchcore(tmp_path):
    root = tmp_path / "data" / "bottle"
    for i in range(6):
        _img(root / f"train/good/{i}.png", 100)
    for i in range(2):
        _img(root / f"test/good/{i}.png", 100)
        _img(root / f"test/broken/{i}.png", 200)
        m = np.zeros((48, 48), np.uint8)
        m[10:20, 10:20] = 255
        (root / "ground_truth/broken").mkdir(parents=True, exist_ok=True)
        Image.fromarray(m).save(root / f"ground_truth/broken/{i}_mask.png")
    cfg = {"seed": 0, "dataset": {"name": "mvtec_ad", "root": str(tmp_path / "data"), "category": "bottle",
                                   "image_size": 64, "crop_size": 64},
           "model": {"name": "patchcore", "coreset_ratio": 0.1, "pretrained": False}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    out = tmp_path / "out"
    run_model.main([str(tmp_path / "c.yaml"), "--out", str(out), "--device", "cpu"])
    res = json.loads((out / "results.json").read_text())
    assert set(res["bottle"]) >= {"image_auroc", "pixel_auroc", "pro", "seconds"}
    d = np.load(out / "bottle_maps.npz")
    assert d["maps"].shape == (4, 64, 64) and list(d["labels"]) == [1, 1, 0, 0]
    assert (out / "bottle_patchcore_state.pt").exists()
    # second call resumes (skips) without recomputation
    run_model.main([str(tmp_path / "c.yaml"), "--out", str(out), "--device", "cpu"])
