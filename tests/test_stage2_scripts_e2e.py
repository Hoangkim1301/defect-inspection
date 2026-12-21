"""Train the segmenter on fake data, then export, quantize and benchmark through the scripts."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import bench
import export
import train_seg


def _fake_mvtec(root):
    r = root / "bottle"
    rng = np.random.default_rng(0)
    for i in range(10):
        for t in ("a", "b"):
            img = (rng.random((48, 48, 3)) * 50).astype(np.uint8)
            m = np.zeros((48, 48), np.uint8)
            m[10:25, 10:25] = 255
            img[m > 0] += 150
            for sub, arr in (("test", img), ("ground_truth", m)):
                d = r / sub / t
                d.mkdir(parents=True, exist_ok=True)
                Image.fromarray(arr).save(d / (f"{i}.png" if sub == "test" else f"{i}_mask.png"))
    (r / "train/good").mkdir(parents=True)
    Image.fromarray((rng.random((48, 48, 3)) * 50).astype(np.uint8)).save(r / "train/good/0.png")
    (r / "test/good").mkdir(parents=True)
    Image.fromarray((rng.random((48, 48, 3)) * 50).astype(np.uint8)).save(r / "test/good/0.png")


def test_train_export_bench(tmp_path):
    _fake_mvtec(tmp_path / "d")
    cfg = {"seed": 0, "dataset": {"name": "mvtec_supervised", "category": "bottle", "image_size": 64, "resize_mode": "letterbox"},
           "model": {"name": "unet_resnet18", "pretrained": False},
           "train": {"epochs": 3, "batch_size": 4, "lr": 1e-3, "amp": False, "patience": 5}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    out = tmp_path / "seg"
    train_seg.main([str(tmp_path / "c.yaml"), "--root", str(tmp_path / "d"), "--category", "bottle", "--out", str(out), "--device", "cpu"])
    res = json.loads((out / "results.json").read_text())
    assert res["n_train"] + res["n_val"] + res["n_test"] == 20 and "iou" in res["test"]
    assert (out / "best.pt").exists()
    onnx_dir = tmp_path / "onnx"
    export.main(["seg", "--ckpt", str(out / "best.pt"), "--out", str(onnx_dir), "--size", "64", "--int8",
                 "--calib-root", str(tmp_path / "d"), "--calib-category", "bottle", "--calib-n", "1"])
    rep = json.loads((onnx_dir / "export_report.json").read_text())
    assert rep["parity"]["output_0"]["max_abs"] < 1e-3
    assert (onnx_dir / "model_int8.onnx").exists()
    bench.main([str(onnx_dir / "model.onnx"), str(onnx_dir / "model_int8.onnx"), "--shape", "1", "3", "64", "64",
                "--threads", "1", "--runs", "3", "--out", str(tmp_path / "bench.json")])
    assert json.loads((tmp_path / "bench.json").read_text())["results"][0]["p50_ms"] > 0
