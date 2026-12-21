import io

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("httpx")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from defect_inspection.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from defect_inspection.export.model_card import (
    build_card,
    parse_card,
    read_model_card,
    render_markdown,
    write_model_card,
)
from defect_inspection.export.onnx_export import SegmenterExport, export_onnx
from defect_inspection.models.segmenter import build_segmenter
from defect_inspection.serve.app import create_app
from defect_inspection.serve.runtime import OnnxInspector, project_to_original


def _card(resize_mode="letterbox", threshold=0.5):
    return build_card(
        name="toy_seg", kind="seg", algorithm="toy", dataset_name="fake", license_note="n/a", size=(64, 64),
        resize_mode=resize_mode, image_size=None, mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist(),
        threshold={"value": threshold, "method": "test", "calibrated_on": "none"}, limitations=["toy"])


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    net = build_segmenter(pretrained=False).eval()
    export_onnx(SegmenterExport(net), torch.randn(1, 3, 64, 64), d / "model.onnx")
    write_model_card(d / "model_card.md", _card())
    return d


def _png(w=80, h=50):
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def test_card_roundtrip_and_validation(tmp_path):
    c = _card()
    assert parse_card(render_markdown(c)) == c
    write_model_card(tmp_path / "c.md", c)
    assert read_model_card(tmp_path / "c.md")["defect_inspection"]["threshold"]["value"] == 0.5
    bad = dict(c)
    bad["defect_inspection"] = {**c["defect_inspection"], "schema_version": "9"}
    with pytest.raises(ValueError):
        render_markdown(bad)
    with pytest.raises(ValueError):
        parse_card("no front matter")


def test_project_to_original_letterbox():
    from defect_inspection.data.transforms import letterbox_geometry

    info = letterbox_geometry(200, 100, 64)
    m = np.zeros((64, 64), np.float32)
    m[16:48, :] = 1.0  # content rows only
    out = project_to_original(m, info)
    assert out.shape == (100, 200) and np.allclose(out, 1.0)


def test_inspector_predict(model_dir):
    ins = OnnxInspector(model_dir)
    res = ins.predict(Image.open(io.BytesIO(_png())).convert("RGB"))
    assert res["map"].shape == (64, 64) and res["label"] in ("normal", "anomalous") and res["latency_ms"] > 0


def test_api(model_dir):
    client = TestClient(create_app(str(model_dir)))
    assert client.get("/health").json() == {"status": "ok", "model_name": "toy_seg", "kind": "seg"}
    assert client.get("/model").json()["defect_inspection"]["kind"] == "seg"
    r = client.post("/predict?heatmap=true", files={"file": ("a.png", _png(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert set(body) >= {"label", "score", "threshold", "latency_ms", "heatmap_png_base64"} and body["heatmap_png_base64"]
    assert "heatmap_png_base64" in client.post("/predict", files={"file": ("a.png", _png(), "image/png")}).json()
    assert client.post("/predict", files={"file": ("a.txt", b"hello", "text/plain")}).status_code == 415
    assert client.post("/predict", files={"file": ("a.png", b"not an image", "image/png")}).status_code == 400


def test_inspector_all_kinds(tmp_path):
    from defect_inspection.export.onnx_export import EfficientADExport, PatchCoreBackboneExport
    from defect_inspection.models.efficientad import EfficientAD
    from defect_inspection.models.patchcore import PatchCore

    x = np.random.default_rng(0).normal(size=(8, 3, 64, 64)).astype(np.float32)
    kinds = {}
    ead = EfficientAD(pretrained=False, steps=2, distill_steps=2, val_fraction=0.25)
    ead.fit(x)
    d = tmp_path / "ead"
    export_onnx(EfficientADExport(ead), torch.randn(1, 3, 64, 64), d / "model.onnx", output_names=("anomaly_map", "score"))
    kinds["efficientad"] = (d, None)
    pc = PatchCore(pretrained=False, coreset_ratio=0.2)
    pc.fit(x)
    d2 = tmp_path / "pc"
    export_onnx(PatchCoreBackboneExport(pc), torch.randn(1, 3, 64, 64), d2 / "model.onnx", output_names=("features",))
    np.save(d2 / "bank.npy", pc.bank.numpy())
    kinds["patchcore"] = (d2, "bank.npy")
    for kind, (d, bank) in kinds.items():
        card = build_card(name=kind, kind=kind, algorithm=kind, dataset_name="fake", license_note="n/a", size=(64, 64),
                          resize_mode="center_crop", image_size=72, mean=IMAGENET_MEAN.tolist(),
                          std=IMAGENET_STD.tolist(), bank_file=bank, threshold={"value": None, "method": None, "calibrated_on": None})
        write_model_card(d / "model_card.md", card)
        res = OnnxInspector(d).predict(Image.open(io.BytesIO(_png(100, 90))).convert("RGB"))
        assert res["map"].shape == (64, 64) and np.isfinite(res["score"]) and res["label"] is None  # no threshold -> no label


@pytest.mark.skipif(not __import__("os").environ.get("ORT_INFER_BIN"), reason="set ORT_INFER_BIN to the built cpp/ort_infer")
def test_cpp_matches_python(model_dir, tmp_path):
    import os
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import compare_cpp

    Image.open(io.BytesIO(_png(120, 80))).save(tmp_path / "a.png")
    res = compare_cpp.main(["--binary", os.environ["ORT_INFER_BIN"], "--model", str(model_dir / "model.onnx"),
                            "--kind", "seg", "--size", "64", "--image", str(tmp_path / "a.png"), "--mode", "letterbox"])
    assert res["raw_tensor"]["abs_diff"] < 1e-4
