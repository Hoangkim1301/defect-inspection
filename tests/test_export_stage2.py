import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from defect_inspection.bench.cpu_latency import benchmark
from defect_inspection.export.onnx_export import (
    EfficientADExport,
    PatchCoreBackboneExport,
    SegmenterExport,
    check_parity,
    export_onnx,
)
from defect_inspection.export.onnx_runtime import PatchCoreOnnx
from defect_inspection.export.quantize import quantize_static_int8
from defect_inspection.models.efficientad import EfficientAD
from defect_inspection.models.patchcore import PatchCore
from defect_inspection.models.segmenter import build_segmenter


def _x(n=2, s=64):
    return np.random.default_rng(0).normal(size=(n, 3, s, s)).astype(np.float32)


def test_segmenter_forward_export_parity_int8_bench(tmp_path):
    net = build_segmenter(pretrained=False).eval()
    assert net(torch.from_numpy(_x())).shape == (2, 1, 64, 64)
    mod = SegmenterExport(net)
    p = tmp_path / "seg.onnx"
    export_onnx(mod, torch.randn(1, 3, 64, 64), p)
    rep = check_parity(lambda t: mod(t), p, _x(), atol=1e-3, rtol=1e-2)
    assert rep["output_0"]["max_abs"] < 1e-3, rep
    q = tmp_path / "seg_int8.onnx"
    quantize_static_int8(p, q, _x(4))
    assert q.exists() and q.stat().st_size < p.stat().st_size  # smaller weights
    b = benchmark(q, (1, 3, 64, 64), n_warmup=1, n_runs=3, threads=1)
    assert b["p50_ms"] > 0 and b["size_mb"] > 0
    json.dumps(b)


def test_efficientad_export_parity(tmp_path):
    m = EfficientAD(pretrained=False, steps=2, distill_steps=2, val_fraction=0.25)
    x = _x(8)
    m.fit(x)
    mod = EfficientADExport(m)
    p = tmp_path / "ead.onnx"
    export_onnx(mod, torch.randn(1, 3, 64, 64), p, output_names=("anomaly_map", "score"))
    rep = check_parity(lambda t: mod(t), p, x[:2], atol=1e-3, rtol=1e-2)
    assert all(v["max_abs"] < 1e-2 for v in rep.values()), rep
    s_t, _ = m.predict(x[:2])
    assert np.allclose(s_t, mod(torch.from_numpy(x[:2]))[1].detach().numpy(), atol=1e-3)


def test_patchcore_onnx_runtime_matches_torch(tmp_path):
    m = PatchCore(pretrained=False, coreset_ratio=0.2)
    x = _x(6)
    m.fit(x)
    p = tmp_path / "pc.onnx"
    export_onnx(PatchCoreBackboneExport(m), torch.randn(1, 3, 64, 64), p, output_names=("features",))
    rt = PatchCoreOnnx(p, m.bank.numpy())
    s_o, maps_o = rt.predict(x[:3])
    s_t, maps_t = m.predict(x[:3])
    assert maps_o.shape == maps_t.shape
    assert np.abs(maps_o - maps_t).max() < 1e-2 * np.abs(maps_t).max()  # same resize + blur, float32 noise only
    assert np.allclose(s_o, s_t, rtol=1e-2)


def test_adaptive_pool_matrix_equals_torch():
    from defect_inspection.export.onnx_export import adaptive_pool_matrix

    f = torch.randn(3, 5, 1536)
    ref = torch.nn.functional.adaptive_avg_pool1d(f, 1024)
    assert torch.allclose(f @ adaptive_pool_matrix(1536, 1024), ref, atol=1e-5)
