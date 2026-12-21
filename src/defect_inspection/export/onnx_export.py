"""ONNX export wrappers and parity checks (torch + onnx + onnxruntime)."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def export_onnx(module: nn.Module, example: torch.Tensor, path: str | Path, input_names=("image",),
                output_names=("output",), opset: int = 17, dynamic_batch: bool = True) -> None:
    module = module.eval().cpu()
    dyn = {n: {0: "batch"} for n in (*input_names, *output_names)} if dynamic_batch else None
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(module, (example.cpu(),), str(path), input_names=list(input_names),
                      output_names=list(output_names), opset_version=opset, dynamic_axes=dyn,
                      dynamo=False)  # legacy TorchScript exporter: no onnxscript dependency


def run_onnx(path: str | Path, x: np.ndarray, threads: int | None = None) -> list[np.ndarray]:
    import onnxruntime as ort

    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    return sess.run(None, {sess.get_inputs()[0].name: x})


def check_parity(torch_fn: Callable[[torch.Tensor], tuple[torch.Tensor, ...] | torch.Tensor], onnx_path: str | Path,
                 samples: np.ndarray, atol: float = 1e-4, rtol: float = 1e-3) -> dict:
    """Max abs / rel difference per output between PyTorch and ONNX Runtime on `samples`."""
    with torch.no_grad():
        ref = torch_fn(torch.from_numpy(samples))
    ref = [r.cpu().numpy() for r in (ref if isinstance(ref, (tuple, list)) else (ref,))]
    got = run_onnx(onnx_path, samples)
    report = {}
    for k, (a, b) in enumerate(zip(ref, got, strict=True)):
        diff = np.abs(a - b)
        report[f"output_{k}"] = {"max_abs": float(diff.max()), "max_rel": float((diff / (np.abs(a) + 1e-8)).max()),
                                 "allclose": bool(np.allclose(a, b, atol=atol, rtol=rtol))}
    return report


class SegmenterExport(nn.Module):
    """Segmenter -> probability map (B,H,W)."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.sigmoid(self.net(x))[:, 0]


class EfficientADExport(nn.Module):
    """EfficientAD -> (anomaly_map (B,H,W) at input size, image_score (B,)). Normalisation constants are baked in."""

    def __init__(self, model):
        super().__init__()
        self.t, self.s, self.ae = model.teacher.eval(), model.student.eval(), model.ae.eval()
        self.register_buffer("t_mean", model.t_mean.cpu())
        self.register_buffer("t_std", model.t_std.cpu())
        self.out_ch, self.n = model.out_ch, dict(model.norm)

    def forward(self, x):
        t = (self.t(x) - self.t_mean) / self.t_std
        s = self.s(x)
        ae = self.ae(x, t.shape[-2:])
        m_st = ((t - s[:, : self.out_ch]) ** 2).mean(1)
        m_ae = ((ae - s[:, self.out_ch :]) ** 2).mean(1)
        n = self.n
        m = 0.5 * (m_st - n["st_a"]) / max(n["st_b"] - n["st_a"], 1e-8) \
            + 0.5 * (m_ae - n["ae_a"]) / max(n["ae_b"] - n["ae_a"], 1e-8)
        m = F.interpolate(m[:, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        return m, m.flatten(1).max(1).values


def adaptive_pool_matrix(c_in: int, c_out: int) -> torch.Tensor:
    """(c_in, c_out) matrix equal to F.adaptive_avg_pool1d (windows floor(i*C/o) .. ceil((i+1)*C/o))."""
    m = torch.zeros(c_in, c_out)
    for i in range(c_out):
        a, b = (i * c_in) // c_out, -((-(i + 1) * c_in) // c_out)
        m[a:b, i] = 1.0 / (b - a)
    return m


class PatchCoreBackboneExport(nn.Module):
    """PatchCore feature extractor only: (B,3,H,W) -> patch features (B, h*w, D). kNN runs outside the graph."""

    def __init__(self, model):
        super().__init__()
        self.net, self.out_dim = model.net.eval(), model.out_dim
        self.register_buffer("pool", adaptive_pool_matrix(1536, model.out_dim))  # exporter cannot trace adaptive_avg_pool1d

    def forward(self, x):
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        l2 = n.layer2(n.layer1(x))
        l3 = n.layer3(l2)
        l2, l3 = (F.avg_pool2d(f, 3, 1, 1) for f in (l2, l3))
        l3 = F.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([l2, l3], 1)
        b, c, h, w = f.shape
        return f.permute(0, 2, 3, 1).reshape(b, h * w, c) @ self.pool
