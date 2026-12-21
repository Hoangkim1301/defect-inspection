"""CPU latency benchmark for ONNX models (model-only, I/O excluded)."""
from __future__ import annotations

import os
import platform
import time
from pathlib import Path

import numpy as np


def env_info() -> dict:
    import onnxruntime as ort

    cpu = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"cpu": cpu or platform.processor(), "logical_cores": os.cpu_count(), "os": platform.platform(),
            "python": platform.python_version(), "onnxruntime": ort.__version__}


def benchmark(onnx_path: str | Path, input_shape: tuple[int, ...], n_warmup: int = 20, n_runs: int = 200,
              threads: int = 1, seed: int = 0) -> dict:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    x = np.random.default_rng(seed).normal(size=input_shape).astype(np.float32)
    for _ in range(n_warmup):
        sess.run(None, {name: x})
    times = []
    for _ in range(n_runs):
        t = time.perf_counter()
        sess.run(None, {name: x})
        times.append((time.perf_counter() - t) * 1000)
    a = np.array(times)
    return {"model": str(onnx_path), "input_shape": list(input_shape), "threads": threads, "n_runs": n_runs,
            "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)), "mean_ms": float(a.mean()),
            "throughput_img_s": float(input_shape[0] * 1000 / a.mean()), "size_mb": round(os.path.getsize(onnx_path) / 1e6, 2)}
