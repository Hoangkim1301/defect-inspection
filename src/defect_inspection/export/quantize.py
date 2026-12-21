"""INT8 static quantization with ONNX Runtime."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def quantize_static_int8(fp32_path: str | Path, int8_path: str | Path, calib_images: np.ndarray,
                         per_channel: bool = True, qdq: bool = True) -> None:
    """`calib_images`: (N,3,H,W) float32 from the TRAIN split only (state N in the report)."""
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    class Reader(CalibrationDataReader):
        def __init__(self):
            import onnxruntime as ort

            self.name = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"]).get_inputs()[0].name
            self.it = iter(calib_images)

        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {self.name: x[None].astype(np.float32)}

    Path(int8_path).parent.mkdir(parents=True, exist_ok=True)
    quantize_static(str(fp32_path), str(int8_path), Reader(),
                    quant_format=QuantFormat.QDQ if qdq else QuantFormat.QOperator,
                    per_channel=per_channel, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)
