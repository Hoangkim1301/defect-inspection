"""FastAPI service. Set MODEL_DIR (directory with model.onnx + model_card.md) or pass it to `create_app`."""
from __future__ import annotations

import io
import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from defect_inspection.serve.runtime import OnnxInspector
from defect_inspection.serve.schemas import Health, Prediction

MAX_BYTES = 10 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 50_000_000  # decompression-bomb guard
ALLOWED = {"image/png", "image/jpeg", "image/bmp"}


def create_app(model_dir: str | None = None, onnx_name: str | None = None) -> FastAPI:
    model_dir = model_dir or os.environ.get("MODEL_DIR", "/models")
    onnx_name = onnx_name or os.environ.get("ONNX_NAME")
    inspector = OnnxInspector(model_dir, onnx_name, threads=int(os.environ.get("ORT_THREADS", "0")) or None)
    app = FastAPI(title="defect-inspection", version="0.1.0")

    @app.get("/health", response_model=Health)
    def health():
        return Health(status="ok", model_name=inspector.card["model_name"], kind=inspector.kind)

    @app.get("/model")
    def model():
        return inspector.card

    @app.post("/predict", response_model=Prediction)
    async def predict(file: UploadFile = File(...), heatmap: bool = False):  # noqa: B008
        if file.content_type not in ALLOWED:
            raise HTTPException(415, f"unsupported content type {file.content_type!r}; use one of {sorted(ALLOWED)}")
        data = await file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, f"file larger than {MAX_BYTES} bytes")
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise HTTPException(400, "could not decode image") from exc
        res = inspector.predict(im.convert("RGB"))
        return Prediction(label=res["label"], score=res["score"], threshold=res["threshold"],
                          latency_ms=res["latency_ms"],
                          heatmap_png_base64=inspector.overlay(im.convert("RGB"), res) if heatmap else None)

    return app


def app_factory() -> FastAPI:  # uvicorn --factory defect_inspection.serve.app:app_factory
    return create_app()
