# Stage 3: serving, C++ inference, model card, report

Depends on stage 2 (exported ONNX + export config). Not started.

## Goal
Package the best models for use: FastAPI service in Docker, a small C++ ONNX Runtime example, an auto-generated model card, and a README written as a technical report with a one-minute demo video.

## 3.1 Files to add
```
src/defect_inspection/serve/app.py            # FastAPI app factory
src/defect_inspection/serve/runtime.py        # ONNX Runtime session wrapper (pre/post-processing)
src/defect_inspection/serve/schemas.py        # pydantic response models
src/defect_inspection/export/model_card.py    # (exists) extend; see 3.4
docker/Dockerfile                             # slim runtime image (no torch)
docker/compose.yaml                           # optional
cpp/ort_infer.cpp, cpp/CMakeLists.txt, cpp/README.md
tests/test_api.py, tests/test_runtime_parity.py
docs/report/                                  # figures for the README
```

## 3.2 API (suggested)
```
GET  /health                      -> {"status": "ok", "model": {...card summary...}}
GET  /model                       -> full model card (JSON)
POST /predict  (multipart image)  -> {"label": "normal|anomalous", "score": float, "threshold": float,
                                      "heatmap_png_base64": str | null, "latency_ms": float}
query: ?heatmap=true|false&overlay=true|false
```
```python
# runtime.py
class OnnxInspector:
    def __init__(self, model_path: str, card_path: str, providers: list[str] | None = None): ...
    def preprocess(self, image: PIL.Image.Image) -> tuple[np.ndarray, dict]     # also returns transform_info
    def predict(self, image) -> dict                                             # score, map (original-size), label
```
Rules: size limit on uploads, accepted types only, never log image content, return 4xx for bad input. The threshold comes from the card (see 3.4), not hard-coded.

## 3.3 Docker
Slim base image, install `onnxruntime`, `fastapi`, `uvicorn`, `pillow`, `numpy` only (no torch). Run as non-root, healthcheck on `/health`, model mounted as a volume, not baked in, if the data/model license requires (MVTec is non-commercial; state it). Report image size (measure) and cold-start time (measure). CI: build the image, run `tests/test_api.py` against a tiny random ONNX model so CI needs no real data.

## 3.4 Model card (shared contract with simxai)
Generate **Markdown with YAML front matter** (that is what simxai parses; see `04_simxai_adapter_design.md`), next to `model.onnx`:
```yaml
---
model_name: patchcore_wrn50_mvtec_bottle
algorithm: PatchCore (WideResNet50, layer2+3, coreset)
description: Unsupervised anomaly detection on MVTec AD bottle images.
training_notes: Trained on train/good only; threshold chosen on validation split.
dataset:
  name: MVTec AD (bottle)
  target_classes: [normal, anomalous]
  license: CC BY-NC-SA 4.0
image_preprocessing: {size: [224, 224], color_mode: rgb, resize_mode: letterbox, pad_value: 0.0,
                      normalize_mean: [0.485, 0.456, 0.406], normalize_std: [0.229, 0.224, 0.225]}
defect_inspection:                    # extra block, ignored by simxai unless the adapter reads it (verify)
  task: anomaly_detection
  onnx: {file: model.onnx, opset: 17, precision: fp32}
  inputs: {name: image, shape: [1, 3, 224, 224], dtype: float32}
  outputs: {anomaly_map: {name: anomaly_map, shape: [1, 224, 224]}, image_score: {name: score, shape: [1]}}
  threshold: {value: null, method: "val 95th percentile of normal scores", calibrated_on: "val split"}
  metrics: {image_auroc: null, pixel_auroc: null, pro: null, cpu_latency_ms_p50: null}   # filled by the pipeline, never by hand
  limitations: []
---
```
Values stay `null` until the pipeline measures them. `export/model_card.py`: `write_model_card(path, card)` already exists; add `build_card(model_cfg, metrics, env) -> dict` and a Markdown renderer; test that front matter round-trips through YAML and that required keys exist.

## 3.5 Threshold calibration (needed for `label` in /predict)
Choose the threshold on a validation split of normal images (e.g. a high percentile of normal scores) or on validation images with defects if you have them; report the false-positive rate on test at that threshold. Never choose it on test. State the method on the card.

## 3.6 C++ example
`cpp/ort_infer.cpp`: load `model.onnx`, read an image (stb_image or OpenCV **(decide; fewer deps is better)**), apply the same preprocessing as the card, run, print score and optionally write the map as PNG. CMake with `find_package` or a vendored ONNX Runtime release archive **(verify the download source and licence of the runtime binaries)**. Add `tests` that compare C++ score with Python on 3-5 images within a stated tolerance (script, not CI-blocking if the runtime is not installed). Document build commands for Linux.

## 3.7 README as technical report
Sections: problem and scope; data and licences; methods (PatchCore, EfficientAD, supervised); evaluation protocol (splits, no test tuning, metrics, PRO verification result); results tables (copy from `docs/`); error analysis highlights; deployment (ONNX, INT8, benchmark table with environment); limits and what is not shown; reproduction commands. Every number must link to the file that produced it.

## 3.8 Demo video (60 s)
Record the API or a small script on a few sample images: input -> heatmap -> label -> latency line. Use only images you may publish (check dataset licence for redistribution; otherwise use your own photos). Keep the file out of git (link or release asset).

## 3.9 Done when
- `docker run` + one curl returns a result for a sample image; CI builds the image and runs API tests on a toy ONNX model.
- C++ example builds and matches Python output within the stated tolerance on the sample images (record the tolerance and the measured difference).
- README reads as a report, with limits section and links to every table.

## 3.10 Risks / verify
Licence limits on redistributing images and models; ONNX Runtime wheel availability for your Python version **(verify)**; preprocessing mismatch between Python, API and C++ (the parity tests exist to catch this); image size of the Docker image.
