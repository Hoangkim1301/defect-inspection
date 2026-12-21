# defect-inspection

Work in progress. Config-driven pipeline: dataset -> model -> eval -> ONNX/INT8 export -> FastAPI + Docker.
Baseline (PatchCore on MVTec AD, 15 categories): mean image AUROC 0.988, pixel AUROC 0.979, PRO 0.902 (approximate PRO, single run, T4). Details, setup and limitations: [docs/patchcore_mvtec_results.md](docs/patchcore_mvtec_results.md). This README will grow into a technical report.
Datasets are not included. MVTec AD is CC BY-NC-SA (non-commercial); verify the license at download.

## Usage (stage 1)
```bash
pip install -e ".[dev]"     # plus torch/torchvision (Colab has them)
python scripts/run_model.py configs/patchcore_mvtec.yaml --root /path/mvtec_ad --categories all --out outputs/mvtec_ad/patchcore
python scripts/run_model.py configs/efficientad_mvtec.yaml --root /path/mvtec_ad --categories all --out outputs/mvtec_ad/efficientad
python scripts/check_pro.py outputs/mvtec_ad/patchcore --categories tile wood      # compare PRO implementations
python scripts/analyze_errors.py outputs/mvtec_ad/patchcore --categories tile wood pill --root /path/mvtec_ad
python scripts/eval_from_maps.py outputs/mvtec_ad/patchcore                         # recompute the table from saved maps
```
Colab: `notebooks/anomaly_runner.ipynb`. EfficientAD here is a re-implementation with documented deviations (see `src/defect_inspection/models/efficientad.py`); no EfficientAD or VisA results exist yet.

## Usage (stage 2: segmentation, ONNX, INT8, benchmark)
```bash
python scripts/train_seg.py configs/seg_mvtec_supervised.yaml --root /path/mvtec_ad --category bottle --out outputs/seg/bottle
python scripts/export.py seg --ckpt outputs/seg/bottle/best.pt --out outputs/onnx/seg_bottle --size 256 --resize-mode letterbox --int8 --calib-root /path/mvtec_ad --calib-category bottle
python scripts/bench.py outputs/onnx/seg_bottle/model.onnx outputs/onnx/seg_bottle/model_int8.onnx --threads 1 4
```
Colab: `notebooks/segmentation_export_bench.ipynb`. No segmentation, INT8 or latency results exist yet.

## Usage (stage 3: serving and C++)

```bash
pip install -e ".[serve]"                     # FastAPI + onnxruntime, no torch
python scripts/export.py ...                  # writes model.onnx + model_card.md (+ bank.npy for PatchCore)
MODEL_DIR=<export dir> uvicorn defect_inspection.serve.app:app_factory --factory
docker compose -f docker/compose.yaml up --build
# C++ example (needs an unpacked onnxruntime release)
cmake -S cpp -B build -DORT_DIR=<onnxruntime dir> && cmake --build build
python scripts/compare_cpp.py ...             # C++ vs Python parity
```

Endpoints: `GET /health`, `GET /model`, `POST /predict?heatmap=true`.

Tested so far: unit/API tests on toy models, and C++ vs Python parity on a toy
random segmenter. Not yet run: Docker build, trained models, real data, CPU
latency on real exports.
