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
