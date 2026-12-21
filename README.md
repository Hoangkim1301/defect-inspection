# defect-inspection

Work in progress. Config-driven pipeline: dataset -> model -> eval -> ONNX/INT8 export -> FastAPI + Docker.
Baseline (PatchCore on MVTec AD, 15 categories): mean image AUROC 0.988, pixel AUROC 0.979, PRO 0.902 (approximate PRO, single run, T4). Details, setup and limitations: [docs/patchcore_mvtec_results.md](docs/patchcore_mvtec_results.md). This README will grow into a technical report.
Datasets are not included. MVTec AD is CC BY-NC-SA (non-commercial); verify the license at download.
