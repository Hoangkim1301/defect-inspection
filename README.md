# defect-inspection

Work in progress. Config-driven pipeline: dataset -> model -> eval -> ONNX/INT8 export -> FastAPI + Docker.
Week 1 baseline (PatchCore on MVTec AD, 15 categories): mean image AUROC 0.988, pixel AUROC 0.979, PRO 0.902 (approximate PRO, single run, T4). Details, setup and limitations: [docs/week1_results.md](docs/week1_results.md). This README will grow into a technical report.
Datasets are not included. MVTec AD is CC BY-NC-SA (non-commercial); verify the license at download.
