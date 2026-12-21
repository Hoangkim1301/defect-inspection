# CLAUDE.md — defect-inspection

Config-driven visual defect inspection: dataset → model → eval → ONNX/INT8 → FastAPI+Docker (+ small C++ ONNX Runtime example).
Modes: unsupervised anomaly detection (PatchCore, EfficientAD-style) and supervised segmentation (U-Net ResNet18).
Datasets: MVTec AD (core), VisA (cross-check), KolektorSDD2 / `folder` (supervised). Owner: Tommy (replies in Vietnamese, short).

## Hard rules
- Never push to `main`. One branch + one PR per change; stage PRs are stacked (#11 → #12 → #13).
- No data, tokens, weights or download links in the repo (`data/`, `outputs/` are ignored). Tommy downloads datasets himself after accepting the terms; never automate accepting them.
- Licenses: MVTec AD is CC BY-NC-SA 4.0 (non-commercial). VisA and KSDD2 licenses are NOT verified yet.
- Never tune or choose thresholds on the test split. Threshold calibration uses held-out *normal train* images only (`threshold:` config section).
- Never invent numbers. State what was run and what was not; every PR needs a "tested / not run" section.
- Do not touch the simxai repo (`Hoangkim1301/xai_multimodal_conversation_explanation`) from here; stage 4 is a proposal only (`docs/plan/04_simxai_adapter_design.md`).
- PR bodies/commits: follow the attribution lines the session gives; keep the existing PR format.

## Commands
```bash
pip install -e ".[dev,onnx]"      # extras: eval (sklearn, matplotlib), onnx, serve, dev
# CPU torch first if no GPU: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
ruff check . && pytest -q         # same as CI (Makefile: make lint / make test)
python scripts/run_model.py configs/patchcore_mvtec.yaml --root <data> --categories all --out <dir>   # resumes; --force to redo
```
C++ parity test runs only if `ORT_INFER_BIN` points to the built `cpp/` binary.

## Layout
- `src/defect_inspection/`: `data/` (loaders, transforms: center_crop|letterbox), `models/` (patchcore, efficientad, segmenter, registry), `eval/` (AUROC, PRO, error analysis, seg metrics), `train/`, `export/` (ONNX, INT8, model card), `bench/`, `serve/` (FastAPI, no torch needed).
- `scripts/` CLIs, `configs/` YAML, `notebooks/` Colab runners (`anomaly_runner.ipynb`, `segmentation_export_bench.ipynb`), `docker/`, `cpp/`, `tests/`.
- `docs/plan/` = stage-by-stage plan (start at `docs/plan/README.md`). `PLAN.md` is the older first draft and is partly outdated (it says nothing was run).

## Status (verify against `git log` / open PRs)
- Merged: scaffold, PatchCore, MVTec loader, metrics, Colab notebook, plan docs (#1–#10).
- #11 stage 1 (EfficientAD, VisA, PRO histogram check, error analysis, generic runner), #12 stage 2 (segmentation, ONNX/INT8, CPU bench), #13 stage 3 (serving, Docker, C++, model card): open; CI green at last check (Docker build included).
- Measured by Tommy on Colab T4 (one run, seed 0, 15 MVTec categories, `docs/patchcore_mvtec_results.md`): image AUROC 0.988, pixel AUROC 0.979, PRO 0.902 (own approximation, not checked against official code). Weakest: tile, wood, pill.
- NOT run yet with real data/weights: EfficientAD, VisA, supervised segmentation, ONNX/INT8 export of trained models, CPU latency, Docker serving of a real model, C++ on a real model. Container tests only use fake data, random backbones and toy models (pretrained weights are unavailable there). KSDD2 layout is from memory and must be checked.
- Training/benchmarks need a GPU: Tommy runs notebooks on Colab T4 and pastes results back.

## Conventions
- Python ≥3.11, ruff clean, tests for every new module. Heavy deps stay in extras; `serve/` must import without torch.
- New models implement `models/base.py` `AnomalyModel` and register in `models/registry.py`.
- Prefer small, honest README/report text with limits stated over claims.
