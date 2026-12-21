# Stage 1: PRO check, error analysis, EfficientAD, VisA

Self-contained brief for a coding agent working locally in this repo. Written by Claude for Tommy; nothing below has been run unless it says so. Where I am unsure, it is marked **(verify)**.

## 1. Context

Goal: a portfolio-grade, config-driven defect inspection project (dataset -> model -> eval -> ONNX/INT8 -> FastAPI/Docker), aimed at AI/vision-engineer jobs in Germany. Final README should read like a technical report with honest limits. Later stages (not in this brief): supervised segmentation on a second domain, ONNX/INT8 + CPU latency, FastAPI + Docker, small C++ ONNX Runtime example, `model_card.json` for the separate `simxai` repo. Do not touch simxai.

### Existing repo (main)
- `src/defect_inspection/data/mvtec.py`: `list_items(root, category, split)` -> `Item(image, mask, label, defect_type)`; `load_image(path, image_size, crop_size)` (short side resize, center crop, ImageNet normalise, CHW float32); `load_mask(...)`.
- `src/defect_inspection/models/patchcore.py`: `PatchCore(device, coreset_ratio, out_dim, sigma, seed)` with `fit(images)` and `predict(images) -> (scores (N,), maps (N,H,W))`. WRN50 layer2+3, greedy coreset, 1-NN, Gaussian blur.
- `src/defect_inspection/eval/metrics.py`: `image_auroc`, `pixel_auroc`, `pro_score` (own approximation: 200 thresholds, FPR limit 0.3).
- `src/defect_inspection/eval/report.py`: `results_table`.
- `scripts/run_patchcore.py`: runs categories, writes per category `<cat>_maps.npz` (maps float32, masks, labels, scores, defect_types, files), `<cat>_patchcore_bank.pt`, `heatmaps/<cat>/top*.png`, plus `results.json/md`; resumes by skipping done categories.
- `scripts/eval_from_maps.py <dir>`: recomputes the table from the `.npz` files, no torch.
- `notebooks/anomaly_runner.ipynb` (was `patchcore_mvtec.ipynb`): Colab runner; `DATA_ROOT=/content/mvtec_ad`, outputs on Drive.
- `configs/patchcore_mvtec.yaml`, `docs/patchcore_mvtec_results.md|json` (baseline table), `tests/` (pytest, ruff in CI).

### Baseline to compare against (measured by Tommy on Colab T4, one run, seed 0)
`docs/patchcore_mvtec_results.md`: mean image AUROC 0.988, pixel AUROC 0.979, PRO 0.902 (PRO approximate). Weakest: tile (PRO 0.788), wood (PRO 0.833, pixel AUROC 0.937), pill (image AUROC 0.949).

## 2. Constraints (apply to every task)
- Compute: Colab T4 (16 GB) or laptop CPU. Code must also run on CPU, slowly.
- **No tuning on the test split.** Hyper-parameters are fixed in config before looking at test results. If tuning is wanted, split a validation set from `train/good` (and say so). Report exactly what was run.
- Single seed is fine, but say so; if cheap, run 3 seeds for the headline numbers and report the spread.
- Licenses: MVTec AD is CC BY-NC-SA 4.0 (non-commercial). VisA: believed CC BY 4.0 **(verify on the official page/repo before use)**. Third-party code (anomalib, official EfficientAD repo): check license before copying; prefer a thin own implementation or a documented optional dependency. Record each license in the README.
- Never commit data, `.pt`/`.onnx`, `.npz`, tokens, or download links (the MVTec link comes after accepting terms; pass via notebook variable only). `.gitignore` already covers `data/`, `*.onnx`, `*.pt`; add `*.npz` and `outputs/`.
- Keep the same interface so tables are comparable: each model exposes `fit(images)` and `predict(images) -> (scores, maps)`; every run saves `<cat>_maps.npz` in the same format.
- Small PRs, tests for new pure-Python code, `ruff` and `pytest` green. No invented numbers anywhere; anything not run is labelled "not run".

## 3. Tasks (do in this order)

### Task A: verify the PRO metric
Why: every PRO number depends on `pro_score`, which is an unverified approximation.
Steps:
1. Pick 2-3 categories (e.g. bottle, tile, wood) and use their `_maps.npz` (re-run PatchCore with the current script if the files do not exist yet; the earlier results predate map saving).
2. Compute PRO with a reference implementation: the official MVTec evaluation script if available **(verify: I believe MVTec provides an evaluation script on the dataset page, not confirmed here)**, or `anomalib`'s AUPRO metric **(verify the API and license)**. Use the same FPR limit 0.3.
3. Compare to `pro_score` at 200 thresholds and at more thresholds (e.g. 1000, or exact if feasible). Report the absolute differences.
Done when: `docs/pro_check.md` has a small table (category, own PRO, reference PRO, difference) and a verdict. If differences exceed ~0.01 **(my arbitrary threshold; choose and justify your own)**, fix `pro_score` (or switch to the reference), add a regression test on a toy case with a known answer, and recompute `docs/patchcore_mvtec_results.*` from the maps with `eval_from_maps.py`, noting the change.

### Task B: error analysis on tile, wood, pill
Why: explain the weak categories instead of just reporting them.
Steps:
1. From the saved maps, list per category: false negatives (anomalous images with the lowest scores), false positives (normal images with the highest scores), and per `defect_type` image-level detection rate and mean PRO contribution.
2. Look at the actual images and maps (overlays), including failure cases. Group failures (e.g. tiny defects below map resolution, texture variation in normal images, faint colour defects, blur oversmoothing small defects).
3. Check one concrete hypothesis with a cheap experiment run on a validation split, not test (e.g. effect of Gaussian sigma or input resolution). Label it as a hypothesis test.
Done when: `docs/error_analysis_patchcore.md` has, per category, a defect-type table, 4-6 annotated failure examples (images committed only if small and licence allows; otherwise describe filenames), and 2-3 evidence-backed observations. State which claims are observed and which are guesses.

### Task C: EfficientAD (second model)
Reference: Batzner et al., "EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies" (WACV 2024). Student-teacher with a small pretrained "patch description network" teacher, an autoencoder for logical anomalies, and an ImageNet penalty term. **(verify details against the paper and the official code before implementing; I have not re-read them.)**
Steps:
1. Implement `models/efficientad.py` with the same `fit/predict` interface, config `configs/efficientad_mvtec.yaml`. Decide and document: use official/anomalib code vs own implementation (license, effort). Teacher pretraining and the ImageNet penalty data need a dataset download; check size and licence first and note what you used.
2. Add a generic runner (e.g. `scripts/run_model.py --model efficientad`) or extend `run_patchcore.py` without breaking it; save outputs in the same layout, including `_maps.npz`.
3. Run the 15 MVTec categories on the T4 with fixed hyper-parameters (the paper's defaults as a starting point, not tuned on test). Record training time and, if possible, inference time per image on GPU and CPU (state hardware; do not claim latency you did not measure).
Done when: results table in the same format as the PatchCore one, side by side (`docs/mvtec_model_comparison.md`), including mean row, per-category rows, and a short factual comparison. Compare PRO using the verified metric from Task A.

### Task D: VisA loader and cross-dataset check
Steps:
1. Check the VisA licence and download instructions **(verify)**. Do not commit data or links.
2. Write `data/visa.py` mirroring `mvtec.py` (`list_items`-style API, masks aligned with images). VisA ships its own split definition as a CSV **(verify the exact file name and columns in the downloaded archive)**; follow the official one-class split, normal-only training. Add a unit test with fake files, as in `tests/test_mvtec.py`.
3. Config `configs/patchcore_visa.yaml` (and EfficientAD if Task C is done); evaluate with the same metrics. Beware: VisA images have varying resolutions and some categories have multiple objects per image, so check the resize/crop choice instead of copying the MVTec values blindly, and document the choice (made on train/val, not test).
Done when: table of VisA results per category in the same format, plus 1-2 paragraphs on how PatchCore (and EfficientAD) generalise from MVTec to VisA, based only on what was measured.

### Task E: wrap up
Update `README.md` with the comparison table, links to the docs above, and a "limits" section (single seed, approximate PRO if not fixed, datasets non-commercial, no threshold calibration yet). Update `PLAN.md` ticks. Do not start ONNX/INT8 or the API in this batch.

## 4. Result format (so tables compare)
- `results.json`: `{category: {image_auroc, pixel_auroc, pro, seconds}}`; markdown table columns: category, image AUROC, pixel AUROC, PRO, seconds; last row mean.
- One output directory per model and dataset, e.g. `outputs/<dataset>/<model>/`, each with `<cat>_maps.npz` and `results.json`.
- Always state: hardware, torch/torchvision versions, seed, config file, commit hash.

## 5. Interfaces to add (suggested signatures)
```python
# src/defect_inspection/models/base.py
class AnomalyModel(Protocol):
    def fit(self, images: np.ndarray) -> None: ...             # (N,3,H,W) float32, normal only
    def predict(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...  # scores (N,), maps (N,H,W)
# src/defect_inspection/models/registry.py
def build_model(name: str, cfg: dict, device: str) -> AnomalyModel: ...    # "patchcore" | "efficientad"
# scripts/run_model.py
#   python scripts/run_model.py CONFIG --dataset mvtec|visa --categories all --root PATH --out outputs/<ds>/<model> [--force]
# src/defect_inspection/data/visa.py  (mirror mvtec.py)
def list_items(root, category, split) -> list[Item]
# src/defect_inspection/eval/pro_reference.py  (Task A: wrapper around the reference implementation, test-only dependency)
def pro_reference(masks, maps, fpr_limit=0.3) -> float
```
Config keys: `dataset {name, root, category, image_size, crop_size}`, `model {name, ...}`, `eval {metrics}`; add `seed`.
Tests to add: `tests/test_visa.py` (fake files), `tests/test_pro_regression.py` (toy case with a known PRO), `tests/test_model_registry.py` (unknown name raises, fake model satisfies the protocol).

## 6. Letterbox note (affects simxai later)
The current pipeline resizes the short side and centre-crops (default 256 -> 224), which drops image borders. simxai's image preprocessing contract only supports **letterbox** (see `04_simxai_adapter_design.md`). Add an optional `preprocess.resize_mode: letterbox` to the loaders and measure the effect on MVTec/VisA on a validation split before choosing the export default. Do not assume it costs nothing.

## 7. Known uncertainties
- PatchCore here is simplified (no image-score reweighting, brute-force 1-NN, own coreset), so it is not guaranteed to match the paper; no comparison to published numbers has been done.
- Map size is the crop size (224); small defects may be below the effective resolution (hypothesis, not verified).
- `.npz` size on Drive was estimated, not measured.
