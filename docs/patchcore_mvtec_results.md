# PatchCore on MVTec AD: baseline results

Measured by Tommy on Google Colab (NVIDIA T4, torch 2.14.1+cu130), one run, seed 0,
`configs/patchcore_mvtec.yaml`, all 15 categories, via the earlier Colab notebook `patchcore_mvtec.ipynb` (replaced by `notebooks/anomaly_runner.ipynb`; same PatchCore code path, but the baseline numbers were not re-run with the new runner).
Raw numbers: [`patchcore_mvtec_results.json`](patchcore_mvtec_results.json).

## Setup
- Backbone WideResNet50 (ImageNet weights), layer2 + layer3, 3x3 local average pooling, channel pooling to 1024-d.
- Greedy coreset, ratio 0.1 (random projection to 128-d for selection), 1-NN distance, Gaussian blur sigma 4.
- Input: resize short side to 256, center crop 224. Image score = max of the anomaly map.
- Trained on `train/good` only; the test split was used only for evaluation. No hyper-parameter tuning was done.

## Results
| category | image AUROC | pixel AUROC | PRO | seconds |
|---|---|---|---|---|
| bottle | 1.000 | 0.983 | 0.924 | 80.4 |
| cable | 0.999 | 0.986 | 0.929 | 104.0 |
| capsule | 0.976 | 0.987 | 0.913 | 98.2 |
| carpet | 0.990 | 0.988 | 0.920 | 141.9 |
| grid | 0.980 | 0.977 | 0.895 | 115.8 |
| hazelnut | 1.000 | 0.984 | 0.864 | 253.0 |
| leather | 1.000 | 0.990 | 0.958 | 112.6 |
| metal_nut | 0.999 | 0.985 | 0.915 | 87.2 |
| pill | 0.949 | 0.976 | 0.913 | 131.5 |
| screw | 0.964 | 0.988 | 0.931 | 169.9 |
| tile | 0.983 | 0.953 | 0.788 | 98.3 |
| toothbrush | 0.994 | 0.987 | 0.873 | 14.9 |
| transistor | 1.000 | 0.977 | 0.951 | 89.1 |
| wood | 0.995 | 0.937 | 0.833 | 113.2 |
| zipper | 0.995 | 0.983 | 0.928 | 104.8 |
| **mean** | 0.988 | 0.979 | 0.902 | 114.3 (total 28.6 min) |

`seconds` = wall time per category (data loading, fit, predict, metrics; heatmaps and bank saving added in a later PR may add a little).

## Limitations and caveats
- PRO is my own approximation (200 thresholds, FPR limit 0.3, not exact) and has **not** been checked against the official MVTec evaluation code. Treat PRO as indicative.
- Single run, single seed; the coreset is random-initialised, so run-to-run variation was not measured.
- Simplified PatchCore: no image-score reweighting, brute-force 1-NN. I have not compared these numbers against the paper's.
- Weakest categories by these numbers: tile (PRO 0.788), wood (PRO 0.833, pixel AUROC 0.937), pill (image AUROC 0.949). Causes are not analysed yet (week 2 failure analysis).
- Image AUROC near 1.0 on several categories says little about threshold choice; no threshold is calibrated yet.
- Timings are from a shared Colab T4 and include I/O from disk; they are not an inference latency benchmark (CPU/INT8 benchmarks come in week 3).
