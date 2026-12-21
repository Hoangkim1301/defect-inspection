# Stage 2: supervised segmentation, ONNX export, INT8, CPU benchmark

Depends on stage 1 (shared interfaces, verified metrics). Not started. Targets below are things to measure, not results.

## Goal
1. A second, different-domain dataset with **pixel masks** and a supervised defect segmenter on it.
2. ONNX export for both modes (anomaly and supervised) with parity checks against PyTorch.
3. INT8 quantization and a reproducible CPU benchmark (latency, throughput, accuracy change).

## 2.1 Second dataset (decide first, verify license)
Candidates, all **(verify license, format, and download terms before use)**:
- KolektorSDD2 (surface cracks, has masks; small, easy on Colab). License believed non-commercial **(verify)**.
- Severstal steel (Kaggle; RLE-encoded masks; competition terms apply **(verify)**; large).
- NEU-DET: has bounding-box XML annotations, **not** pixel masks, as far as I know **(verify)**; would need a box-based metric, so it is a weaker fit for segmentation.
- CarDD (car damage, segmentation annotations; license **(verify)**).
Recommendation: start with KolektorSDD2 if its license is acceptable for a portfolio repo; document the decision in `docs/dataset_choice.md` with the license text link.

## 2.2 Files to add
```
src/defect_inspection/data/seg_dataset.py     # generic image+mask dataset, per-dataset adapters
src/defect_inspection/models/segmenter.py     # U-Net-style model builder
src/defect_inspection/train/train_seg.py      # training loop (AMP, early stopping on val)
src/defect_inspection/eval/seg_metrics.py     # IoU, Dice, pixel precision/recall, image-level AUROC from max prob
src/defect_inspection/export/to_onnx.py       # export + parity check
src/defect_inspection/export/quantize.py      # INT8 static quantization
src/defect_inspection/bench/cpu_latency.py    # benchmark
configs/seg_<dataset>.yaml, configs/export_*.yaml
scripts/train_seg.py, scripts/export.py, scripts/bench.py
tests/test_seg_metrics.py, tests/test_export_parity.py
```

## 2.3 Signatures and CLI
```python
# segmenter.py
def build_segmenter(name: str = "unet_resnet18", in_channels: int = 3, n_classes: int = 1,
                    pretrained: bool = True) -> torch.nn.Module            # logits (B,1,H,W)
# train_seg.py
def train(cfg: dict, device: str) -> dict                                  # returns metrics on val; saves best.pt
# seg_metrics.py
def iou(masks: np.ndarray, probs: np.ndarray, thr: float) -> float
def dice(masks, probs, thr) -> float
def image_auroc_from_maps(labels, probs) -> float
# to_onnx.py
def export_onnx(model: torch.nn.Module, example: torch.Tensor, path: str, opset: int = 17,
                dynamic_batch: bool = True) -> None
def check_parity(torch_fn, onnx_path: str, samples: np.ndarray, atol: float, rtol: float) -> dict  # max abs diff etc.
# quantize.py
class NpyCalibrationReader(CalibrationDataReader): ...                     # onnxruntime.quantization
def quantize_static_int8(fp32_path, int8_path, calib_images: np.ndarray, per_channel: bool = True) -> None
# cpu_latency.py
def benchmark(onnx_path, input_shape, n_warmup=20, n_runs=200, threads=1|4, batch=1) -> dict  # p50,p95,mean,throughput + env info
```
CLI:
```
python scripts/train_seg.py configs/seg_kolektor.yaml --root PATH --out outputs/seg
python scripts/export.py configs/export_seg.yaml --ckpt outputs/seg/best.pt --out outputs/onnx/seg
python scripts/bench.py outputs/onnx/seg/model.onnx outputs/onnx/seg/model_int8.onnx --threads 1 4
```
Config keys (seg): `dataset{name,root,image_size}`, `split{val_fraction,seed}`, `model{name,pretrained}`, `train{epochs,batch_size,lr,amp,loss}`, `eval{threshold_selection: val}`.

## 2.4 Anomaly mode export (PatchCore, EfficientAD)
- PatchCore: backbone (WRN50 up to layer3 + pooling) is exportable. The kNN against the memory bank has two options **(decide and measure)**: (a) bank as a constant inside the graph and a matmul-based distance (`||x||^2 - 2 x.B^T + ||b||^2`, min over bank), simple but the file size grows with the bank (bank rows x 1024 x 4 bytes; compute for your real bank size, not guessed); (b) export backbone only and do kNN outside (numpy / C++). Start with (b), measure (a) if latency matters.
- EfficientAD: teacher/student/autoencoder are plain convs, export as one graph returning the anomaly map; check the normalisation constants (quantile stats from training) are stored in the model card.
- Parity test: random + real images, compare anomaly maps (max abs diff, and image AUROC from ONNX outputs vs PyTorch on the same set).

## 2.5 INT8
- Static quantization with `onnxruntime.quantization.quantize_static`, calibration set from **train** images only (e.g. 100-200, state the number), QDQ format vs QOperator **(verify which runs faster on your CPU)**.
- Report for FP32 vs INT8: image AUROC, pixel AUROC, PRO (anomaly) or IoU/Dice (segmentation), model file size, latency p50/p95 at batch 1 and threads 1 and 4. Expect accuracy loss and speed-up to depend heavily on the model and CPU; measure, do not assume.
- PatchCore: quantizing the backbone changes the features, so the memory bank must be rebuilt from the INT8 (or at least FP32 bank checked against INT8 features); test both and report.

## 2.6 Benchmark protocol (`docs/benchmark_cpu.md`)
Record CPU model, core count, OS, onnxruntime version, threads, input size, batch, warm-up, number of runs, whether I/O (image decode, resize) is included (report model-only and end-to-end separately). Use `time.perf_counter`, report p50/p95 and not only the mean.

## 2.7 Tests
`test_seg_metrics.py` (known toy masks), `test_export_parity.py` (tiny random conv net: export, parity within tolerance, skipped if onnxruntime missing), quantization smoke test on the tiny net (file produced, output shape equal).

## 2.8 Done when
- Seg model trained with a fixed seed, val-based threshold, test numbers reported once; table + 4-6 qualitative overlays.
- `export.py` produces FP32 and INT8 ONNX for one anomaly model and the segmenter, parity check passes with stated tolerances.
- `docs/benchmark_cpu.md` has the FP32 vs INT8 table with full environment info.

## 2.9 Risks / verify
- Dataset license and format (see 2.1).
- ONNX op support for chosen layers (e.g. adaptive pooling with dynamic shapes) **(verify with opset 17)**.
- INT8 on a CPU without VNNI may be slower than FP32 **(measure)**.
- Colab CPU timings are noisy; prefer your laptop or document variance.
