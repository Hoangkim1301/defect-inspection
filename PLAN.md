# defect-inspection: kế hoạch 4 tuần + scaffold (đề xuất)

Chưa chạy gì. Mọi số liệu (AUROC, latency...) sẽ do repo tự sinh ra, không điền trước.
Thời gian ~8-10 giờ/tuần là giả định, chỉnh theo Tommy.

## Kế hoạch theo tuần

**Tuần 1: nền + baseline PatchCore**
- Repo, `pyproject.toml`, ruff/pytest, CI GitHub Actions (lint + test nhỏ trên CPU).
- Dataset loader MVTec AD (kiểm license + cấu trúc thư mục lúc tải), config YAML.
- PatchCore (backbone WideResNet50, coreset subsampling) chạy 1-2 category trước, rồi cả 15.
- Metric: image AUROC, pixel AUROC, PRO; bảng per-category tự sinh ra `reports/`.
- Xong khi: `make eval CONFIG=configs/patchcore_mvtec.yaml` ra bảng markdown.

**Tuần 2: model thứ hai + cross-dataset + failure analysis**
- EfficientAD (student-teacher) hoặc anomalib làm tham chiếu để đối chiếu (tự viết wrapper mỏng, không phụ thuộc cứng).
- VisA: train/eval cùng pipeline, so sánh generalization giữa 2 dataset.
- Failure analysis: top false positive/negative, heatmap overlay, phân loại lỗi (texture vs object, lỗi nhỏ, lỗi logic).
- Xong khi: README có bảng 2 model x 2 dataset và 1 mục phân tích lỗi bằng ảnh thật.

**Tuần 3: mode supervised + dataset khác domain + export**
- Segmentation có nhãn trên 1 dataset khác domain (NEU-DET/Severstal hoặc CarDD; kiểm license trước). Model nhỏ (U-Net/DeepLabV3 MobileNet hoặc YOLO-seg).
- Export ONNX cho cả 2 mode; INT8 (ONNX Runtime static quantization, calibration set nhỏ); so sánh AUROC/mIoU trước-sau INT8.
- Benchmark CPU: latency p50/p95, ảnh/giây, ghi rõ CPU, số thread, kích thước ảnh.
- Xong khi: bảng FP32 vs INT8 (độ chính xác + latency) tái hiện được bằng 1 lệnh.

**Tuần 4: đóng gói + C++ + README**
- FastAPI `/predict` (ảnh -> score + heatmap), `/health`, Dockerfile, test API.
- Ví dụ C++ ONNX Runtime nhỏ (load model, 1 ảnh, in score) + CMake; so khớp output với Python.
- Model card/descriptor (xem dưới) sinh tự động khi export.
- README kiểu technical report: mục tiêu, phương pháp, kết quả, giới hạn, license data; video demo 1 phút.
- Tùy chọn nếu còn thời gian: ROS 2 node, VLM giải thích nhẹ. Không bắt buộc.

## Rủi ro chính
- PatchCore tốn RAM (memory bank) ở độ phân giải cao: dùng coreset + ảnh nhỏ hơn, ghi lại trade-off.
- MVTec AD là CC BY-NC-SA (phi thương mại): chỉ dùng làm portfolio, ghi rõ trong README, không đóng gói data vào Docker image.
- Colab GPU không ổn định: config phải chạy được cả CPU (chậm) và GPU.
- Scope creep: tuần 4 cắt phần tùy chọn trước, không cắt README/số liệu.

## Scaffold repo

```
defect-inspection/
  README.md            # báo cáo kỹ thuật
  LICENSE              # code: MIT/Apache-2.0 (data license ghi riêng)
  pyproject.toml
  Makefile             # train / eval / export / bench / serve
  configs/             # YAML: patchcore_mvtec.yaml, efficientad_visa.yaml, seg_neu.yaml
  src/defect_inspection/
    data/              # loaders: mvtec, visa, seg dataset
    models/            # patchcore.py, efficientad.py, segmenter.py
    eval/              # metrics.py (AUROC, PRO), report.py (bảng markdown)
    export/            # to_onnx.py, quantize.py, model_card.py
    bench/             # cpu_latency.py
    serve/             # FastAPI app
  cpp/                 # ort_infer.cpp, CMakeLists.txt
  docker/Dockerfile
  tests/               # metric test, shape test, API test (dữ liệu giả nhỏ)
  reports/             # bảng + hình sinh tự động (không commit data gốc)
  .github/workflows/ci.yml
```

## Model card / descriptor cho simxai (chỉ thiết kế, không đụng simxai)

Mỗi lần export sinh `model.onnx` + `model_card.json` cạnh nhau:

```json
{
  "schema_version": "0.1",
  "name": "patchcore_wrn50_mvtec_bottle",
  "task": "anomaly_detection",
  "onnx": {"file": "model.onnx", "opset": 17, "precision": "fp32"},
  "input": {"name": "image", "shape": [1, 3, 256, 256], "dtype": "float32",
            "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "resize": 256, "crop": 224},
  "outputs": {"anomaly_map": {"shape": [1, 1, 224, 224]}, "image_score": {"shape": [1]}},
  "threshold": {"image_score": null, "calibrated_on": "val split, method=..."},
  "metrics": {"image_auroc": null, "pixel_auroc": null, "pro": null, "cpu_latency_ms_p50": null},
  "data": {"dataset": "mvtec_ad", "category": "bottle", "license": "CC BY-NC-SA 4.0"},
  "limitations": ["..."]
}
```
Các giá trị `null` do pipeline điền khi chạy thật. Adapter simxai chỉ cần đọc file này để biết tiền xử lý, tên tensor, ngưỡng và giới hạn, ví dụ agent có thể trả lời "ảnh này bị gắn cờ vì score X vượt ngưỡng Y, model được hiệu chỉnh trên Z".

## Kiến thức mới đáng học trong dự án
- PRO (per-region overlap): metric chuẩn của MVTec, tốt hơn pixel AUROC khi lỗi nhỏ.
- Hiệu chỉnh ngưỡng (threshold calibration): AUROC cao nhưng ngưỡng sai vẫn vô dụng khi triển khai.

## Stage mở rộng tùy chọn (thêm 2026-12-22)
Sau các stage 1-3: detect/segment vật (YOLO hoặc seg) → ByteTrack → PatchCore trên crop → gộp điểm bất thường theo từng vật qua nhiều khung hình → video demo có ngưỡng, điểm đỉnh, lịch sử ca lỗi. Chi tiết và tiêu chí đo: `docs/plan/05_object_level_video_optional.md`. Mới chỉ là plan, chưa có code, chưa chạy gì.
