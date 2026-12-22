# Plan for the coding agent (stages 1-4 + simxai, optional stage 5)

Written by Claude for Tommy. Each file is self-contained: goal, files to add, signatures/CLI, config, tests, done-criteria, risks, things to **verify**. Nothing here has been run unless a file says so. No numbers are invented; every target below is a thing to measure, not a result.

| File | Content | Status |
|---|---|---|
| (done) `docs/patchcore_mvtec_results.md` | PatchCore baseline on MVTec AD, measured on Colab T4 | measured |
| [01_baseline_check_efficientad_visa.md](01_baseline_check_efficientad_visa.md) | PRO check, error analysis, EfficientAD, VisA | not started |
| [02_supervised_segmentation_onnx_int8.md](02_supervised_segmentation_onnx_int8.md) | Second domain with masks, supervised segmenter, ONNX export, INT8, CPU benchmark | not started |
| [03_serving_cpp_report.md](03_serving_cpp_report.md) | FastAPI + Docker, C++ ONNX Runtime example, model card, README report, demo video | not started |
| [04_simxai_adapter_design.md](04_simxai_adapter_design.md) | Design only: ONNX anomaly adapter, model card, explanation tool, mask-agreement metrics for the simxai repo | design only |
| [05_object_level_video_optional.md](05_object_level_video_optional.md) | Optional: detect/segment objects, track (ByteTrack), PatchCore on crops, aggregate scores per object over frames, demo video | plan only, optional |

Global rules (apply to every file)
- Colab T4 or laptop CPU; code must also run on CPU.
- No tuning on test. Use a validation split from `train/good` (anomaly mode) or a held-out split (supervised mode) and say so.
- Check dataset licenses before use; never commit data, weights, `.npz`, tokens or download links.
- Same model interface and same `<cat>_maps.npz` output so tables compare across models.
- Small PRs; `ruff` and `pytest` green; label anything not run as "not run".
- Do not modify the simxai repo (`Hoangkim1301/xai_multimodal_conversation_explanation`) from this repo's work.
