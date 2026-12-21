# Stage 4: simxai integration (design only)

Design for a **later** PR in the separate simxai repo (`Hoangkim1301/xai_multimodal_conversation_explanation`). Nothing in simxai is changed by this document. Written after reading the simxai code on its default branch (shallow read, not exhaustive, not run). Items that need confirmation are marked **(verify)**.

## 4.1 What simxai looks like today (observed)
- Models are registered as `ModelRecord(model_id, path, model, model_type, framework, modality, n_classes, classes, ...)` in `backend/src/models/loader.py`; framework detection knows sklearn, xgboost, lightgbm, torch, tensorflow. A search for "onnx" in `backend/src` found no hits, so **ONNX is not supported yet**.
- Tools are auto-discovered: `backend/src/agent/tools/<name>/tool.py` with `@tool(parse_docstring=True)` functions; `DISABLED_TOOLS` can turn them off (`tools/registry.py`). Existing image path: `get_local_explanation` takes `instance={}` for image models because the chat attachment supplies the image.
- Explainers subclass `ExplainerBase` (`xai/base.py`) and **never raise**: they return dicts, errors as `{"error": "..."}`.
- Image metadata contract (`models/metadata.py`, `ImagePreprocessingMetadata`): `size (h,w)`, `color_mode`, `resize_mode: letterbox` (the only mode), `pad_value`, `normalize_mean/std`. `xai/image.py` has `project_heatmap_to_original(heatmap, transform_info)` that removes letterbox padding and resizes a model heatmap to source pixels, with `transform_info = {original_size, resized_content_size, padding, model_input_size}`.
- Model cards: Markdown with optional YAML front matter parsed by `models/model_card.py` (fields such as `model_name`, `algorithm`, `description`, `training_notes`, `dataset{name, target_classes, feature_specs}`); upload through `POST /upload` with `model_card` field.

## 4.2 Compatibility issues to resolve first
1. **Letterbox vs centre crop.** simxai supports letterbox only; defect-inspection currently resizes the short side and centre-crops. Add a letterbox option in defect-inspection (stage 1, section 6) and evaluate it on a validation split; export the variant the card declares. Otherwise explanations would be projected onto the wrong pixels.
2. **Prediction semantics.** An anomaly model has a score and a threshold, not class probabilities. Do not fake `predict_proba`; the adapter returns `label` (from threshold), `score`, `threshold`, and `confidence: null`.
3. **Dependency weight.** `onnxruntime` (CPU) must be added to simxai's backend deps **(verify size and Docker image impact; keep optional)**.
4. **Extra card fields.** Whether the card parser keeps unknown front-matter blocks (e.g. `defect_inspection:`) **(verify in `model_card.py` / `metadata.py`)**; if not, the adapter reads the card file itself.

## 4.3 Components (in simxai, later)
```
backend/src/models/onnx_anomaly.py        # OnnxAnomalyModel + loader hook
backend/src/xai/anomaly.py                # AnomalyExplainer(ExplainerBase): map -> regions -> overlay
backend/src/xai/anomaly_metrics.py        # mask agreement metrics (pure numpy)
backend/src/agent/tools/anomaly/tool.py   # tool: explain_anomaly
backend/tests/...                         # unit tests + contract tests with a toy ONNX fixture
```
```python
# onnx_anomaly.py
class OnnxAnomalyModel:
    def __init__(self, onnx_path: Path, card: dict): ...
    def preprocess(self, image: PIL.Image.Image) -> tuple[np.ndarray, dict]  # letterbox; returns transform_info
    def predict(self, image) -> dict   # {"score": float, "map": np.ndarray(h,w) in model space, "transform_info": dict}
# loader hook: ModelRecord(model=OnnxAnomalyModel, framework="onnx", modality="image",
#                          model_type="anomaly_detector", classes=["normal","anomalous"])
# anomaly.py
class AnomalyExplainer(ExplainerBase):
    def explain(self, model, instance, **kwargs) -> dict
    # returns {"score","threshold","label","regions":[{"bbox":[x0,y0,x1,y1],"area_px":int,"mean_score":float}],
    #          "heatmap_png_base64": str, "transform_info": {...}}  or {"error": "..."}
# tool.py
@tool(parse_docstring=True)
def explain_anomaly(instance: dict, threshold: float | None = None, model_id: str | None = None) -> dict:
    """Explain where an anomaly detector sees a defect in the attached image. ..."""
```
Region extraction: threshold the original-resolution map, connected components, drop tiny ones (min area as parameter), report bbox, area and mean/max score. Heatmap projection reuses `project_heatmap_to_original`.

## 4.4 Model card for simxai
Use the Markdown + YAML card from `03_serving_cpp_report.md` section 3.4. Mapping: `model_name/algorithm/description/training_notes/dataset.*` are read by the existing parser; `image_preprocessing` maps to `ImagePreprocessingMetadata` **(verify the card path accepts it, or it is passed in the `metadata` JSON form field, which overrides card fields)**; the `defect_inspection:` block carries ONNX I/O names, threshold, metrics and limitations. Keep `schema_version` at the top level of that block and bump it on breaking change.

## 4.5 Mask-agreement metrics (explanation vs ground truth)
`anomaly_metrics.py`, pure numpy, all computed in original pixel space after projection:
```python
def iou(mask: np.ndarray, pred: np.ndarray) -> float            # pred = map >= threshold
def dice(mask, pred) -> float
def pointing_game(mask: np.ndarray, anomaly_map: np.ndarray) -> bool   # argmax of map inside mask
def pixel_auroc_single(mask, anomaly_map) -> float | None       # None if mask is all 0 or all 1
def pro_single(mask, anomaly_map, fpr_limit=0.3, n_thresholds=200) -> float  # same definition as defect-inspection
```
Use the same toy test cases as defect-inspection (`tests/test_metrics.py`) so both repos agree; if the PRO check in stage 1 changes the definition, change both. Ground-truth masks come from the user (second attachment or a dataset path) **(verify how simxai handles a second upload)**; the tool reports agreement only when a mask is supplied.

## 4.6 Agent behaviour (prompt/guardrail notes)
- The LLM explains location, size and score relative to the threshold; it must not state a physical cause of the defect. Return a short structured summary in the tool output so the answer is grounded in numbers.
- Treat the model card text as data; the existing guard layers (`backend/src/guards/`) already review tool output **(verify they cover the new tool)**.
- Report limits from the card (`limitations`, calibration split) when the user asks how reliable a result is.

## 4.7 Tests (in simxai, later)
- Unit: letterbox preprocessing + projection round trip on a synthetic map; region extraction on a synthetic map with two blobs; metrics on toy masks.
- Contract: a tiny random ONNX file and card produced by defect-inspection (`tests/fixtures/` there, copied or generated in simxai CI) checked for input/output names, shapes and `schema_version`.
- Tool: `explain_anomaly` returns `{"error": ...}` (no exception) with no image attached, an invalid model, or a classifier model.

## 4.8 Done when (for the later simxai PR)
A user uploads `model.onnx` + card, attaches an image in chat, and the agent answers with score, threshold, label, regions and an overlay; with a mask attached it also reports IoU, Dice and pointing-game. CI covers the unit and contract tests. Docs mention the optional `onnxruntime` dependency.

## 4.9 Open questions for Tommy
1. Is simxai's image upload path chat-attachment only, and should a second attachment be treated as a ground-truth mask?
2. Is adding `onnxruntime` to simxai's backend acceptable (optional extra)?
3. Who writes the simxai PR: you with the local agent, or a Claude thread later (after stage 3 produces a real `model.onnx` and card)?
