"""Model card: Markdown with YAML front matter, written next to model.onnx.

The top-level keys (`model_name`, `algorithm`, `description`, `training_notes`, `dataset`,
`image_preprocessing`) follow what the simxai card parser reads; the `defect_inspection` block holds
everything else. Unknown values stay `None` until a pipeline measures them -- never fill them by hand.
"""
from __future__ import annotations

from pathlib import Path

import yaml

SCHEMA_VERSION = "0.1"
KINDS = ("efficientad", "patchcore", "seg")
REQUIRED_TOP = ("model_name", "algorithm", "description", "dataset", "image_preprocessing", "defect_inspection")


def build_card(
    *, name: str, kind: str, algorithm: str, dataset_name: str, license_note: str, size: tuple[int, int],
    resize_mode: str, image_size: int | None, mean: list[float], std: list[float], onnx_file: str = "model.onnx",
    opset: int = 17, precision: str = "fp32", outputs: dict | None = None, bank_file: str | None = None,
    threshold: dict | None = None, metrics: dict | None = None, training_notes: str = "",
    limitations: list[str] | None = None, description: str = "", pad_value: float = 0.0,
) -> dict:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    task = "segmentation" if kind == "seg" else "anomaly_detection"
    return {
        "model_name": name,
        "algorithm": algorithm,
        "description": description or f"{task.replace('_', ' ')} on {dataset_name}",
        "training_notes": training_notes,
        "dataset": {"name": dataset_name, "target_classes": ["normal", "anomalous"], "license": license_note},
        "image_preprocessing": {
            "size": list(size), "color_mode": "rgb", "resize_mode": resize_mode, "pad_value": pad_value,
            "normalize_mean": list(mean), "normalize_std": list(std),
            **({"image_size": image_size} if image_size else {}),
        },
        "defect_inspection": {
            "schema_version": SCHEMA_VERSION, "task": task, "kind": kind,
            "onnx": {"file": onnx_file, "opset": opset, "precision": precision},
            "input": {"name": "image", "shape": [1, 3, *size], "dtype": "float32"},
            "outputs": outputs or {},
            "bank_file": bank_file,
            "threshold": threshold or {"value": None, "method": None, "calibrated_on": None},
            "metrics": metrics or {},
            "limitations": limitations or [],
        },
    }


def validate_card(card: dict) -> None:
    missing = [k for k in REQUIRED_TOP if k not in card]
    if missing:
        raise ValueError(f"model card missing keys: {missing}")
    di = card["defect_inspection"]
    if di.get("kind") not in KINDS:
        raise ValueError(f"defect_inspection.kind must be one of {KINDS}")
    if di.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version {di.get('schema_version')!r}; expected {SCHEMA_VERSION}")
    pre = card["image_preprocessing"]
    if len(pre["size"]) != 2 or pre["resize_mode"] not in ("center_crop", "letterbox"):
        raise ValueError("invalid image_preprocessing")
    if len(pre["normalize_mean"]) != 3 or len(pre["normalize_std"]) != 3:
        raise ValueError("normalize_mean/std must have 3 values")


def render_markdown(card: dict) -> str:
    validate_card(card)
    front = yaml.safe_dump(card, sort_keys=False, allow_unicode=True)
    di = card["defect_inspection"]
    body = [f"# Model card: {card['model_name']}", "", card["description"], "",
            f"- task: {di['task']} ({di['kind']}), ONNX opset {di['onnx']['opset']}, {di['onnx']['precision']}",
            f"- dataset: {card['dataset']['name']} (licence: {card['dataset']['license']})",
            "- numbers marked `null` in the front matter were not measured", ""]
    if di["limitations"]:
        body += ["## Limitations", *[f"- {x}" for x in di["limitations"]], ""]
    return f"---\n{front}---\n" + "\n".join(body)


def write_model_card(path: str | Path, card: dict) -> None:
    Path(path).write_text(render_markdown(card), encoding="utf-8")


def parse_card(text: str) -> dict:
    lines = text.splitlines()
    if not lines or lines[0].rstrip() != "---":
        raise ValueError("model card must start with YAML front matter")
    end = next((i for i in range(1, len(lines)) if lines[i].rstrip() == "---"), None)
    if end is None:
        raise ValueError("unterminated YAML front matter")
    card = yaml.safe_load("\n".join(lines[1:end]))
    if not isinstance(card, dict):
        raise ValueError("front matter must be a mapping")  # noqa: TRY004
    validate_card(card)
    return card


def read_model_card(path: str | Path) -> dict:
    return parse_card(Path(path).read_text(encoding="utf-8"))
